"""Offline-capable hybrid retrieval over verbatim SEC filing passages."""
import hashlib
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import pandas as pd

import duckdb
from lxml import html

from common.ai_cache import cache_key
from common.ai_schemas import Citation
from common.sec_edgar import fetch_sec_filing_sections

_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_HEADING = re.compile(r"(?im)^\s*item\s+(\d{1,2}[a-z]?(?:\.\d{2})?)\s*[.\-–—:]?\s*")


def _normalized_text(document):
    """Normalize whitespace without paraphrasing source text."""
    try:
        root = html.fromstring(document)
        for node in root.xpath('//script|//style|//ix:header', namespaces={'ix': 'http://www.xbrl.org/2013/inlineXBRL'}):
            node.drop_tree()
        for node in root.xpath('//p|//div|//br|//tr|//h1|//h2|//h3|//h4|//li'):
            node.tail = (node.tail or '') + '\n'
        text = root.text_content()
    except (ValueError, TypeError, html.etree.ParserError):
        return ""
    return re.sub(r'[^\S\n]+', ' ', text).strip()


def extract_filing_sections(document, form_type):
    """Extract report sections, choosing substantive headings over contents entries."""
    text = _normalized_text(document)
    matches = list(_HEADING.finditer(text))
    if not matches:
        return []
    form = str(form_type).upper()
    candidates = []
    for i, match in enumerate(matches):
        item = match.group(1).upper()
        rest = text[match.end():match.end() + 140].lower()
        if form == '10-K' and item == '1A' and re.match(r'risk\s+factors\b', rest):
            label = 'Item 1A Risk Factors'
        elif form == '10-Q' and item == '2' and re.match(r'management[’\']?s\s+discussion\s+and\s+analysis\b', rest):
            label = 'Item 2 Management’s Discussion and Analysis'
        elif form == '8-K' and re.fullmatch(r'\d{1,2}\.\d{2}', item):
            label = f'Item {item}'
        else:
            continue
        # A contents entry ends at the next item, while the real section normally
        # contains much more text. Item references in prose are not boundaries.
        end = len(text)
        for following in matches[i + 1:]:
            next_item = following.group(1).upper()
            if form == '10-K' and next_item in ('1B', '1C', '2'):
                end = following.start(); break
            if form == '10-Q' and next_item in ('3', '4'):
                end = following.start(); break
            if form == '8-K' and re.fullmatch(r'\d{1,2}\.\d{2}', next_item):
                end = following.start(); break
        excerpt = re.sub(r'\s+', ' ', text[match.start():end]).strip()
        candidates.append((label, excerpt))
    if form in ('10-K', '10-Q') and candidates:
        return [max(candidates, key=lambda item: len(item[1]))]
    return [(label, value) for label, value in candidates if len(value) > len(label) + 10]


def chunk_text(text, size=500, overlap=75):
    """Split normalized text into contiguous, overlapping word spans."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError('require 0 <= overlap < size')
    spans = list(re.finditer(r'\S+', text))
    result = []
    for start in range(0, len(spans), size - overlap):
        end = min(start + size, len(spans))
        result.append(text[spans[start].start():spans[end - 1].end()])
        if end == len(spans):
            break
    return result


def _tokens(text):
    return [m.group().lower() for m in _WORD.finditer(text)]


def _embedding(text, dimensions=256):
    vector = [0.0] * dimensions
    for term in _tokens(text):
        digest = hashlib.sha256(term.encode()).digest()
        vector[int.from_bytes(digest[:4], 'big') % dimensions] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def _trusted_url(value):
    """Accept only canonical HTTPS EDGAR archive documents."""
    try:
        parsed = urlsplit(str(value))
        return (parsed.scheme == "https" and parsed.netloc == "www.sec.gov"
                and bool(re.fullmatch(r"/Archives/edgar/data/[0-9]+/[0-9]+/[A-Za-z0-9._-]+", parsed.path))
                and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


def _cached_vector(text, embedder, identity, cache):
    key = cache_key("sec-vector-v1", {"backend": identity,
                                     "text_sha256": hashlib.sha256(text.encode()).hexdigest()})
    vector = cache.get(key) if cache is not None else None
    if vector is None:
        vector = [float(value) for value in embedder(text)]
        if not vector or len(vector) > 8192 or not all(math.isfinite(value) for value in vector):
            raise ValueError("Invalid embedding")
        if cache is not None:
            cache.set(key, vector)
    return vector


def search_sec_filings(tickers, query, top_k=5, *, cache=None,
                       filing_loader=fetch_sec_filing_sections,
                       embedder=None, embedding_backend_id=None):
    """Return source-grounded citations using a local or injected embedding backend.

    An injected callable accepts one string and returns a numeric vector. Supply a
    stable, non-secret embedding_backend_id to cache its vectors across calls.
    Provider errors fall back to local hash vectors for the entire query.
    """
    symbols = sorted({str(t).strip().upper() for t in tickers
                      if re.fullmatch(r"[A-Za-z0-9.-]{1,12}", str(t).strip())})[:20]
    query = str(query).strip()[:4000]
    if not symbols or not query or top_k <= 0:
        return []
    records = []
    missing = []
    for symbol in symbols:
        cached = cache.get(cache_key('sec-filings-v2', symbol)) if cache is not None else None
        if cached is None:
            missing.append(symbol)
        else:
            records.extend(cached)
    if missing:
        try:
            loaded = list(filing_loader(missing))[:100]
        except Exception:
            loaded = []
        for symbol in missing:
            per_symbol = [record for record in loaded if isinstance(record, dict)
                          and str(record.get('ticker', '')).upper() == symbol]
            records.extend(per_symbol)
            if per_symbol and cache is not None:
                cache.set(cache_key('sec-filings-v2', symbol), per_symbol)
    chunks = []
    for record in records:
        if (not isinstance(record, dict)
                or str(record.get('ticker', '')).upper() not in symbols
                or not _trusted_url(record.get('filing_url', ''))):
            continue
        text = re.sub(r'\s+', ' ', str(record.get('text', ''))[:2_000_000]).strip()
        for index, chunk in enumerate(chunk_text(text)):
            chunks.append((record, index, chunk))
    if not chunks:
        return []
    # Registering a DataFrame is a single batch, avoiding per-row INSERT overhead.
    frame = pd.DataFrame([(i, str(r.get('ticker', '')), str(r.get('form_type', '')),
                           str(r.get('filing_date', '')), str(r.get('section', '')),
                           str(r.get('filing_url', '')), idx, text)
                          for i, (r, idx, text) in enumerate(chunks)],
                         columns=['id', 'ticker', 'form_type', 'filing_date', 'section',
                                  'filing_url', 'paragraph_index', 'text'])
    db = duckdb.connect(':memory:')
    try:
        db.register('chunk_input', frame)
        db.execute('CREATE TABLE chunks AS SELECT * FROM chunk_input')
        rows = db.execute('SELECT * FROM chunks ORDER BY id').fetchall()
    finally:
        db.close()
    tokens = [_tokens(row[7]) for row in rows]
    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    frequencies = Counter(term for words in tokens for term in set(words))
    average_length = sum(map(len, tokens)) / len(tokens) or 1
    # Avoid caching under a guessed callable identity, which could mix models.
    backend = embedder or _embedding
    identity = embedding_backend_id if embedder else 'local-sha256-256-v1'
    vector_cache = cache if identity else None
    try:
        qvec = _cached_vector(query, backend, identity, vector_cache)
        vectors = [_cached_vector(row[7], backend, identity, vector_cache) for row in rows]
        if any(len(vector) != len(qvec) for vector in vectors):
            raise ValueError('Embedding dimensions differ')
    except Exception:
        qvec = _cached_vector(query, _embedding, 'local-sha256-256-v1', cache)
        vectors = [_cached_vector(row[7], _embedding, 'local-sha256-256-v1', cache)
                   for row in rows]
    qnorm = math.sqrt(sum(value * value for value in qvec)) or 1
    lexical, vector_scores = [], []
    for i, words in enumerate(tokens):
        counts = Counter(words)
        score = sum(math.log(1 + (len(rows) - frequencies[t] + .5) / (frequencies[t] + .5)) *
                    counts[t] * 2.2 / (counts[t] + 1.2 * (.25 + .75 * len(words) / average_length))
                    for t in set(query_tokens) if counts[t])
        lexical.append(score)
        norm = math.sqrt(sum(value * value for value in vectors[i])) or 1
        vector_scores.append(sum(a * b for a, b in zip(qvec, vectors[i])) / (qnorm * norm))
    ranks = [0.0] * len(rows)
    for scores in (lexical, vector_scores):
        for rank, index in enumerate(sorted(range(len(rows)), key=lambda i: (-scores[i], i)), 1):
            if scores[index] > 0:
                ranks[index] += 1 / (60 + rank)
    order = sorted(range(len(rows)), key=lambda i: (-ranks[i], i))
    citations = []
    for i in order:
        if ranks[i] <= 0:
            continue
        row = rows[i]
        citations.append(Citation(source_type='sec_filing',
                                  label=f'{row[1]} {row[2]} {row[4]} (passage {row[6] + 1})',
                                  url=row[5], excerpt=row[7], filing_date=row[3] or None))
        if len(citations) >= min(top_k, 100):
            break
    return citations
