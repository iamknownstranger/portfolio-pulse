import pytest

from common.ai_cache import AICache
from common.sec_rag import chunk_text, extract_filing_sections, search_sec_filings
from common import sec_edgar


@pytest.mark.parametrize('form,heading,end', [
    ('10-K', 'Item 1A. Risk Factors', 'Item 1B. Unresolved Staff Comments'),
    ('10-Q', "Item 2. Management’s Discussion and Analysis", 'Item 3. Quantitative Disclosures'),
])
def test_extract_substantive_section_instead_of_contents(form, heading, end):
    body = f'<html><body><div>{heading}</div><div>{end}</div><h2>{heading}</h2><p>Demand for products may decrease substantially.</p><p>Supply interruptions can harm our operations.</p><h2>{end}</h2><p>Excluded text.</p></body></html>'
    sections = extract_filing_sections(body, form)
    assert len(sections) == 1
    assert 'Supply interruptions can harm our operations.' in sections[0][1]
    assert 'Excluded text.' not in sections[0][1]


def test_extract_8k_items_and_html_whitespace():
    sections = extract_filing_sections('<p>Item 2.02. Results of Operations</p><p>Revenue rose in the quarter.</p><p>Item 5.02. Departure of Directors</p><p>A director has departed.</p>', '8-K')
    assert [x[0] for x in sections] == ['Item 2.02', 'Item 5.02']
    assert 'Revenue rose in the quarter.' in sections[0][1]


def test_chunks_are_contiguous_and_overlap():
    text = ' '.join('word' + str(i) for i in range(1100))
    chunks = chunk_text(text)
    assert len(chunks) == 3
    assert all(chunk in text for chunk in chunks)
    assert chunks[0].split()[-75:] == chunks[1].split()[:75]
    with pytest.raises(ValueError):
        chunk_text(text, size=2, overlap=2)


def test_rank_citations_cache_and_failure():
    records = [dict(ticker='ABC', form_type='10-K', filing_date='2025-01-01', section='Item 1A Risk Factors', filing_url='https://www.sec.gov/Archives/edgar/data/1/1/report.htm', text='Supply chain shortages may disrupt manufacturing.'),
               dict(ticker='ABC', form_type='10-Q', filing_date='2025-02-01', section='Item 2 MD&A', filing_url='https://www.sec.gov/Archives/edgar/data/1/2/report.htm', text='Cash flows improved and revenue grew.')]
    cache = AICache()
    result = search_sec_filings(['abc'], 'supply chain shortages', cache=cache, filing_loader=lambda _: records)
    assert result[0].excerpt == records[0]['text']
    assert result[0].url == records[0]['filing_url']
    assert search_sec_filings(['ABC'], 'supply chain shortages', cache=cache, filing_loader=lambda _: 1/0) == result
    assert search_sec_filings(['XYZ'], 'risk', filing_loader=lambda _: 1/0) == []
    cache.close()


def test_fetch_uses_bounded_sec_sources(monkeypatch):
    import pandas as pd
    monkeypatch.setattr(sec_edgar, 'get_ticker_cik_map', lambda: {'ABC': {'cik': 123}})
    monkeypatch.setattr(sec_edgar, 'get_recent_filings', lambda *args: pd.DataFrame([dict(form='10-K', accession='0001-22-000001', filing_date='2025-01-01', document='doc.htm')]))
    seen = []
    def get(url, **kwargs):
        seen.append(url)
        return b'<p>Item 1A. Risk Factors</p><p>There may be significant business risks.</p><p>Item 1B. Other</p>'
    monkeypatch.setattr(sec_edgar, '_get_sec_filing_document', get)
    result = sec_edgar.fetch_sec_filing_sections(['ABC'])
    assert seen == ['https://www.sec.gov/Archives/edgar/data/123/000122000001/doc.htm']
    assert result[0]['filing_url'] == seen[0]


def test_embedding_cache_backend_and_fallback():
    record = dict(ticker='ABC', form_type='10-K', filing_date='2025-01-01',
                  section='Item 1A', filing_url='https://www.sec.gov/Archives/edgar/data/1/1/report.htm',
                  text='Supply chain risk is material.')
    calls = []
    def embed(text):
        calls.append(text)
        return [1, 2]
    cache = AICache()
    kwargs = dict(cache=cache, filing_loader=lambda _: [record], embedder=embed,
                  embedding_backend_id='model-v1')
    result = search_sec_filings(['ABC'], 'supply chain', **kwargs)
    assert result and len(calls) == 2
    assert search_sec_filings(['ABC'], 'supply chain', **kwargs) == result
    assert len(calls) == 2
    kwargs['embedding_backend_id'] = 'model-v2'
    search_sec_filings(['ABC'], 'supply chain', **kwargs)
    assert len(calls) == 4
    kwargs['embedder'] = lambda _: (_ for _ in ()).throw(RuntimeError('provider unavailable'))
    kwargs['embedding_backend_id'] = 'broken'
    assert search_sec_filings(['ABC'], 'supply chain', **kwargs)
    cache.close()


def test_untrusted_urls_and_unneeded_fetches():
    def record(symbol, url):
        return dict(ticker=symbol, form_type='10-K', filing_date='2025-01-01',
                    section='Item 1A', filing_url=url, text='Supply chain risk is material.')
    cache = AICache()
    calls = []
    def loader(symbols):
        calls.append(symbols)
        return [record(s, 'https://www.sec.gov/Archives/edgar/data/1/1/report.htm') for s in symbols]
    search_sec_filings(['ABC'], 'supply', cache=cache, filing_loader=loader)
    result = search_sec_filings(['ABC', 'XYZ'], 'supply', cache=cache, filing_loader=loader)
    assert calls == [['ABC'], ['XYZ']]
    assert 'passage 1' in result[0].label
    assert not search_sec_filings(['ABC'], 'supply', filing_loader=lambda _: [record('ABC', 'https://www.sec.gov.evil.com/Archives/edgar/data/1/1/report.htm')])
    cache.close()


def test_prose_item_reference_does_not_end_section():
    body = """<h2>Item 1A. Risk Factors</h2><p>See Item 1B. for further detail.
    Material risks include a disruption in our supply chain.</p>
    <h2>Item 1B. Unresolved Staff Comments</h2><p>Excluded.</p>"""
    result = extract_filing_sections(body, '10-K')
    assert 'Material risks include' in result[0][1]
    assert 'Excluded' not in result[0][1]
