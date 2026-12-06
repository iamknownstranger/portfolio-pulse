use std::io::{self, ErrorKind};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Config {
    pub events: usize,
    pub symbols: usize,
    pub partitions: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Event {
    // IDs are dense and unique within a partition. Tick is synthetic event time.
    pub id: u32,
    pub symbol: u32,
    pub tick: u32,
    pub cents: i32,
    pub shares: i32, // Zero denotes a quote.
}

impl Config {
    pub fn validate(self) -> io::Result<Self> {
        if !(1..=64).contains(&self.partitions)
            || !(4..=65_536).contains(&self.symbols)
            || !self.symbols.is_multiple_of(self.partitions)
        {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "use 1–64 partitions and 4–65536 symbols, with symbols divisible by partitions",
            ));
        }
        if !(2 * self.symbols..=100_000_000).contains(&self.events) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "use at least two events per symbol and at most 100 million events",
            ));
        }
        Ok(self)
    }

    pub fn partition_size(self, partition: usize) -> usize {
        (self.events - partition).div_ceil(self.partitions)
    }

    pub fn event(self, index: usize) -> Event {
        let symbol = index % self.symbols;
        let (_, mark) = opening(symbol);
        let mut shares = 0;
        if index.is_multiple_of(257) && symbol != 1 {
            shares = (index / 257 % 11) as i32 - 5;
            if shares == 0 {
                shares = 6;
            }
        }
        Event {
            id: (index / self.partitions + 1) as u32,
            symbol: symbol as u32,
            tick: (index + 1) as u32,
            cents: mark as i32 + (index % 1009) as i32 - 504,
            shares,
        }
    }

    // Index 1 is an old quote. Also delay a different symbol's final quote.
    pub fn delayed_close(self) -> usize {
        (self.events - self.symbols..self.events)
            .rev()
            .find(|&i| i % self.symbols != 1 && self.event(i).shares == 0)
            .expect("validated fixture always has a closing quote")
    }
}

fn opening(symbol: usize) -> (i64, i64) {
    (symbol as i64 % 101 - 40, 9000 + 11 * (symbol as i64 % 4096))
}

fn rotation_bps(symbol: usize) -> i64 {
    [-1500, 400, 1200, -300][symbol % 4]
}

const SELLOFF_BPS: i64 = -1000;

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct Risk {
    pub pnl_cents: i64,
    pub selloff_microusd: i64,
    pub rotation_microusd: i64,
}

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub struct Totals {
    pub records: u64,
    pub duplicates: u64,
    pub stale_quotes: u64,
    pub risk: Risk,
}

impl Totals {
    pub fn replace(&mut self, previous: Self, current: Self) {
        self.records += current.records - previous.records;
        self.duplicates += current.duplicates - previous.duplicates;
        self.stale_quotes += current.stale_quotes - previous.stale_quotes;
        self.risk.pnl_cents += current.risk.pnl_cents - previous.risk.pnl_cents;
        self.risk.selloff_microusd +=
            current.risk.selloff_microusd - previous.risk.selloff_microusd;
        self.risk.rotation_microusd +=
            current.risk.rotation_microusd - previous.risk.rotation_microusd;
    }
}

struct Position {
    shares: i64,
    mark: i64,
    rotation_bps: i64,
    quote_key: (u32, u32),
}

pub struct Partition {
    positions: Vec<Position>,
    seen: Vec<u64>,
    stride: usize,
    pub totals: Totals,
}

impl Partition {
    pub fn new(config: Config, partition: usize) -> Self {
        let mut totals = Totals::default();
        let positions = (partition..config.symbols)
            .step_by(config.partitions)
            .map(|symbol| {
                let (shares, mark) = opening(symbol);
                let shock = rotation_bps(symbol);
                totals.risk.selloff_microusd += shares * mark * SELLOFF_BPS;
                totals.risk.rotation_microusd += shares * mark * shock;
                Position {
                    shares,
                    mark,
                    rotation_bps: shock,
                    quote_key: (0, 0),
                }
            })
            .collect();
        Self {
            positions,
            seen: vec![0; config.partition_size(partition).div_ceil(64)],
            stride: config.partitions,
            totals,
        }
    }

    pub fn apply(&mut self, event: Event) {
        self.totals.records += 1;
        let bit = (event.id - 1) as usize;
        let mask = 1 << (bit % 64);
        let word = &mut self.seen[bit / 64];
        if *word & mask != 0 {
            self.totals.duplicates += 1;
            return;
        }
        *word |= mask;

        let pos = &mut self.positions[event.symbol as usize / self.stride];
        let price = i64::from(event.cents);
        let (notional_delta, cash_delta) = if event.shares == 0 {
            let key = (event.tick, event.id);
            if key < pos.quote_key {
                self.totals.stale_quotes += 1;
                return;
            }
            let delta = pos.shares * (price - pos.mark);
            pos.mark = price;
            pos.quote_key = key;
            (delta, 0)
        } else {
            let shares = i64::from(event.shares);
            pos.shares += shares;
            (shares * pos.mark, -shares * price)
        };
        self.totals.risk.pnl_cents += notional_delta + cash_delta;
        self.totals.risk.selloff_microusd += notional_delta * SELLOFF_BPS;
        self.totals.risk.rotation_microusd += notional_delta * pos.rotation_bps;
    }
}

// Direct closing-mark valuation of opening shares and fills from the clean feed.
// It uses neither the streaming reducer nor its arrival log.
pub fn batch_reference(config: Config) -> Risk {
    let mut close: Vec<_> = (0..config.symbols)
        .map(|symbol| opening(symbol).1)
        .collect();
    for e in (0..config.events).map(|index| config.event(index)) {
        if e.shares == 0 {
            close[e.symbol as usize] = i64::from(e.cents);
        }
    }
    let mut risk = Risk::default();
    let mut shares: Vec<_> = close
        .iter()
        .enumerate()
        .map(|(symbol, mark)| {
            let (shares, opening) = opening(symbol);
            risk.pnl_cents += shares * (mark - opening);
            shares
        })
        .collect();
    for e in (0..config.events)
        .map(|index| config.event(index))
        .filter(|e| e.shares != 0)
    {
        let symbol = e.symbol as usize;
        let fill_shares = i64::from(e.shares);
        risk.pnl_cents += fill_shares * (close[symbol] - i64::from(e.cents));
        shares[symbol] += fill_shares;
    }
    for (symbol, (shares, mark)) in shares.into_iter().zip(close).enumerate() {
        let notional = shares * mark;
        risk.selloff_microusd += notional * SELLOFF_BPS;
        risk.rotation_microusd += notional * rotation_bps(symbol);
    }
    risk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_quote_and_duplicate_trade_leave_risk_unchanged() {
        let config = Config {
            events: 12,
            symbols: 4,
            partitions: 1,
        }
        .validate()
        .unwrap();
        let mut book = Partition::new(config, 0);
        let initial = book.totals.risk;
        let fill = Event {
            id: 1,
            symbol: 0,
            tick: 1,
            cents: 10_000,
            shares: 5,
        };
        let close = Event {
            id: 2,
            symbol: 0,
            tick: 5,
            cents: 11_000,
            shares: 0,
        };
        book.apply(fill);
        book.apply(close);
        book.apply(Event {
            id: 3,
            tick: 4,
            cents: 10_500,
            ..close
        });
        book.apply(fill);
        assert_eq!(book.totals.duplicates, 1);
        assert_eq!(book.totals.stale_quotes, 1);
        assert_eq!(book.totals.risk.pnl_cents, -75_000);
        assert_eq!(
            book.totals.risk.selloff_microusd - initial.selloff_microusd,
            25_000_000
        );
        assert_eq!(
            book.totals.risk.rotation_microusd - initial.rotation_microusd,
            37_500_000
        );
    }
}
