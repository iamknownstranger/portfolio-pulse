use crate::model::{Config, Event, Partition, Totals};
use std::fs::{self, File};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

pub const BATCH_SIZE: usize = 1024;
const RECORD_BYTES: usize = 20;
const SCHEMA_VERSION: &str = "pulse-journal-v1";
const FNV_OFFSET: u64 = 0xcbf29ce484222325;

fn checksum(bytes: &[u8], previous: u64) -> u64 {
    bytes.iter().fold(previous, |state, byte| {
        (state ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

fn partition_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("partition-{index:02}.log"))
}

pub struct RunDir {
    pub path: PathBuf,
    temporary: bool,
}

impl RunDir {
    pub fn create(persistent: Option<PathBuf>) -> io::Result<Self> {
        let temporary = persistent.is_none();
        let path = persistent.unwrap_or_else(|| {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            std::env::temp_dir().join(format!(
                "pulse-stream-{}-{}",
                std::process::id(),
                now.as_nanos()
            ))
        });
        fs::create_dir(&path)?;
        Ok(Self { path, temporary })
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        if self.temporary {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

pub struct Journal {
    file: File,
    buffer: Vec<u8>,
    checksum: u64,
}

impl Journal {
    pub fn open(dir: &Path, index: usize) -> io::Result<Self> {
        Ok(Self {
            file: File::create_new(partition_path(dir, index))?,
            buffer: Vec::with_capacity(BATCH_SIZE * RECORD_BYTES),
            checksum: FNV_OFFSET,
        })
    }

    pub fn append(&mut self, records: &[Event]) -> io::Result<()> {
        self.buffer.clear();
        for e in records {
            self.buffer.extend_from_slice(&e.id.to_le_bytes());
            self.buffer.extend_from_slice(&e.symbol.to_le_bytes());
            self.buffer.extend_from_slice(&e.tick.to_le_bytes());
            self.buffer.extend_from_slice(&e.cents.to_le_bytes());
            self.buffer.extend_from_slice(&e.shares.to_le_bytes());
        }
        self.file.write_all(&self.buffer)?;
        self.checksum = checksum(&self.buffer, self.checksum);
        Ok(())
    }

    pub fn finish(self) -> io::Result<u64> {
        self.file.sync_all()?;
        Ok(self.checksum)
    }
}

pub fn seal(dir: &Path, config: Config, checksums: &[u64]) -> io::Result<()> {
    let pending = dir.join("manifest.pending");
    let mut manifest = File::create_new(&pending)?;
    writeln!(manifest, "{SCHEMA_VERSION}")?;
    writeln!(
        manifest,
        "{} {} {}",
        config.events, config.symbols, config.partitions
    )?;
    for value in checksums {
        writeln!(manifest, "{value:016x}")?;
    }
    manifest.sync_all()?;
    fs::rename(pending, dir.join("manifest.txt"))
}

fn read_manifest(dir: &Path) -> io::Result<(Config, Vec<u64>)> {
    let file = File::open(dir.join("manifest.txt"))?;
    let mut text = String::new();
    file.take(4096).read_to_string(&mut text)?;
    let mut values = text.split_whitespace();
    if values.next() != Some(SCHEMA_VERSION) {
        return Err(invalid("unsupported journal format"));
    }
    let mut dimension = || {
        values
            .next()
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| invalid("invalid manifest dimensions"))
    };
    let config = Config {
        events: dimension()?,
        symbols: dimension()?,
        partitions: dimension()?,
    }
    .validate()?;
    let checksums: Vec<_> = values
        .map(|value| {
            u64::from_str_radix(value, 16).map_err(|_| invalid("invalid manifest checksum"))
        })
        .collect::<io::Result<_>>()?;
    if checksums.len() != config.partitions {
        return Err(invalid("manifest partition count mismatch"));
    }
    Ok((config, checksums))
}

fn decode(record: &[u8]) -> Event {
    let word = |start| u32::from_le_bytes(record[start..start + 4].try_into().unwrap());
    Event {
        id: word(0),
        symbol: word(4),
        tick: word(8),
        cents: word(12) as i32,
        shares: word(16) as i32,
    }
}

fn replay_partition(dir: &Path, config: Config, index: usize, expected: u64) -> io::Result<Totals> {
    let mut file = File::open(partition_path(dir, index))?;
    let unique = config.partition_size(index);
    let mut remaining = unique + usize::from(index == 0);
    if file.metadata()?.len() != (remaining * RECORD_BYTES) as u64 {
        return Err(invalid(format!("partition {index} log length mismatch")));
    }
    let mut state = Partition::new(config, index);
    let mut actual = FNV_OFFSET;
    let mut buffer = [0; BATCH_SIZE * RECORD_BYTES];
    while remaining > 0 {
        let records = remaining.min(BATCH_SIZE);
        let bytes = &mut buffer[..records * RECORD_BYTES];
        file.read_exact(bytes)?;
        actual = checksum(bytes, actual);
        for record in bytes.chunks_exact(RECORD_BYTES) {
            let e = decode(record);
            let symbol = e.symbol as usize;
            if e.id == 0
                || e.id as usize > unique
                || symbol >= config.symbols
                || symbol % config.partitions != index
                || !(1..=config.events as u32).contains(&e.tick)
                || !(1..=100_000).contains(&e.cents)
                || !(-6..=6).contains(&e.shares)
            {
                return Err(invalid(format!(
                    "partition {index} contains an invalid event"
                )));
            }
            state.apply(e);
        }
        remaining -= records;
    }
    if actual != expected {
        return Err(invalid(format!("partition {index} checksum mismatch")));
    }
    Ok(state.totals)
}

pub fn replay(dir: &Path) -> io::Result<(Config, Totals)> {
    let (config, checksums) = read_manifest(dir)?;
    let totals = thread::scope(|scope| {
        let workers = checksums
            .into_iter()
            .enumerate()
            .map(|(index, value)| scope.spawn(move || replay_partition(dir, config, index, value)))
            .collect::<Vec<_>>();
        let mut totals = Totals::default();
        for worker in workers {
            totals.replace(
                Totals::default(),
                worker
                    .join()
                    .map_err(|_| io::Error::other("replay worker panicked"))??,
            );
        }
        Ok::<_, io::Error>(totals)
    })?;
    Ok((config, totals))
}
