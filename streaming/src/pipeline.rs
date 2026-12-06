use crate::journal::{self, BATCH_SIZE, Journal};
use crate::model::{Config, Event, Partition, Totals};
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

const QUEUE_BATCHES: usize = 4;

#[derive(Clone, Copy, Default)]
pub struct Snapshot {
    pub totals: Totals,
    pub revision: u64,
    pub finished: bool,
}

pub type Live = Mutex<Snapshot>;

pub struct Run {
    pub totals: Totals,
    pub elapsed: Duration,
    pub latencies: Vec<Duration>,
}

struct Batch {
    records: Vec<Event>,
    first_record: Instant,
}

struct Route {
    outgoing: SyncSender<Batch>,
    recycle: Receiver<Vec<Event>>,
    pending: Batch,
}

impl Route {
    fn add(&mut self, event: Event) -> io::Result<()> {
        if self.pending.records.is_empty() {
            self.pending.first_record = Instant::now();
        }
        self.pending.records.push(event);
        if self.pending.records.len() == BATCH_SIZE {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.pending.records.is_empty() {
            return Ok(());
        }
        let records = self
            .recycle
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(BATCH_SIZE));
        let batch = Batch {
            records: std::mem::replace(&mut self.pending.records, records),
            first_record: self.pending.first_record,
        };
        self.outgoing
            .send(batch)
            .map_err(|_| io::Error::other("partition worker disconnected"))
    }
}

struct Report {
    partition: usize,
    totals: Totals,
    first_record: Instant,
}

fn flush(routes: &mut [Route]) -> io::Result<()> {
    for route in routes {
        route.flush()?;
    }
    Ok(())
}

fn produce(config: Config, mut routes: Vec<Route>, rate: Option<u64>) -> io::Result<()> {
    let delayed_close = config.delayed_close();
    let started = Instant::now();
    let pacing = rate.map(|rate| (rate, (rate / 100).max(1) as usize));
    for index in 0..config.events {
        if index != 1 && index != delayed_close {
            let event = config.event(index);
            routes[event.symbol as usize % config.partitions].add(event)?;
        }
        if let Some((rate, interval)) = pacing {
            let scheduled = index + 1;
            if scheduled.is_multiple_of(interval) {
                flush(&mut routes)?;
                let target = Duration::from_nanos(scheduled as u64 * 1_000_000_000 / rate);
                if let Some(wait) = target.checked_sub(started.elapsed()) {
                    thread::sleep(wait);
                }
            }
        }
    }
    for index in [0, 1, delayed_close] {
        let event = config.event(index);
        routes[event.symbol as usize % config.partitions].add(event)?;
    }
    flush(&mut routes)
}

pub fn run(config: Config, path: &Path, live: &Live, rate: Option<u64>) -> io::Result<Run> {
    let journals = (0..config.partitions)
        .map(|index| Journal::open(path, index))
        .collect::<io::Result<Vec<_>>>()?;
    let partitions: Vec<_> = (0..config.partitions)
        .map(|index| Partition::new(config, index))
        .collect();
    let mut previous: Vec<_> = partitions.iter().map(|state| state.totals).collect();
    let mut snapshot = Snapshot::default();
    for &total in &previous {
        snapshot.totals.replace(Totals::default(), total);
    }
    *live.lock().unwrap() = snapshot;

    let (reports, updates) = mpsc::sync_channel::<Report>(config.partitions * QUEUE_BATCHES);
    let started = Instant::now();
    let (snapshot, latencies, checksums) = thread::scope(|scope| {
        let collector = scope.spawn(move || {
            let mut latencies =
                Vec::with_capacity(config.events.div_ceil(BATCH_SIZE) + config.partitions);
            for report in updates {
                snapshot
                    .totals
                    .replace(previous[report.partition], report.totals);
                previous[report.partition] = report.totals;
                snapshot.revision += 1;
                *live.lock().unwrap() = snapshot;
                latencies.push(report.first_record.elapsed());
            }
            (snapshot, latencies)
        });

        let mut routes = Vec::with_capacity(config.partitions);
        let mut workers = Vec::with_capacity(config.partitions);
        for (partition, (mut journal, mut state)) in
            journals.into_iter().zip(partitions).enumerate()
        {
            let (outgoing, batches) = mpsc::sync_channel::<Batch>(QUEUE_BATCHES);
            let (returned, recycle) = mpsc::sync_channel(QUEUE_BATCHES + 1);
            let reports = reports.clone();
            routes.push(Route {
                outgoing,
                recycle,
                pending: Batch {
                    records: Vec::with_capacity(BATCH_SIZE),
                    first_record: started,
                },
            });
            workers.push(scope.spawn(move || -> io::Result<u64> {
                for mut batch in batches {
                    journal.append(&batch.records)?;
                    for &event in &batch.records {
                        state.apply(event);
                    }
                    reports
                        .send(Report {
                            partition,
                            totals: state.totals,
                            first_record: batch.first_record,
                        })
                        .map_err(|_| io::Error::other("snapshot collector disconnected"))?;
                    batch.records.clear();
                    let _ = returned.try_send(batch.records);
                }
                journal.finish()
            }));
        }
        drop(reports);
        let producer = produce(config, routes, rate);
        let checksums = workers
            .into_iter()
            .map(|worker| {
                worker
                    .join()
                    .map_err(|_| io::Error::other("partition worker panicked"))?
            })
            .collect::<io::Result<Vec<_>>>()?;
        let (snapshot, latencies) = collector
            .join()
            .map_err(|_| io::Error::other("snapshot collector panicked"))?;
        producer?;
        Ok::<_, io::Error>((snapshot, latencies, checksums))
    })?;
    journal::seal(path, config, &checksums)?;
    Ok(Run {
        totals: snapshot.totals,
        elapsed: started.elapsed(),
        latencies,
    })
}
