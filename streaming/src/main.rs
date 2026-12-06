mod journal;
mod model;
mod pipeline;
mod telemetry;

use journal::RunDir;
use model::{Config, Risk, Totals, batch_reference};
use pipeline::{Live, Snapshot};
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

const HELP: &str = "Portfolio Pulse Rust risk stream

  risk-stream [--events N] [--symbols N] [--partitions N] [--rate EVENTS_PER_SECOND]
              [--live-port PORT] [--log-dir NEW_DIRECTORY]
  risk-stream replay JOURNAL_DIRECTORY

Defaults: 20000000 events, 4096 symbols, 8 partitions. Port 0 picks a free loopback port.
The benchmark prints live risk, journaled throughput and publication latency before verifying replay.";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn quantile(samples: &[Duration], percent: usize) -> f64 {
    let rank = (samples.len() * percent).div_ceil(100);
    samples[rank - 1].as_secs_f64() * 1000.0
}

fn verify(config: Config, actual: Totals, expected: Risk) -> io::Result<()> {
    if actual.risk != expected
        || actual.records != config.events as u64 + 1
        || actual.duplicates != 1
        || actual.stale_quotes != 1
    {
        return Err(io::Error::other(format!(
            "reconciliation failed: actual {actual:?}, batch risk {expected:?}, expected {} records, one duplicate and one stale quote",
            config.events + 1
        )));
    }
    Ok(())
}

fn print_reconciliation(label: &str, replay: Risk, expected: Risk) {
    println!("Closing reconciliation (USD)");
    println!(
        "{:<18} {:>18} {:>18} {:>15}",
        "Metric", label, "Batch reference", "Abs error"
    );
    for (name, actual, batch, scale) in [
        ("P&L", replay.pnl_cents, expected.pnl_cents, 100.0),
        (
            "Broad sell-off",
            replay.selloff_microusd,
            expected.selloff_microusd,
            1_000_000.0,
        ),
        (
            "Sector rotation",
            replay.rotation_microusd,
            expected.rotation_microusd,
            1_000_000.0,
        ),
    ] {
        println!(
            "{name:<18} {:>18.6} {:>18.6} {:>15.6}",
            actual as f64 / scale,
            batch as f64 / scale,
            actual.abs_diff(batch) as f64 / scale
        );
    }
}

fn replay(path: &Path) -> io::Result<()> {
    let (config, actual) = journal::replay(path)?;
    let expected = batch_reference(config);
    print_reconciliation("Journal replay", actual.risk, expected);
    verify(config, actual, expected)?;
    println!(
        "PASS | replayed {} records, including one duplicate and one stale quote",
        actual.records
    );
    Ok(())
}

fn benchmark(
    config: Config,
    log_dir: Option<PathBuf>,
    live_port: Option<u16>,
    rate: Option<u64>,
) -> io::Result<()> {
    let config = config.validate()?;
    let retain_log = log_dir.is_some();
    let dir = RunDir::create(log_dir)?;
    println!(
        "Portfolio Pulse Rust stream | {} source events | {} instruments | {} partitions | {} events/batch",
        config.events,
        config.symbols,
        config.partitions,
        journal::BATCH_SIZE
    );
    let live = Arc::new(Live::new(Snapshot::default()));
    let monitor = telemetry::start(Arc::clone(&live), live_port)?;
    if let Some(rate) = rate {
        println!("Paced source: {rate} events/s");
    }
    let run = pipeline::run(config, &dir.path, &live, rate);
    live.lock().unwrap().finished = true;
    monitor.thread().unpark();
    monitor
        .join()
        .map_err(|_| io::Error::other("live telemetry thread panicked"))?;
    let mut run = run?;

    let seconds = run.elapsed.as_secs_f64();
    println!(
        "Journaled throughput: {:.0} unique events/s ({} events in {:.3} s, including final sync)",
        config.events as f64 / seconds,
        config.events,
        seconds
    );
    run.latencies.sort_unstable();
    println!(
        "First record to portfolio publication: p50 {:.3} ms | p95 {:.3} ms | p99 {:.3} ms ({} batches)",
        quantile(&run.latencies, 50),
        quantile(&run.latencies, 95),
        quantile(&run.latencies, 99),
        run.latencies.len()
    );
    println!(
        "Delivery checks: {} duplicate trade, {} superseded late quote, one delayed closing quote",
        run.totals.duplicates, run.totals.stale_quotes
    );

    let start = Instant::now();
    let (journal_config, recovered) = journal::replay(&dir.path)?;
    println!(
        "Fresh journal replay: {} records in {:.3} s",
        recovered.records,
        start.elapsed().as_secs_f64()
    );
    let expected = batch_reference(config);
    print_reconciliation("Live close", run.totals.risk, expected);
    verify(config, run.totals, expected)?;
    if journal_config != config || recovered != run.totals {
        return Err(io::Error::other(
            "journal replay differs from live risk or delivery totals",
        ));
    }
    println!("PASS | live close, fresh journal replay and independent batch agree exactly");
    if retain_log {
        println!("Journal directory: {}", dir.path.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    match execute(std::env::args_os().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("risk-stream: {error}");
            ExitCode::FAILURE
        }
    }
}

fn execute(args: Vec<std::ffi::OsString>) -> io::Result<()> {
    if args
        .first()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        println!("{HELP}");
        return Ok(());
    }
    if args.first().is_some_and(|arg| arg == "replay") {
        if args.len() != 2 {
            return Err(invalid("expected replay JOURNAL_DIRECTORY"));
        }
        return replay(Path::new(&args[1]));
    }
    let mut config = Config {
        events: 20_000_000,
        symbols: 4096,
        partitions: 8,
    };
    let (mut log_dir, mut live_port, mut rate) = (None, None, None);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let arg = arg
            .to_str()
            .ok_or_else(|| invalid("flag must be valid UTF-8"))?;
        let value = args
            .next()
            .ok_or_else(|| invalid(format!("missing value for {arg}")))?;
        let number = || {
            value
                .to_str()
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| invalid(format!("invalid number for {arg}")))
        };
        match arg {
            "--events" => config.events = number()?,
            "--symbols" => config.symbols = number()?,
            "--partitions" => config.partitions = number()?,
            "--rate" => {
                let limit = number()? as u64;
                if !(1..=100_000_000).contains(&limit) {
                    return Err(invalid("rate must be between 1 and 100000000 events/s"));
                }
                rate = Some(limit);
            }
            "--live-port" => {
                live_port =
                    Some(u16::try_from(number()?).map_err(|_| invalid("port out of range"))?)
            }
            "--log-dir" => log_dir = Some(PathBuf::from(value)),
            _ => return Err(invalid(format!("unknown option {arg}"))),
        }
    }
    benchmark(config, log_dir, live_port, rate)
}
