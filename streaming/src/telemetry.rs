use crate::pipeline::{Live, Snapshot};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const INTERVAL: Duration = Duration::from_millis(250);

fn emit(client: &mut impl Write, snapshot: Snapshot) -> io::Result<()> {
    let total = snapshot.totals;
    writeln!(client, "id: {}", snapshot.revision)?;
    writeln!(client, "event: risk")?;
    writeln!(
        client,
        "data: {{\"records\":{},\"duplicates\":{},\"stale_quotes\":{},\"pnl_cents\":{},\"selloff_microusd\":{},\"rotation_microusd\":{},\"finished\":{}}}\n",
        total.records,
        total.duplicates,
        total.stale_quotes,
        total.risk.pnl_cents,
        total.risk.selloff_microusd,
        total.risk.rotation_microusd,
        snapshot.finished
    )?;
    client.flush()
}

fn serve(mut client: TcpStream, live: &Live) -> io::Result<()> {
    client.set_write_timeout(Some(Duration::from_secs(1)))?;
    let mut headers = [0; 8192];
    let mut used = 0;
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut end = None;
    while used < headers.len() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        client.set_read_timeout(Some(left))?;
        let bytes = client.read(&mut headers[used..])?;
        if bytes == 0 {
            break;
        }
        let start = used.saturating_sub(3);
        used += bytes;
        end = headers[start..used]
            .windows(4)
            .position(|part| part == b"\r\n\r\n")
            .map(|index| start + index);
        if end.is_some() {
            break;
        }
    }
    let request = end
        .and_then(|end| std::str::from_utf8(&headers[..end]).ok())
        .and_then(|headers| headers.split("\r\n").next());
    if !matches!(
        request,
        Some("GET /events HTTP/1.1" | "GET /events HTTP/1.0")
    ) {
        return client.write_all(
            b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
        );
    }
    client.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    let mut previous = None;
    loop {
        let snapshot = *live.lock().unwrap();
        if (snapshot.revision > 0 && previous != Some(snapshot.revision)) || snapshot.finished {
            emit(&mut client, snapshot)?;
            previous = Some(snapshot.revision);
        }
        if snapshot.finished {
            return Ok(());
        }
        thread::sleep(INTERVAL);
    }
}

pub fn start(live: Arc<Live>, port: Option<u16>) -> io::Result<JoinHandle<()>> {
    let listener = if let Some(port) = port {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        listener.set_nonblocking(true)?;
        println!("Live SSE: http://{}/events", listener.local_addr()?);
        Some(listener)
    } else {
        None
    };
    Ok(thread::spawn(move || {
        let mut clients: Vec<JoinHandle<()>> = Vec::new();
        let mut previous_records = 0;
        let mut previous_tick = Instant::now();
        let mut next_tick = previous_tick + INTERVAL;
        loop {
            let snapshot = *live.lock().unwrap();
            if let Some(listener) = &listener {
                clients.retain(|client| !client.is_finished());
                while clients.len() < 8 {
                    let Ok((client, _)) = listener.accept() else {
                        break;
                    };
                    let live = Arc::clone(&live);
                    clients.push(thread::spawn(move || {
                        let _ = serve(client, &live);
                    }));
                }
            }
            let now = Instant::now();
            if now >= next_tick || snapshot.finished {
                let total = snapshot.totals;
                let rate = (total.records - previous_records) as f64
                    / now.duration_since(previous_tick).as_secs_f64();
                println!(
                    "Live | {:>10} records | {:>10.0} records/s | P&L {:>11.2} USD | Sell-off {:>12.6} | Rotation {:>12.6}",
                    total.records,
                    rate,
                    total.risk.pnl_cents as f64 / 100.0,
                    total.risk.selloff_microusd as f64 / 1_000_000.0,
                    total.risk.rotation_microusd as f64 / 1_000_000.0
                );
                previous_records = total.records;
                previous_tick = now;
                next_tick = now + INTERVAL;
            }
            if snapshot.finished {
                for client in clients {
                    let _ = client.join();
                }
                return;
            }
            thread::park_timeout(Duration::from_millis(25));
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Risk, Totals};
    use std::io::{BufRead, BufReader};

    #[test]
    fn sse_publishes_interim_and_completed_risk_over_http() {
        let live = Live::new(Snapshot {
            revision: 1,
            ..Snapshot::default()
        });
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        thread::scope(|scope| {
            let server = scope.spawn(|| {
                let (request, _) = listener.accept().unwrap();
                serve(request, &live).unwrap();
            });
            client
                .write_all(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut reader = BufReader::new(client);
            let mut initial = String::new();
            while !initial.contains("\"finished\":false") {
                assert_ne!(reader.read_line(&mut initial).unwrap(), 0);
            }
            assert!(initial.starts_with("HTTP/1.1 200 OK"));
            assert!(initial.contains("Content-Type: text/event-stream"));
            assert!(initial.contains("id: 1\nevent: risk"));
            *live.lock().unwrap() = Snapshot {
                totals: Totals {
                    records: 12,
                    risk: Risk {
                        pnl_cents: 345,
                        ..Risk::default()
                    },
                    ..Totals::default()
                },
                revision: 2,
                finished: true,
            };
            let mut final_frame = String::new();
            reader.read_to_string(&mut final_frame).unwrap();
            assert!(final_frame.contains("id: 2\nevent: risk"));
            assert!(final_frame.contains("\"records\":12"));
            assert!(final_frame.contains("\"pnl_cents\":345"));
            assert!(final_frame.contains("\"finished\":true"));
            server.join().unwrap();
        });
    }
}
