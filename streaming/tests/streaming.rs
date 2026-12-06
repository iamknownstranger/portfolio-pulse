use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const BIN: &str = env!("CARGO_BIN_EXE_risk-stream");

fn checked(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("risk-stream-test-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn replay(path: &Path) -> Output {
    Command::new(BIN).arg("replay").arg(path).output().unwrap()
}

#[test]
fn fresh_replay_rejects_unsealed_corrupt_and_truncated_journals() {
    let scratch = Scratch::new();
    let log = scratch.0.join("retained");
    let output = checked(
        Command::new(BIN)
            .args([
                "--events",
                "25003",
                "--symbols",
                "256",
                "--partitions",
                "8",
                "--log-dir",
            ])
            .arg(&log)
            .output()
            .unwrap(),
    );
    assert!(output.contains("Fresh journal replay: 25004 records"));
    assert!(output.contains("p95"));
    assert!(
        output.contains(
            "PASS | live close, fresh journal replay and independent batch agree exactly"
        )
    );
    assert!(checked(replay(&log)).contains("PASS | replayed 25004 records"));

    let manifest = log.join("manifest.txt");
    let pending = log.join("manifest.pending");
    fs::rename(&manifest, &pending).unwrap();
    assert!(!replay(&log).status.success());
    fs::rename(pending, manifest).unwrap();

    let mut data = OpenOptions::new()
        .read(true)
        .write(true)
        .open(log.join("partition-00.log"))
        .unwrap();
    data.seek(SeekFrom::Start(12)).unwrap();
    let mut first_price_byte = [0];
    data.read_exact(&mut first_price_byte).unwrap();
    data.seek(SeekFrom::Start(12)).unwrap();
    data.write_all(&[first_price_byte[0] ^ 1]).unwrap();
    data.sync_all().unwrap();
    let corrupted = replay(&log);
    assert!(!corrupted.status.success());
    assert!(String::from_utf8_lossy(&corrupted.stderr).contains("checksum mismatch"));

    data.set_len(data.metadata().unwrap().len() - 1).unwrap();
    drop(data);
    let truncated = replay(&log);
    assert!(!truncated.status.success());
    assert!(String::from_utf8_lossy(&truncated.stderr).contains("log length mismatch"));
}

#[test]
fn close_is_identical_with_one_or_many_partitions() {
    let mut expected = None;
    for partitions in ["1", "4", "8", "16"] {
        let output = checked(
            Command::new(BIN)
                .args([
                    "--events",
                    "513",
                    "--symbols",
                    "256",
                    "--partitions",
                    partitions,
                ])
                .output()
                .unwrap(),
        );
        let close = output
            .lines()
            .filter(|line| {
                line.starts_with("P&L")
                    || line.starts_with("Broad sell-off")
                    || line.starts_with("Sector rotation")
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(close.lines().count(), 3);
        assert_eq!(expected.get_or_insert_with(|| close.clone()), &close);
    }
}

#[test]
fn executable_serves_live_risk_during_a_paced_stream() {
    let mut child = Command::new(BIN)
        .args([
            "--events",
            "48000",
            "--symbols",
            "64",
            "--partitions",
            "4",
            "--rate",
            "40000",
            "--live-port",
            "0",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    line.clear();
    stdout.read_line(&mut line).unwrap();
    let address = line
        .trim()
        .strip_prefix("Live SSE: http://")
        .unwrap()
        .strip_suffix("/events")
        .unwrap();
    let mut client = TcpStream::connect(address).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    client
        .write_all(b"GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut body = String::new();
    client.read_to_string(&mut body).unwrap();
    assert!(body.starts_with("HTTP/1.1 200 OK"));
    assert!(body.matches("\"finished\":false").count() >= 2);
    assert!(body.contains("\"records\":48001,\"duplicates\":1,\"stale_quotes\":1"));
    assert!(body.contains("\"finished\":true"));
    let mut trailing_output = String::new();
    stdout.read_to_string(&mut trailing_output).unwrap();
    assert!(child.wait().unwrap().success(), "{trailing_output}");
}
