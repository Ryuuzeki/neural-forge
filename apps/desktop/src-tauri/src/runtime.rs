use std::env;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

use crate::job::{RuntimeJob, RuntimeProcess};

const PROTOCOL: u16 = 1;
const FRAME_LIMIT: usize = 1024;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(15);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_TIMEOUT: Duration = Duration::from_secs(45);

struct LaunchPaths {
    python: PathBuf,
    assets: PathBuf,
    examples: PathBuf,
    state: PathBuf,
}

impl LaunchPaths {
    fn from_env() -> io::Result<Self> {
        let paths = Self {
            python: required_absolute("NEURALFORGE_DESKTOP_PYTHON")?,
            assets: required_absolute("NEURALFORGE_DESKTOP_ASSETS")?,
            examples: required_absolute("NEURALFORGE_DESKTOP_EXAMPLES")?,
            state: required_absolute("NEURALFORGE_DESKTOP_STATE")?,
        };
        if !paths.python.is_file()
            || !paths.assets.join("index.html").is_file()
            || !paths.examples.is_dir()
        {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "Runtime or Studio assets are incomplete",
            ));
        }
        Ok(paths)
    }
}

fn required_absolute(name: &str) -> io::Result<PathBuf> {
    let path = env::var_os(name).map(PathBuf::from);
    path.filter(|path| path.is_absolute()).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Set {name} to an absolute path"),
        )
    })
}

fn random_nonce() -> io::Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes)
        .map_err(|_| io::Error::other("Secure random source unavailable"))?;
    let mut nonce = String::with_capacity(64);
    for byte in bytes {
        write!(&mut nonce, "{byte:02x}").expect("writing to String cannot fail");
    }
    Ok(nonce)
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Reply {
    Ready {
        protocol: u16,
        nonce: String,
        port: u16,
        pid: u32,
    },
    Busy {
        nonce: String,
    },
    Stopping {
        nonce: String,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum StopState {
    Stopped,
    Busy,
}

pub struct Backend {
    process: RuntimeProcess,
    input: ChildStdin,
    replies: Receiver<io::Result<Vec<u8>>>,
    nonce: String,
    port: u16,
    _job: RuntimeJob,
}

impl Backend {
    pub fn start() -> io::Result<Self> {
        let paths = LaunchPaths::from_env()?;
        let nonce = random_nonce()?;
        let job = RuntimeJob::new()?;
        let mut child = Command::new(paths.python)
            .args(["-I", "-u", "-m", "neural_forge", "desktop-backend"])
            .arg("--assets")
            .arg(paths.assets)
            .arg("--examples")
            .arg(paths.examples)
            .arg("--state-root")
            .arg(paths.state)
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        if let Err(error) = job.attach(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        let mut input = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("Missing runtime input pipe"))?;
        let output = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("Missing runtime output pipe"))?;
        let (sender, replies) = mpsc::sync_channel(2);
        thread::Builder::new()
            .name("runtime-pipe".into())
            .spawn(move || {
                let mut reader = BufReader::new(output);
                loop {
                    let frame = read_frame(&mut reader);
                    let finished = frame.is_err();
                    if sender.send(frame).is_err() || finished {
                        return;
                    }
                }
            })?;
        send(
            &mut input,
            &json!({"type":"start", "protocol": PROTOCOL, "nonce": nonce}),
        )?;
        let (port, pid) = validate_ready(receive(&replies, STARTUP_TIMEOUT)?, &nonce)?;
        let process = job.contain_ready_process(pid)?;
        probe_health(port)?;
        Ok(Self {
            process,
            input,
            replies,
            nonce,
            port,
            _job: job,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn stop(&mut self, cancel_active: bool) -> io::Result<StopState> {
        if self.process.wait(Duration::ZERO)? {
            return Ok(StopState::Stopped);
        }
        let stop = json!({"type":"stop", "nonce":self.nonce, "cancel_active":cancel_active});
        match send(&mut self.input, &stop).and_then(|_| receive(&self.replies, RESPONSE_TIMEOUT)) {
            Ok(Reply::Busy { nonce }) if nonce == self.nonce => return Ok(StopState::Busy),
            Ok(Reply::Stopping { nonce }) if nonce == self.nonce => {}
            Ok(_) => return Err(invalid("Unexpected runtime shutdown reply")),
            Err(_) if self.process.wait(Duration::ZERO)? => return Ok(StopState::Stopped),
            Err(error) => return Err(error),
        }
        if self.process.wait(STOP_TIMEOUT)? {
            Ok(StopState::Stopped)
        } else {
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Runtime is still shutting down",
            ))
        }
    }
}

fn send(input: &mut ChildStdin, message: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *input, message)?;
    input.write_all(b"\n")?;
    input.flush()
}

fn receive(replies: &Receiver<io::Result<Vec<u8>>>, timeout: Duration) -> io::Result<Reply> {
    let frame = replies
        .recv_timeout(timeout)
        .map_err(|error| match error {
            RecvTimeoutError::Timeout => {
                io::Error::new(io::ErrorKind::TimedOut, "Runtime pipe timed out")
            }
            RecvTimeoutError::Disconnected => {
                io::Error::new(io::ErrorKind::UnexpectedEof, "Runtime pipe closed")
            }
        })??;
    serde_json::from_slice(&frame).map_err(|_| invalid("Malformed runtime reply"))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn validate_ready(reply: Reply, expected_nonce: &str) -> io::Result<(u16, u32)> {
    match reply {
        Reply::Ready {
            protocol: PROTOCOL,
            nonce,
            port,
            pid,
        } if nonce == expected_nonce && port != 0 && pid != 0 => Ok((port, pid)),
        _ => Err(invalid("Runtime readiness handshake did not match")),
    }
}

fn read_frame(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut frame = Vec::new();
    let size = reader
        .take((FRAME_LIMIT + 1) as u64)
        .read_until(b'\n', &mut frame)?;
    if size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Runtime pipe closed",
        ));
    }
    if size > FRAME_LIMIT || frame.last() != Some(&b'\n') {
        return Err(invalid("Runtime reply exceeded its frame boundary"));
    }
    Ok(frame)
}

fn probe_health(port: u16) -> io::Result<()> {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let timeout = Duration::from_secs(2);
    let mut connection = TcpStream::connect_timeout(&address, timeout)?;
    connection.set_read_timeout(Some(timeout))?;
    connection.set_write_timeout(Some(timeout))?;
    write!(
        connection,
        "GET /api/v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    )?;
    let mut response = String::new();
    connection.take(4097).read_to_string(&mut response)?;
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .ok_or_else(|| invalid("Invalid runtime health response"))?;
    let status = headers
        .lines()
        .next()
        .and_then(|value| value.split_whitespace().nth(1));
    let payload: Value =
        serde_json::from_str(body).map_err(|_| invalid("Invalid runtime health payload"))?;
    if response.len() > 4096
        || status != Some("200")
        || payload.get("ok") != Some(&Value::Bool(true))
    {
        return Err(invalid("Runtime did not report healthy"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reader_preserves_private_frame_boundaries() {
        let mut input = Cursor::new(b"{}\n[]\n");
        assert_eq!(read_frame(&mut input).unwrap(), b"{}\n");
        assert_eq!(read_frame(&mut input).unwrap(), b"[]\n");
        assert_eq!(
            read_frame(&mut input).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(read_frame(&mut Cursor::new(vec![b'a'; FRAME_LIMIT + 1])).is_err());
        assert!(read_frame(&mut Cursor::new(b"{}")).is_err());
    }

    #[test]
    fn ready_requires_nonce_protocol_and_usable_address() {
        let frame = |protocol, nonce: &str, port| Reply::Ready {
            protocol,
            nonce: nonce.into(),
            port,
            pid: 20,
        };
        assert_eq!(
            validate_ready(frame(1, "expected", 8765), "expected").unwrap(),
            (8765, 20)
        );
        assert!(validate_ready(frame(1, "other", 8765), "expected").is_err());
        assert!(validate_ready(frame(2, "expected", 8765), "expected").is_err());
        assert!(validate_ready(frame(1, "expected", 0), "expected").is_err());
    }
}
