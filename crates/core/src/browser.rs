//! The browser bundled in the image runs only while it is used.
//!
//! The container supervisor (`docker/entrypoint.sh`) opens and closes it; the core only marks every use and
//! waits until the browser is ready. The contract is two files, so it also holds for `ebbi-core` commands
//! started next to the server:
//! - `used`: its mtime is the last use. It is touched BEFORE `ready` is looked at.
//! - `ready`: exists while the browser can be used; holds an id that is new after every start.

use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Result, anyhow, bail};

pub const MCP_URL: &str = "http://127.0.0.1:9010/mcp";
pub const VIEW_URL: &str = "http://127.0.0.1:6080";

const USED: &str = "/run/ebbi-browser/used";
const READY: &str = "/run/ebbi-browser/ready";
/// Closing (15 s at most) and a slow start together.
const WAIT: Duration = Duration::from_secs(90);

/// The address (MCP or viewer) belongs to the bundled browser and the supervisor manages it.
pub fn manages(url: &str) -> bool {
    (url == MCP_URL || url == VIEW_URL) && Path::new(USED).exists()
}

/// Marks a use: the time without use is counted from now.
pub fn touch() -> Result<()> {
    std::fs::File::options().write(true).open(USED)
        .and_then(|f| f.set_modified(SystemTime::now()))
        .map_err(|e| anyhow!("the browser cannot be opened: {e}"))
}

/// Marks a use and waits until the browser is ready, opening it if it is closed.
/// Returns the id of this start: a new id means that earlier MCP sessions are gone.
pub async fn wake() -> Result<String> {
    touch()?;
    let begin = Instant::now();
    loop {
        let id = std::fs::read_to_string(READY).unwrap_or_default();
        if !id.trim().is_empty() {
            if begin.elapsed() > Duration::from_secs(1) { eprintln!("browser: ready after {} s", begin.elapsed().as_secs()); }
            return Ok(id.trim().to_string());
        }
        if begin.elapsed() > WAIT { bail!("the browser did not start within {} s", WAIT.as_secs()); }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}
