//! Short-lived memory of the MCP sub-agent in Redis: what it did in a topic during the last hour.
//! Optional: without Redis, or while it is down, the sub-agent simply starts from scratch.

use std::time::Duration;

use anyhow::{Result, bail};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

/// Kept this long after the last use.
pub const KEEP: Duration = Duration::from_secs(3600);
const TIMEOUT: Duration = Duration::from_secs(3);
/// Larger answers are not ours.
const VALUE_LIMIT: usize = 16_000_000;

pub struct Scratch {
    /// `host:port`; empty = off.
    addr: String,
}

fn key(chat_id: i64, thread_id: i64) -> String {
    format!("ebbi:mcp:{chat_id}:{thread_id}")
}

impl Scratch {
    pub fn new(addr: &str) -> Self {
        Self { addr: addr.to_string() }
    }

    /// Messages of the earlier runs in this topic; empty when there are none.
    pub async fn load(&self, chat_id: i64, thread_id: i64) -> Vec<Value> {
        let found = self.command(&["GET", &key(chat_id, thread_id)]).await;
        found.and_then(|v| Ok(match v { Some(raw) => serde_json::from_slice(&raw)?, None => Vec::new() })).unwrap_or_else(|e| {
            eprintln!("sub-agent memory: not loaded: {e}");
            Vec::new()
        })
    }

    pub async fn save(&self, chat_id: i64, thread_id: i64, messages: &[Value]) {
        let body = Value::from(messages.to_vec()).to_string();
        if let Err(e) = self.command(&["SET", &key(chat_id, thread_id), &body, "EX", &KEEP.as_secs().to_string()]).await {
            eprintln!("sub-agent memory: not saved: {e}");
        }
    }

    pub async fn forget(&self, chat_id: i64, thread_id: i64) {
        if let Err(e) = self.command(&["DEL", &key(chat_id, thread_id)]).await { eprintln!("sub-agent memory: not cleared: {e}"); }
    }

    /// One command on its own connection. `None` = no such key, or Redis is not configured.
    async fn command(&self, parts: &[&str]) -> Result<Option<Vec<u8>>> {
        if self.addr.is_empty() { return Ok(None); }
        match tokio::time::timeout(TIMEOUT, self.exchange(parts)).await {
            Ok(r) => r,
            Err(_) => bail!("no answer from Redis within {} s", TIMEOUT.as_secs()),
        }
    }

    async fn exchange(&self, parts: &[&str]) -> Result<Option<Vec<u8>>> {
        let mut request = format!("*{}\r\n", parts.len());
        for p in parts { request.push_str(&format!("${}\r\n{p}\r\n", p.len())); }
        let mut stream = BufReader::new(TcpStream::connect(&self.addr).await?);
        stream.write_all(request.as_bytes()).await?;
        stream.flush().await?;
        let mut line = String::new();
        stream.read_line(&mut line).await?;
        let line = line.trim_end();
        if let Some(e) = line.strip_prefix('-') { bail!("Redis: {e}"); }
        let Some(len) = line.strip_prefix('$') else {
            if line.starts_with(['+', ':']) { return Ok(None); }
            bail!("unexpected answer from Redis");
        };
        let len: i64 = len.parse()?;
        if len < 0 { return Ok(None); }
        if len as usize > VALUE_LIMIT { bail!("the stored value is too large"); }
        let mut body = vec![0; len as usize];
        stream.read_exact(&mut body).await?;
        Ok(Some(body))
    }
}
