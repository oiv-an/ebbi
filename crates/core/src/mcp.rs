use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use ebbi_contract::ToolSpec;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::config::McpServer;

/// Protocol revision offered to servers; the revision the server answers with is used afterwards.
const PROTOCOL: &str = "2025-06-18";
const OUTPUT_LIMIT: usize = 60_000;
const NAME_LIMIT: usize = 64;
const TOOLS_PER_SERVER: usize = 300;
/// Images of one tool call passed on to the model, and the size cap of one image (base64 chars).
const IMAGES_PER_CALL: usize = 4;
const IMAGE_LIMIT: usize = 6_000_000;

/// Image returned by a tool: MIME type and base64 data.
#[derive(Clone)]
pub struct Image {
    pub mime: String,
    pub data: String,
}

#[derive(Clone)]
struct Session {
    /// `Mcp-Session-Id` given by the server; stateless servers give none.
    id: Option<String>,
    protocol: String,
}

struct McpTool {
    /// Tool name on the server; `spec.name` is the name shown to the model.
    real: String,
    spec: ToolSpec,
}

struct Conn {
    server: McpServer,
    session: RwLock<Option<Session>>,
    tools: RwLock<Vec<McpTool>>,
    /// Text of the last failed background reconnect.
    last_error: RwLock<String>,
}

/// Client for MCP servers over Streamable HTTP (JSON-RPC in POST requests, answers as JSON or SSE).
/// Every tool of a server is offered to the model as `mcp_<server>_<tool>`.
pub struct Mcp {
    http: reqwest::Client,
    conns: Vec<Conn>,
    next_id: AtomicU64,
}

fn clean(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

impl Mcp {
    /// Connects to every configured server once. A server that is down does not stop the core:
    /// it is retried in the background and its tools appear when it answers.
    pub async fn start(servers: &[McpServer]) -> Result<Arc<Self>> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(300))
            .build()?;
        let conns = servers
            .iter()
            .map(|s| Conn { server: s.clone(), session: RwLock::new(None), tools: RwLock::new(Vec::new()), last_error: RwLock::new(String::new()) })
            .collect();
        let mcp = Arc::new(Self { http, conns, next_id: AtomicU64::new(1) });
        for c in &mcp.conns {
            match mcp.connect(c).await {
                Ok(n) => eprintln!("mcp {}: {n} tools", c.server.name),
                Err(e) => eprintln!("mcp {}: {e}", c.server.name),
            }
        }
        if !mcp.conns.is_empty() {
            let bg = mcp.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    for c in &bg.conns {
                        let down = c.session.read().unwrap().is_none();
                        if !down { continue; }
                        match bg.connect(c).await {
                            Ok(n) => eprintln!("mcp {}: {n} tools", c.server.name),
                            // Logged only when the reason changes, so a server that stays down does not flood the log.
                            Err(e) => {
                                let text = e.to_string();
                                let mut last = c.last_error.write().unwrap();
                                if *last != text {
                                    eprintln!("mcp {}: {text}", c.server.name);
                                    *last = text;
                                }
                            }
                        }
                    }
                }
            });
        }
        Ok(mcp)
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.conns.iter().flat_map(|c| c.tools.read().unwrap().iter().map(|t| t.spec.clone()).collect::<Vec<_>>()).collect()
    }

    pub fn has(&self, exposed: &str) -> bool {
        self.find(exposed).is_some()
    }

    fn find(&self, exposed: &str) -> Option<(&Conn, String)> {
        self.conns.iter().find_map(|c| {
            let tools = c.tools.read().unwrap();
            tools.iter().find(|t| t.spec.name == exposed).map(|t| (c, t.real.clone()))
        })
    }

    /// One POST to the server. With `want_id` it waits for the JSON-RPC answer with that id;
    /// without it the body is a notification and nothing is read back.
    async fn post(&self, c: &Conn, body: &Value, want_id: Option<u64>) -> Result<(Option<String>, Value)> {
        let session = c.session.read().unwrap().clone();
        let mut req = self.http.post(&c.server.url).header("Accept", "application/json, text/event-stream").json(body);
        if !c.server.token.is_empty() { req = req.bearer_auth(&c.server.token); }
        if !c.server.host.is_empty() { req = req.header("Host", &c.server.host); }
        if let Some(s) = &session {
            req = req.header("MCP-Protocol-Version", &s.protocol);
            if let Some(id) = &s.id { req = req.header("Mcp-Session-Id", id); }
        }
        // The URL may carry a key: keep it out of error texts.
        let resp = req.send().await.map_err(|e| anyhow!("request failed: {}", e.without_url()))?;
        let status = resp.status();
        let sid = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()).map(str::to_string);
        let is_sse = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|v| v.contains("text/event-stream"));
        if !status.is_success() {
            let short: String = resp.text().await.unwrap_or_default().chars().take(300).collect();
            bail!("HTTP {}: {short}", status.as_u16());
        }
        let Some(want) = want_id else { return Ok((sid, Value::Null)) };
        if !is_sse {
            let text = resp.text().await.map_err(|e| anyhow!("read failed: {}", e.without_url()))?;
            let v = serde_json::from_str(&text).map_err(|e| anyhow!("invalid JSON from the server: {e}"))?;
            return Ok((sid, v));
        }
        // SSE: events are separated by an empty line; the answer is the event with our id.
        let answer = |data: &str| -> Option<Value> {
            let v: Value = serde_json::from_str(data).ok()?;
            (v["id"].as_u64() == Some(want) && (v.get("result").is_some() || v.get("error").is_some())).then_some(v)
        };
        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        let mut data = String::new();
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk.map_err(|e| anyhow!("stream failed: {}", e.without_url()))?);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&raw);
                let line = line.trim_end_matches(['\r', '\n']);
                if line.is_empty() {
                    if let Some(v) = answer(&data) { return Ok((sid, v)); }
                    data.clear();
                } else if let Some(d) = line.strip_prefix("data:") {
                    if !data.is_empty() { data.push('\n'); }
                    data.push_str(d.trim_start());
                }
            }
        }
        match answer(&data) {
            Some(v) => Ok((sid, v)),
            None => bail!("stream ended without an answer"),
        }
    }

    async fn rpc(&self, c: &Conn, method: &str, params: Value) -> Result<(Option<String>, Value)> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let body = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let (sid, v) = self.post(c, &body, Some(id)).await?;
        if let Some(e) = v.get("error") {
            bail!("{}", e["message"].as_str().map(str::to_string).unwrap_or_else(|| e.to_string()));
        }
        Ok((sid, v["result"].clone()))
    }

    /// Handshake + tool list. Returns the number of tools. On failure the server counts as down.
    async fn connect(&self, c: &Conn) -> Result<usize> {
        *c.session.write().unwrap() = None;
        let r = self.handshake(c).await;
        if r.is_err() { *c.session.write().unwrap() = None; }
        r
    }

    async fn handshake(&self, c: &Conn) -> Result<usize> {
        let (sid, init) = self.rpc(c, "initialize", json!({
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": { "name": "ebbi-core", "version": env!("CARGO_PKG_VERSION") }
        })).await?;
        let protocol = init["protocolVersion"].as_str().unwrap_or(PROTOCOL).to_string();
        *c.session.write().unwrap() = Some(Session { id: sid, protocol });
        self.post(c, &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }), None).await?;

        let prefix = format!("mcp_{}_", clean(&c.server.name));
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let params = match &cursor { Some(cu) => json!({ "cursor": cu }), None => json!({}) };
            let (_, r) = self.rpc(c, "tools/list", params).await?;
            for t in r["tools"].as_array().into_iter().flatten() {
                let Some(real) = t["name"].as_str() else { continue };
                let exposed: String = format!("{prefix}{}", clean(real)).chars().take(NAME_LIMIT).collect();
                let schema = if t["inputSchema"].is_object() { t["inputSchema"].clone() } else { json!({ "type": "object", "properties": {} }) };
                let description: String = format!("[MCP server `{}`] {}", c.server.name, t["description"].as_str().unwrap_or("")).chars().take(1024).collect();
                tools.push(McpTool { real: real.to_string(), spec: ToolSpec::new(&exposed, &description, schema) });
            }
            cursor = r["nextCursor"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
            if cursor.is_none() || tools.len() >= TOOLS_PER_SERVER { break; }
        }
        let n = tools.len();
        *c.tools.write().unwrap() = tools;
        Ok(n)
    }

    /// Ends the sessions on all servers (HTTP DELETE), so they can free what a session holds.
    /// Called on shutdown; failures are ignored.
    pub async fn close(&self) {
        for c in &self.conns {
            let session = c.session.write().unwrap().take();
            let Some(Session { id: Some(id), protocol }) = session else { continue };
            let mut req = self.http.delete(&c.server.url)
                .header("Mcp-Session-Id", id)
                .header("MCP-Protocol-Version", protocol)
                .timeout(Duration::from_secs(3));
            if !c.server.token.is_empty() { req = req.bearer_auth(&c.server.token); }
            if !c.server.host.is_empty() { req = req.header("Host", &c.server.host); }
            match req.send().await {
                Ok(r) => eprintln!("mcp {}: session closed (HTTP {})", c.server.name, r.status().as_u16()),
                Err(e) => eprintln!("mcp {}: session not closed: {}", c.server.name, e.without_url()),
            }
        }
    }

    /// Calls a tool by the name shown to the model and returns its text output.
    pub async fn call(&self, exposed: &str, args: &Value) -> Result<String> {
        Ok(self.call_full(exposed, args).await?.0)
    }

    /// Like `call`, plus the images the tool returned (the text holds a placeholder for each).
    pub async fn call_full(&self, exposed: &str, args: &Value) -> Result<(String, Vec<Image>)> {
        let (c, real) = self.find(exposed).ok_or_else(|| anyhow!("unknown MCP tool `{exposed}`"))?;
        let down = c.session.read().unwrap().is_none();
        if down { self.connect(c).await.map_err(|e| anyhow!("MCP server `{}` is unavailable: {e}", c.server.name))?; }
        let params = json!({ "name": real, "arguments": if args.is_object() { args.clone() } else { json!({}) } });
        let result = match self.rpc(c, "tools/call", params.clone()).await {
            Ok((_, r)) => r,
            // 404 = the server dropped the session (restart, expiry): open a new one and repeat once.
            Err(e) if e.to_string().starts_with("HTTP 404") => {
                self.connect(c).await?;
                self.rpc(c, "tools/call", params).await?.1
            }
            Err(e) => return Err(e),
        };
        let mut parts: Vec<String> = Vec::new();
        let mut images: Vec<Image> = Vec::new();
        for item in result["content"].as_array().into_iter().flatten() {
            match item["type"].as_str().unwrap_or("") {
                "text" => parts.push(item["text"].as_str().unwrap_or("").to_string()),
                "image" => {
                    let mime = item["mimeType"].as_str().unwrap_or("image/png");
                    let data = item["data"].as_str().unwrap_or("");
                    let fits = !data.is_empty() && data.len() <= IMAGE_LIMIT && images.len() < IMAGES_PER_CALL;
                    if fits && mime.starts_with("image/") && !mime.contains([';', ',', ' ']) {
                        parts.push(format!("[image {mime}, {} KB]", data.len() * 3 / 4 / 1024));
                        images.push(Image { mime: mime.to_string(), data: data.to_string() });
                    } else {
                        parts.push("[image content omitted]".to_string());
                    }
                }
                other => parts.push(format!("[{other} content omitted]")),
            }
        }
        if parts.is_empty() && !result["structuredContent"].is_null() { parts.push(result["structuredContent"].to_string()); }
        let text = parts.join("\n");
        let total = text.chars().count();
        let text = if total > OUTPUT_LIMIT {
            format!("{}\n… (output truncated, {total} chars in total)", text.chars().take(OUTPUT_LIMIT).collect::<String>())
        } else if text.is_empty() {
            "(empty result)".to_string()
        } else {
            text
        };
        if result["isError"] == true { bail!("{text}"); }
        Ok((text, images))
    }
}
