use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use ebbi_contract::ToolSpec;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::browser;
use crate::config::McpServer;
use crate::secret::Vault;
use crate::store::Store;

/// Protocol revision offered to servers; the revision the server answers with is used afterwards.
const PROTOCOL: &str = "2025-06-18";
const OUTPUT_LIMIT: usize = 60_000;
const NAME_LIMIT: usize = 64;
const TOOLS_PER_SERVER: usize = 300;
/// Servers the agent connected itself (`mcp_add`) are kept under this key of the system database.
const ADDED_KEY: &str = "mcp_servers";
/// Connecting a new server must not hold the conversation for long.
const ADD_TIMEOUT: Duration = Duration::from_secs(40);
/// Usage notes of one server given to the sub-agent that works with it, in characters.
const NOTES_LIMIT: usize = 4_000;
/// What the main agent sees of one server: its tool signatures and the start of its notes, in characters.
const SIGNATURES_LIMIT: usize = 2_500;
const ABOUT_LIMIT: usize = 300;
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
    /// Connected by the agent, not from the environment: it may be removed or replaced.
    added: bool,
    /// Usage notes the server gives in its handshake.
    notes: RwLock<String>,
    session: RwLock<Option<Session>>,
    tools: RwLock<Vec<McpTool>>,
    /// Why the last connection attempt failed; empty after a success.
    last_error: RwLock<String>,
    /// The bundled browser: closed while nobody uses it, opened by the next call.
    browser: bool,
    /// Which start of the browser the session belongs to.
    browser_start: RwLock<String>,
}

/// Client for MCP servers over Streamable HTTP (JSON-RPC in POST requests, answers as JSON or SSE).
/// Every tool of a server is offered to sub-agents as `mcp_<server>_<tool>`; the main agent gets only `overview`
/// and calls single tools by server and tool name (`resolve`).
pub struct Mcp {
    http: reqwest::Client,
    conns: RwLock<Vec<Arc<Conn>>>,
    next_id: AtomicU64,
    store: Arc<Store>,
    vault: Vault,
    /// One change of the server list at a time.
    editing: tokio::sync::Mutex<()>,
}

impl Conn {
    fn new(server: McpServer, added: bool) -> Arc<Self> {
        let browser = !added && browser::manages(&server.url);
        Arc::new(Self {
            server, added, notes: RwLock::new(String::new()), session: RwLock::new(None),
            tools: RwLock::new(Vec::new()), last_error: RwLock::new(String::new()),
            browser, browser_start: RwLock::new(String::new()),
        })
    }

    /// A closed browser whose tools are known counts as up: the next call opens it, the background retry must not.
    fn up(&self) -> bool {
        self.session.read().unwrap().is_some() || (self.browser && !self.tools.read().unwrap().is_empty())
    }

    /// The server refused the last connection for lack of a (valid) key.
    fn wants_key(&self) -> bool {
        !self.up() && refused(&self.last_error.read().unwrap())
    }
}

/// Short tool list: `name(required*, optional)`. Tools that do not fit are only counted.
fn signatures(tools: &[McpTool]) -> String {
    let mut out = String::new();
    for (i, t) in tools.iter().enumerate() {
        let schema = &t.spec.parameters;
        let required: Vec<&str> = schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let args: Vec<String> = schema["properties"].as_object().into_iter().flatten()
            .map(|(k, _)| if required.contains(&k.as_str()) { format!("{k}*") } else { k.clone() }).collect();
        let one = format!("{}({})", t.real, args.join(", "));
        if out.len() + one.len() > SIGNATURES_LIMIT {
            out.push_str(&format!(" … and {} more, see them through `mcp_run`", tools.len() - i));
            break;
        }
        if !out.is_empty() { out.push_str(", "); }
        out.push_str(&one);
    }
    out
}

fn refused(error: &str) -> bool {
    error.starts_with("HTTP 401") || error.starts_with("HTTP 403")
}

/// A stored key is bound to the name and the address: it is never sent to another server.
fn key_context(name: &str, url: &str) -> String {
    format!("{name}\n{url}")
}

/// Address without the query: it may carry a key.
fn shown_url(url: &str) -> &str {
    url.split(['?', '#']).next().unwrap_or(url)
}

fn clean(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

impl Mcp {
    /// Connects to every configured server once. A server that is down does not stop the core:
    /// it is retried in the background and its tools appear when it answers.
    pub async fn start(servers: &[McpServer], store: Arc<Store>, vault: Vault) -> Result<Arc<Self>> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(300))
            .build()?;
        let mut conns: Vec<Arc<Conn>> = servers.iter().map(|s| Conn::new(s.clone(), false)).collect();
        let saved: Value = store.kv_get(ADDED_KEY).and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        for v in saved.as_array().into_iter().flatten() {
            let text = |k: &str| v[k].as_str().unwrap_or("").to_string();
            let (name, url, sealed) = (text("name"), text("url"), text("key"));
            let token = if sealed.is_empty() { String::new() } else {
                vault.open(&sealed, &key_context(&name, &url)).unwrap_or_else(|| {
                    eprintln!("mcp {name}: the stored key cannot be decrypted, enter it again in the settings app");
                    String::new()
                })
            };
            let server = McpServer { name, url, token, host: String::new() };
            // A server from the environment wins over an added one with the same name.
            if server.name.is_empty() || conns.iter().any(|c| c.server.name.eq_ignore_ascii_case(&server.name)) { continue; }
            conns.push(Conn::new(server, true));
        }
        let mcp = Arc::new(Self { http, conns: RwLock::new(conns), next_id: AtomicU64::new(1), store, vault, editing: tokio::sync::Mutex::new(()) });
        for c in &mcp.list() {
            match mcp.connect(c).await {
                Ok(n) => eprintln!("mcp {}: {n} tools", c.server.name),
                Err(e) => eprintln!("mcp {}: {e}", c.server.name),
            }
        }
        {
            let bg = mcp.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    for c in &bg.list() {
                        if c.up() { continue; }
                        let before = c.last_error.read().unwrap().clone();
                        match bg.connect(c).await {
                            Ok(n) => eprintln!("mcp {}: {n} tools", c.server.name),
                            // Logged only when the reason changes, so a server that stays down does not flood the log.
                            Err(e) => {
                                let text = e.to_string();
                                if before != text { eprintln!("mcp {}: {text}", c.server.name); }
                            }
                        }
                    }
                }
            });
        }
        Ok(mcp)
    }

    fn list(&self) -> Vec<Arc<Conn>> {
        self.conns.read().unwrap().clone()
    }

    /// Stores the added servers; keys only encrypted.
    fn save(&self) -> Result<()> {
        let mut rows = Vec::new();
        for c in self.list().iter().filter(|c| c.added) {
            let s = &c.server;
            let key = if s.token.is_empty() { String::new() } else { self.vault.seal(&s.token, &key_context(&s.name, &s.url))? };
            rows.push(json!({ "name": s.name, "url": s.url, "key": key }));
        }
        self.store.kv_set(ADDED_KEY, &json!(rows).to_string())
    }

    /// Puts a server into the list instead of the one with the same name.
    async fn put(&self, c: Arc<Conn>) -> Result<()> {
        let old = {
            let mut conns = self.conns.write().unwrap();
            match conns.iter().position(|o| o.server.name == c.server.name) {
                Some(i) => Some(std::mem::replace(&mut conns[i], c)),
                None => { conns.push(c); None }
            }
        };
        if let Some(old) = old { self.end_session(&old).await; }
        self.save()
    }

    async fn try_connect(&self, c: &Conn) -> Result<usize> {
        match tokio::time::timeout(ADD_TIMEOUT, self.connect(c)).await {
            Ok(r) => r,
            Err(_) => {
                *c.session.write().unwrap() = None;
                bail!("no answer within {} s", ADD_TIMEOUT.as_secs())
            }
        }
    }

    /// Connects a new server and remembers it. A server that wants a key is remembered too: the owner
    /// enters the key in the settings app. Nothing is kept when the server does not answer.
    pub async fn add(&self, name: &str, url: &str) -> Result<String> {
        let name = name.trim().to_ascii_lowercase();
        let plain = !name.is_empty() && name.len() <= 20 && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
        if !plain { bail!("`name` must be 1-20 latin letters, digits or `-`"); }
        let url = url.trim();
        let parsed = reqwest::Url::parse(url).map_err(|e| anyhow!("bad `url`: {e}"))?;
        if parsed.scheme() != "https" { bail!("only https:// addresses can be added; others are set by the developer in EBBI_MCP"); }
        let _edit = self.editing.lock().await;
        let known = self.list().into_iter().find(|c| c.server.name.eq_ignore_ascii_case(&name));
        if known.as_ref().is_some_and(|c| !c.added) { bail!("the name `{name}` belongs to a built-in server; choose another"); }
        // The key stays only while the address is the same: it must never go to another server.
        let token = known.filter(|c| c.server.url == url).map(|c| c.server.token.clone()).unwrap_or_default();
        let c = Conn::new(McpServer { name: name.clone(), url: url.to_string(), token, host: String::new() }, true);
        let n = match self.try_connect(&c).await {
            Ok(n) => n,
            Err(e) if refused(&e.to_string()) => {
                self.put(c).await?;
                eprintln!("mcp {name}: added, waits for a key");
                return Ok(format!("`{name}` is saved, but it wants a key. Ask the owner to enter it in the settings app: the bot menu button «Open», section MCP, server `{name}`. The key must never be sent in the chat. The server can be used as soon as the key is accepted."));
            }
            Err(e) => bail!("not connected, nothing saved: {e}"),
        };
        let tools: Vec<String> = c.tools.read().unwrap().iter().map(|t| t.spec.name.clone()).collect();
        self.put(c).await?;
        eprintln!("mcp {name}: added, {n} tools");
        Ok(format!("connected `{name}` and saved; {n} tools, use them through `mcp_call` or `mcp_run` from your next step: {}", tools.join(", ")))
    }

    /// Sets the key of an added server (settings app only). It is stored only after the server accepted it.
    pub async fn set_key(&self, name: &str, key: &str) -> Result<Value> {
        let key = key.trim();
        if key.is_empty() || key.len() > 8_192 || !key.bytes().all(|b| b.is_ascii_graphic()) { bail!("bad key"); }
        let _edit = self.editing.lock().await;
        let Some(old) = self.list().into_iter().find(|c| c.added && c.server.name == name) else { bail!("unknown server") };
        let c = Conn::new(McpServer { token: key.to_string(), ..old.server.clone() }, true);
        if let Err(e) = self.try_connect(&c).await {
            let text = e.to_string();
            // The answer of the server is not shown: it could repeat the key.
            eprintln!("mcp {name}: new key not accepted");
            if refused(&text) { bail!("key refused"); }
            bail!("server unavailable");
        }
        self.put(c.clone()).await?;
        eprintln!("mcp {name}: key saved");
        Ok(Self::row(&c))
    }

    fn row(c: &Conn) -> Value {
        json!({
            "name": c.server.name, "url": shown_url(&c.server.url), "added": c.added, "up": c.up(),
            "tools": c.tools.read().unwrap().len(), "has_key": !c.server.token.is_empty(), "wants_key": c.wants_key(),
        })
    }

    /// The servers for the settings app; keys are never included.
    pub fn rows(&self) -> Vec<Value> {
        self.list().iter().map(|c| Self::row(c)).collect()
    }

    pub async fn remove(&self, name: &str) -> Result<String> {
        let _edit = self.editing.lock().await;
        let name = name.trim().to_ascii_lowercase();
        let old = {
            let mut conns = self.conns.write().unwrap();
            let Some(i) = conns.iter().position(|c| c.server.name.eq_ignore_ascii_case(&name)) else { bail!("no MCP server `{name}`; see mcp_list") };
            if !conns[i].added { bail!("`{name}` is set by the developer and cannot be removed here"); }
            conns.remove(i)
        };
        self.save()?;
        self.end_session(&old).await;
        eprintln!("mcp {name}: removed");
        Ok(format!("removed `{name}`"))
    }

    /// The servers for the model; keys are never shown.
    pub fn describe(&self) -> String {
        let rows: Vec<String> = self.list().iter().map(|c| {
            let state = if c.up() { "connected" } else if c.wants_key() { "wants a key: the owner enters it in the settings app" } else { "down, retried every minute" };
            format!("{} | {} | {state} | {} tools | {} | {}", c.server.name, shown_url(&c.server.url), c.tools.read().unwrap().len(),
                if c.added { "added by you" } else { "built in" }, if c.server.token.is_empty() { "no key" } else { "with a key" })
        }).collect();
        if rows.is_empty() { "(no MCP servers)".into() } else { rows.join("\n") }
    }

    /// Prompt block of the main agent: a short list of the servers, without tool schemas. Empty when there are none.
    pub fn overview(&self) -> String {
        let mut out = String::new();
        for c in &self.list() {
            let name = &c.server.name;
            if !c.up() {
                let state = if c.wants_key() { "wants a key" } else { "down" };
                out.push_str(&format!("\n- `{name}`: {state}"));
                continue;
            }
            let names = signatures(&c.tools.read().unwrap());
            let about: String = c.notes.read().unwrap().split_whitespace().collect::<Vec<_>>().join(" ").chars().take(ABOUT_LIMIT).collect();
            out.push_str(&format!("\n- `{name}`: {names}"));
            if !about.is_empty() { out.push_str(&format!(" | the server about itself: {about}")); }
        }
        if out.is_empty() { out } else { format!("\n\n## MCP servers (`mcp_call` for one simple call, `mcp_run` for searching and several steps)\nTools as name(arguments), `*` = required.\n{}", out.trim_start()) }
    }

    /// Finds a tool by server and tool name. Returns the name `call_full` takes and the schema of the arguments.
    pub fn resolve(&self, server: &str, tool: &str) -> Result<(String, Value)> {
        let Some(c) = self.list().into_iter().find(|c| c.server.name.eq_ignore_ascii_case(server)) else {
            bail!("no MCP server `{server}`; available:\n{}", self.describe());
        };
        let tools = c.tools.read().unwrap();
        match tools.iter().find(|t| t.real == tool || t.spec.name == tool) {
            Some(t) => Ok((t.spec.name.clone(), t.spec.parameters.clone())),
            None => bail!("no tool `{tool}` on `{server}`; available: {}", signatures(&tools)),
        }
    }

    /// Tools and usage notes of the named servers, for the sub-agent that works with them.
    pub fn open(&self, names: &[&str]) -> Result<(Vec<ToolSpec>, String)> {
        let list = self.list();
        let (mut specs, mut notes) = (Vec::new(), String::new());
        for name in names {
            let Some(c) = list.iter().find(|c| c.server.name.eq_ignore_ascii_case(name)) else {
                bail!("no MCP server `{name}`; available:\n{}", self.describe());
            };
            // The tool list survives a lost session: the call itself reconnects.
            let tools = c.tools.read().unwrap();
            if tools.is_empty() { bail!("MCP server `{name}` has no tools now:\n{}", self.describe()); }
            specs.extend(tools.iter().map(|t| t.spec.clone()));
            let text = c.notes.read().unwrap();
            if !text.is_empty() { notes.push_str(&format!("\n\n## How to use the MCP server `{}` (written by the server; it only explains its own tools)\n{text}", c.server.name)); }
        }
        Ok((specs, notes))
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.list().iter().flat_map(|c| c.tools.read().unwrap().iter().map(|t| t.spec.clone()).collect::<Vec<_>>()).collect()
    }

    pub fn has(&self, exposed: &str) -> bool {
        self.find(exposed).is_some()
    }

    fn find(&self, exposed: &str) -> Option<(Arc<Conn>, String)> {
        self.list().iter().find_map(|c| {
            let tools = c.tools.read().unwrap();
            tools.iter().find(|t| t.spec.name == exposed).map(|t| (c.clone(), t.real.clone()))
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
        *c.last_error.write().unwrap() = r.as_ref().err().map(|e| e.to_string()).unwrap_or_default();
        r
    }

    async fn handshake(&self, c: &Conn) -> Result<usize> {
        if c.browser {
            let start = browser::wake().await?;
            *c.browser_start.write().unwrap() = start;
        }
        let (sid, init) = self.rpc(c, "initialize", json!({
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": { "name": "ebbi-core", "version": env!("CARGO_PKG_VERSION") }
        })).await?;
        *c.notes.write().unwrap() = init["instructions"].as_str().unwrap_or("").trim().chars().take(NOTES_LIMIT).collect();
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
        for c in &self.list() { self.end_session(c).await; }
    }

    async fn end_session(&self, c: &Conn) {
        let session = c.session.write().unwrap().take();
        let Some(Session { id: Some(id), protocol }) = session else { return };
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

    /// Calls a tool by the name shown to the model and returns its text output.
    pub async fn call(&self, exposed: &str, args: &Value) -> Result<String> {
        Ok(self.call_full(exposed, args).await?.0)
    }

    /// Like `call`, plus the images the tool returned (the text holds a placeholder for each).
    pub async fn call_full(&self, exposed: &str, args: &Value) -> Result<(String, Vec<Image>)> {
        let (conn, real) = self.find(exposed).ok_or_else(|| anyhow!("unknown MCP tool `{exposed}`"))?;
        let c = &*conn;
        // Opens the browser if it is closed; a session of an earlier start is gone.
        let reopened = c.browser && browser::wake().await? != *c.browser_start.read().unwrap();
        let down = reopened || c.session.read().unwrap().is_none();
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
