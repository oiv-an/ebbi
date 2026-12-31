//! Browser viewer behind one-time links.
//!
//! The browser container runs noVNC without any password and is reachable only over the compose network.
//! The core is the only way in: the agent's `browser_link` tool makes a random one-time token, the first
//! open of `/view/<token>` burns it and starts a cookie session, and `/view/app/*` proxies the viewer
//! (static files and the WebSocket) for that session only. A new link ends the previous session.
//! Token and session live in the system database, so they are shared by the server and the CLI.

use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::store::Store;
use crate::{App, browser, time};

/// A link must be opened within this many seconds.
const TOKEN_TTL: i64 = 600;
/// A viewer session ends after this many seconds.
const SESSION_TTL: i64 = 7200;
const COOKIE: &str = "ebbi_view";
const KV_TOKEN: &str = "view_token";
const KV_SESSION: &str = "view_session";

static HTTP: LazyLock<reqwest::Client> = LazyLock::new(reqwest::Client::new);
/// Serializes token redemption: one token starts exactly one session.
static GATE: Mutex<()> = Mutex::new(());

fn random_hex() -> anyhow::Result<String> {
    use std::io::Read;
    let mut bytes = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Constant-time comparison.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// The viewer name stored with the secret under `key`, when `given` equals that secret and it has
/// not expired. Stored value: `secret|expiry|viewer`.
fn live(store: &Store, key: &str, given: &str) -> Option<String> {
    let value = store.kv_get(key)?;
    let mut parts = value.splitn(3, '|');
    let (secret, until, viewer) = (parts.next()?, parts.next()?, parts.next().unwrap_or("browser"));
    (!secret.is_empty() && until.parse::<i64>().is_ok_and(|u| time::now() < u) && same(secret, given))
        .then(|| viewer.to_string())
}

/// Makes a fresh one-time link to the viewer named `viewer` and ends the previous link and session.
pub fn new_link(store: &Store, public_url: &str, viewer: &str) -> anyhow::Result<String> {
    let token = random_hex()?;
    store.kv_set(KV_TOKEN, &format!("{token}|{}|{viewer}", time::now() + TOKEN_TTL))?;
    store.kv_set(KV_SESSION, "")?;
    Ok(format!("{public_url}/view/{token}"))
}

pub const LINK_MINUTES: i64 = TOKEN_TTL / 60;
pub const SESSION_MINUTES: i64 = SESSION_TTL / 60;

fn not_found() -> Response { StatusCode::NOT_FOUND.into_response() }

/// `GET /view/<token>`: a page that posts itself. Link previewers only GET, so they cannot burn the token.
pub async fn open_page(State(app): State<Arc<App>>, Path(token): Path<String>) -> Response {
    if live(&app.store, KV_TOKEN, &token).is_none() { return not_found(); }
    let page = "<!doctype html><meta name=\"robots\" content=\"noindex\"><meta name=\"referrer\" content=\"no-referrer\">\
        <body style=\"background:#0b0b10\"><form method=\"post\"><noscript><button>→</button></noscript></form>\
        <script>document.forms[0].submit()</script>";
    ([(header::CACHE_CONTROL, "no-store")], Html(page)).into_response()
}

/// `POST /view/<token>`: burns the token, starts the session and redirects into the viewer.
pub async fn open(State(app): State<Arc<App>>, Path(token): Path<String>) -> Response {
    let sid = {
        let _gate = GATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(viewer) = live(&app.store, KV_TOKEN, &token) else { return not_found() };
        let Ok(sid) = random_hex() else { return StatusCode::INTERNAL_SERVER_ERROR.into_response() };
        let stored = app.store.kv_set(KV_TOKEN, "")
            .and_then(|_| app.store.kv_set(KV_SESSION, &format!("{sid}|{}|{viewer}", time::now() + SESSION_TTL)));
        if stored.is_err() { return StatusCode::INTERNAL_SERVER_ERROR.into_response(); }
        sid
    };
    eprintln!("viewer: session started");
    let secure = if app.cfg.public_url.starts_with("https://") { "; Secure" } else { "" };
    let cookie = format!("{COOKIE}={sid}; Path=/view; Max-Age={SESSION_TTL}; HttpOnly; SameSite=Lax{secure}");
    let target = "/view/app/vnc.html?autoconnect=1&resize=scale&path=view/app/websockify".to_string();
    (
        StatusCode::SEE_OTHER,
        [(header::SET_COOKIE, cookie), (header::LOCATION, target), (header::CACHE_CONTROL, "no-store".to_string())],
    )
        .into_response()
}

/// The session id from the cookie and the viewer it was opened for, when that session is alive.
fn session(app: &App, headers: &HeaderMap) -> Option<(String, String)> {
    let cookies = headers.get(header::COOKIE)?.to_str().ok()?;
    let prefix = format!("{COOKIE}=");
    cookies.split(';').filter_map(|c| c.trim().strip_prefix(prefix.as_str()))
        .find_map(|sid| live(&app.store, KV_SESSION, sid).map(|viewer| (sid.to_string(), viewer)))
}

/// `/view/app/*`: the viewer itself, for the live session only. Everyone else gets 404.
pub async fn app_proxy(State(app): State<Arc<App>>, Path(path): Path<String>, req: Request) -> Response {
    let Some((sid, viewer)) = session(&app, req.headers()) else { return not_found() };
    let Some(base) = app.cfg.browser_views.iter().find(|(name, _)| *name == viewer).map(|(_, url)| url.clone()) else {
        return not_found();
    };
    // The path goes into an upstream request line: plain file-name characters only.
    let plain = !path.contains("..") && path.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'));
    if !plain { return not_found(); }
    // The bundled browser may be closed: opening the viewer opens it, the page loads when it is ready.
    if browser::manages(&base) {
        if let Err(e) = browser::wake().await {
            eprintln!("viewer: {e}");
            return StatusCode::BAD_GATEWAY.into_response();
        }
    }
    let upgrade = req.headers().get(header::UPGRADE).and_then(|v| v.to_str().ok()).is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    if upgrade { return tunnel(app, sid, base, &path, req).await; }
    if req.method() != Method::GET { return StatusCode::METHOD_NOT_ALLOWED.into_response(); }

    let upstream = match HTTP.get(format!("{base}/{path}")).send().await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("viewer: {e}");
            return StatusCode::BAD_GATEWAY.into_response();
        }
    };
    let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    let body = upstream.bytes().await.unwrap_or_default();
    let mut resp = (status, body).into_response();
    if let Some(c) = content_type { resp.headers_mut().insert(header::CONTENT_TYPE, c); }
    resp
}

/// WebSocket of the viewer: the handshake is repeated to the browser container, then bytes are piped
/// both ways until either side closes or the session ends.
async fn tunnel(app: Arc<App>, sid: String, base: String, path: &str, mut req: Request) -> Response {
    // The request is not borrowed across an await (its body is not `Sync`).
    let (origin, key, protocol) = {
        let header_text = |name: &str| req.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
        (header_text("origin"), header_text("sec-websocket-key"), header_text("sec-websocket-protocol"))
    };
    // Browsers always send Origin on WebSocket handshakes: only our own pages may connect.
    if let Some(origin) = origin {
        if !app.cfg.public_url.is_empty() && origin != app.cfg.public_url { return StatusCode::FORBIDDEN.into_response(); }
    }
    let Some(key) = key else { return StatusCode::BAD_REQUEST.into_response() };
    let upgraded = hyper::upgrade::on(&mut req);
    drop(req);

    let bad_gateway = |what: &str| {
        eprintln!("viewer: {what}");
        StatusCode::BAD_GATEWAY.into_response()
    };
    let host = base.trim_start_matches("http://").to_string();
    let Ok(mut upstream) = tokio::net::TcpStream::connect(&host).await else { return bad_gateway("browser container is unreachable") };
    let mut head = format!(
        "GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n"
    );
    if let Some(p) = &protocol { head.push_str(&format!("Sec-WebSocket-Protocol: {p}\r\n")); }
    head.push_str("\r\n");
    if upstream.write_all(head.as_bytes()).await.is_err() { return bad_gateway("handshake write failed"); }

    // Read exactly the response head; everything after it already belongs to the WebSocket stream.
    let mut answer = Vec::new();
    let mut byte = [0u8; 1];
    while !answer.ends_with(b"\r\n\r\n") {
        if answer.len() > 8192 || upstream.read(&mut byte).await.unwrap_or(0) == 0 { return bad_gateway("handshake read failed"); }
        answer.push(byte[0]);
    }
    let answer = String::from_utf8_lossy(&answer).to_string();
    if !answer.starts_with("HTTP/1.1 101") { return bad_gateway("upstream refused the WebSocket"); }
    let field = |name: &str| {
        answer.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim().eq_ignore_ascii_case(name).then(|| v.trim().to_string())
        })
    };
    let Some(accept) = field("sec-websocket-accept") else { return bad_gateway("no accept key from upstream") };

    let managed = browser::manages(&base);
    tokio::spawn(async move {
        let Ok(client) = upgraded.await else { return };
        let mut client = hyper_util::rt::TokioIo::new(client);
        let copy = tokio::io::copy_bidirectional(&mut client, &mut upstream);
        tokio::pin!(copy);
        let mut check = tokio::time::interval(Duration::from_secs(5));
        loop {
            tokio::select! {
                _ = &mut copy => break,
                _ = check.tick() => {
                    if live(&app.store, KV_SESSION, &sid).is_none() { break }
                    // While someone watches, the browser is in use.
                    if managed { let _ = browser::touch(); }
                }
            }
        }
        eprintln!("viewer: connection closed");
    });

    let mut resp = Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header(header::UPGRADE, "websocket")
        .header(header::CONNECTION, "Upgrade")
        .header("sec-websocket-accept", accept);
    if let Some(p) = field("sec-websocket-protocol") { resp = resp.header("sec-websocket-protocol", p); }
    resp.body(Body::empty()).unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
