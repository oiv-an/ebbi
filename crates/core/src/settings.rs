//! Settings changed at run time from the Telegram Mini App (`GET /app`).
//!
//! The endpoint and its key stay in the environment; which model does which job is stored in the
//! system database and read on every call, so a change applies to the next message without a restart.
//! The Mini App API accepts only requests signed by Telegram for the owner (`initData`).

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use hmac::{Hmac, KeyInit, Mac};
use serde_json::{Value, json};
use sha2::Sha256;

use crate::config::Config;
use crate::store::Store;
use crate::{App, VERSION, time};

/// Jobs a model can be chosen for.
pub const ROLES: &[&str] = &["main", "research", "search", "answer_search", "documents", "stt", "image"];
/// `initData` older than this many seconds is refused: the app has to be opened again.
const MAX_AGE: i64 = 86_400;
const PAGE: &str = include_str!("../static/settings.html");

fn default_model(cfg: &Config, role: &str) -> String {
    match role {
        "main" => cfg.model.clone(),
        "research" => cfg.research_model.clone(),
        "search" => cfg.search_model.clone(),
        "answer_search" => cfg.answer_search_model.clone(),
        "documents" => cfg.documents_model.clone(),
        "stt" => cfg.stt_model.clone(),
        _ => String::new(),
    }
}

fn chosen(store: &Store, role: &str) -> String {
    store.kv_get(&format!("model_{role}")).unwrap_or_default()
}

/// The model for a job: the choice made in the app, or the one from the environment.
pub fn model(store: &Store, cfg: &Config, role: &str) -> String {
    let picked = chosen(store, role);
    if picked.is_empty() { default_model(cfg, role) } else { picked }
}

fn hmac(key: &[u8], msg: &[u8]) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("HMAC accepts a key of any length");
    mac.update(msg);
    mac.finalize().into_bytes().to_vec()
}

/// Constant-time comparison.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Decodes one component of a URL query string.
fn decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| bytes.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// True when the request carries Telegram `initData` (header `x-init-data`) that Telegram signed
/// with this bot's token, is fresh, and belongs to the owner.
fn owner(app: &App, headers: &HeaderMap) -> bool {
    let Some(init) = headers.get("x-init-data").and_then(|v| v.to_str().ok()) else { return false };
    let mut hash = String::new();
    let mut pairs: Vec<(String, String)> = Vec::new();
    for part in init.split('&') {
        let Some((k, v)) = part.split_once('=') else { continue };
        let (k, v) = (decode(k), decode(v));
        if k == "hash" { hash = v.to_ascii_lowercase(); } else { pairs.push((k, v)); }
    }
    pairs.sort();
    let check = pairs.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("\n");
    let secret = hmac(b"WebAppData", app.cfg.bot_token.as_bytes());
    let want: String = hmac(&secret, check.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    if !same(&want, &hash) { return false; }
    let field = |name: &str| pairs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
    let fresh = field("auth_date").and_then(|v| v.parse::<i64>().ok()).is_some_and(|t| time::now() - t < MAX_AGE);
    let user = field("user").and_then(|u| serde_json::from_str::<Value>(u).ok()).and_then(|u| u["id"].as_i64());
    fresh && user == Some(app.cfg.owner_id)
}

fn refuse() -> Response {
    (StatusCode::UNAUTHORIZED, Json(json!({ "ok": false, "error": "unauthorized" }))).into_response()
}

fn fail(status: StatusCode, text: &str) -> Response {
    (status, Json(json!({ "ok": false, "error": text }))).into_response()
}

/// `GET /app`: the page itself. It holds no data; everything comes from the signed API below.
pub async fn page() -> Response {
    ([(header::CACHE_CONTROL, "no-store")], Html(PAGE)).into_response()
}

/// `GET /app/api/state`: chosen models, the models the endpoint offers, and the topics.
pub async fn state(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    let available = match app.llm.models().await {
        Ok(list) => list,
        Err(e) => {
            eprintln!("settings: model list: {e}");
            Vec::new()
        }
    };
    let models: Vec<Value> = ROLES
        .iter()
        .map(|role| json!({ "role": role, "value": chosen(&app.store, role), "default": default_model(&app.cfg, role) }))
        .collect();
    let topics: Vec<Value> = app
        .store
        .topics()
        .unwrap_or_default()
        .iter()
        .map(|t| json!({
            "chat_id": t.chat_id.to_string(), "thread_id": t.thread_id, "name": t.name, "about": t.about,
            "messages": app.store.message_count(t.chat_id, t.thread_id),
        }))
        .collect();
    Json(json!({
        "ok": true,
        "version": VERSION,
        "models": models,
        "available": available,
        "mcp": app.agent.mcp().rows(),
        "mail": app.agent.mail().state(),
        "topics": topics,
    })).into_response()
}

/// `POST /app/api/model` with `{"role": "...", "model": "..."}`; an empty model returns to the default.
pub async fn set_model(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    let role = body["role"].as_str().unwrap_or("");
    let model = body["model"].as_str().unwrap_or("").trim();
    if !ROLES.contains(&role) { return fail(StatusCode::BAD_REQUEST, "unknown role"); }
    let plain = model.len() <= 120 && model.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '/' | '@'));
    if !plain { return fail(StatusCode::BAD_REQUEST, "bad model id"); }
    if let Err(e) = app.store.kv_set(&format!("model_{role}"), model) {
        return fail(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
    }
    eprintln!("settings: model {role} = {}", if model.is_empty() { "(default)" } else { model });
    Json(json!({ "ok": true })).into_response()
}

/// `POST /app/api/mcp/key` with `{"name": "...", "key": "..."}`: the key is checked against the server and stored encrypted.
pub async fn set_mcp_key(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    match app.agent.mcp().set_key(body["name"].as_str().unwrap_or(""), body["key"].as_str().unwrap_or("")).await {
        Ok(row) => Json(json!({ "ok": true, "server": row })).into_response(),
        Err(e) => fail(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

/// `POST /app/api/mcp/delete` with `{"name": "..."}`: forgets an added server and its key.
pub async fn delete_mcp(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    match app.agent.mcp().remove(body["name"].as_str().unwrap_or("")).await {
        Ok(_) => Json(json!({ "ok": true })).into_response(),
        Err(e) => fail(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

/// `POST /app/api/mail`: verifies IMAP + SMTP login and saves the mailbox with an AES-256-GCM encrypted password.
pub async fn set_mail(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    match app.agent.mail().configure(&body).await {
        Ok(mail) => Json(json!({ "ok": true, "mail": mail })).into_response(),
        Err(e) => fail(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

/// `POST /app/api/mail/delete`: removes the mailbox stored by the app.
pub async fn delete_mail(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    match app.agent.mail().disconnect().await {
        Ok(mail) => Json(json!({ "ok": true, "mail": mail })).into_response(),
        Err(e) => fail(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

/// `POST /app/api/topic/delete` with `{"chat_id": "...", "thread_id": 1}`: removes the topic in Telegram
/// together with its history, scheduled tasks and memory file. The main chat (thread 0) is not a topic.
pub async fn delete_topic(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !owner(&app, &headers) { return refuse(); }
    // Chat ids travel as strings: they do not fit into a JavaScript number safely.
    let chat = body["chat_id"].as_str().and_then(|v| v.parse::<i64>().ok()).or_else(|| body["chat_id"].as_i64());
    let (Some(chat), Some(thread)) = (chat, body["thread_id"].as_i64()) else { return fail(StatusCode::BAD_REQUEST, "bad ids") };
    if thread == 0 { return fail(StatusCode::BAD_REQUEST, "the main chat cannot be deleted"); }
    if app.store.topic(chat, thread).is_none() { return fail(StatusCode::NOT_FOUND, "unknown topic"); }
    if let Err(e) = app.tg.delete_topic(chat, thread).await {
        // A topic already removed in Telegram is only cleaned up here; any other failure keeps the data.
        let text = e.to_string();
        let gone = ["not found", "TOPIC_ID_INVALID", "TOPIC_DELETED"].iter().any(|m| text.contains(m));
        if !gone { return fail(StatusCode::BAD_GATEWAY, &text); }
    }
    if let Err(e) = app.store.delete_topic(chat, thread) { return fail(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()); }
    let _ = std::fs::remove_file(app.cfg.memory_dir().join(format!("topics/{chat}_{thread}.md")));
    eprintln!("settings: topic {chat}/{thread} deleted");
    Json(json!({ "ok": true })).into_response()
}
