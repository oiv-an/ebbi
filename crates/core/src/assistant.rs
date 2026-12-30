//! Tasks passed on by a live voice assistant: the owner talks to it, it hands real work over to Ebbi.
//! A quick answer is returned at once. A long task goes on in the background: the result comes to Telegram and stays
//! in a short list, so a later conversation can ask about it. The list does not wait for the topic lock, unlike the agent.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::{Json, extract::State, http::{HeaderMap, StatusCode}};
use serde_json::{Value, json};

use crate::{ApiReply, App, api_auth, api_error, time};

const KEY: &str = "assistant_tasks";
/// Tasks kept in the list.
const KEEP: usize = 20;
/// Longest time (seconds) a request may wait for the answer.
const MAX_WAIT: u64 = 50;

const PREFIX: &str = "[passed on by the owner's live voice assistant: the owner is talking to the assistant right now, not to you directly, \
and the assistant retells your answer aloud. The words come from speech recognition and may contain errors. \
Do the whole task in this turn, take the time it needs, and ask back only when it is impossible to go on. \
Begin the answer with the result in 1-4 short sentences that sound natural when read aloud: no Markdown, links or tables. \
Put anything longer into a file or a separate message in the topic and say that it is there. Your answer also appears in the Telegram topic.]";

static LOCK: Mutex<()> = Mutex::new(());

fn load(app: &App) -> Vec<Value> {
    app.store.kv_get(KEY).and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default()
}

/// Changes the list (newest first) and stores it.
fn change<T>(app: &App, f: impl FnOnce(&mut Vec<Value>) -> T) -> T {
    let _guard = LOCK.lock().unwrap();
    let mut list = load(app);
    let out = f(&mut list);
    list.truncate(KEEP);
    if let Err(e) = app.store.kv_set(KEY, &json!(list).to_string()) { eprintln!("assistant tasks: {e}"); }
    out
}

/// After a restart nothing in the list is running; an interrupted turn is resumed separately and answered in Telegram.
pub fn close_interrupted(app: &App) {
    change(app, |list| for t in list.iter_mut().filter(|t| t["state"] == "running") {
        t["state"] = json!("interrupted");
        t["answer"] = json!("The server was restarted during this task. If it was resumed, the result is in the Telegram topic.");
    });
}

/// `POST /v1/assistant` with JSON `{"text": "...", "wait": 15}` → `{"ok": true, "task": {"id", "state", "answer", "topic", ...}}`.
/// `state` is `done` when the answer was ready within `wait` seconds, otherwise `running`.
pub async fn ask(State(app): State<Arc<App>>, headers: HeaderMap, Json(body): Json<Value>) -> ApiReply {
    if let Err(e) = api_auth(&app, &headers) { return e; }
    let text = body["text"].as_str().unwrap_or("").trim().to_string();
    if text.is_empty() { return api_error(StatusCode::BAD_REQUEST, "`text` is empty"); }
    let wait = body["wait"].as_u64().unwrap_or(15).min(MAX_WAIT);
    let task = change(&app, |list| {
        let id = list.iter().filter_map(|t| t["id"].as_i64()).max().unwrap_or(0) + 1;
        let task = json!({ "id": id, "text": text, "state": "running", "created": time::now() });
        list.insert(0, task.clone());
        task
    });
    let (tx, rx) = tokio::sync::oneshot::channel();
    // A separate task: the work goes on when the request ends or the connection drops.
    let (id, worker) = (task["id"].clone(), app.clone());
    tokio::spawn(async move {
        let app = worker;
        let ((chat, thread), answer) = app.agent.handle_routed(&format!("{PREFIX}\n{text}"), Vec::new()).await;
        let topic = app.store.topic(chat, thread).map(|t| t.name).unwrap_or_default();
        let done = change(&app, |list| {
            let t = list.iter_mut().find(|t| t["id"] == id)?;
            t["state"] = json!("done");
            t["answer"] = json!(answer);
            t["topic"] = json!(topic);
            t["finished"] = json!(time::now());
            Some(t.clone())
        });
        // Nobody waits any more = the owner learns about the result from a normal, audible Telegram message.
        let heard = tx.send(done).is_ok();
        if let Err(e) = app.tg.send_silent(chat, thread, &format!("🗣 {text}")).await { eprintln!("assistant post to {chat}/{thread}: {e}"); }
        let sent = if heard { app.tg.send_silent(chat, thread, &answer).await } else { app.tg.send(chat, thread, &answer).await };
        if let Err(e) = sent { eprintln!("assistant post to {chat}/{thread}: {e}"); }
    });
    let task = match tokio::time::timeout(Duration::from_secs(wait), rx).await {
        Ok(Ok(Some(done))) => done,
        _ => task,
    };
    (StatusCode::OK, Json(json!({ "ok": true, "task": task })))
}

/// `GET /v1/assistant` → `{"ok": true, "tasks": [...]}`: the latest tasks, newest first, with their results.
pub async fn list(State(app): State<Arc<App>>, headers: HeaderMap) -> ApiReply {
    if let Err(e) = api_auth(&app, &headers) { return e; }
    let now = time::now();
    let mut tasks = load(&app);
    for t in tasks.iter_mut() { t["seconds_ago"] = json!(now - t["created"].as_i64().unwrap_or(now)); }
    (StatusCode::OK, Json(json!({ "ok": true, "tasks": tasks })))
}
