mod agent;
mod config;
mod images;
mod llm;
mod mcp;
mod settings;
mod store;
mod telegram;
mod time;
mod tools;
mod view;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use serde_json::{Value, json};

use agent::Agent;
use config::Config;
use llm::Llm;
use store::Store;
use telegram::Telegram;
use tools::Tools;

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Landing page served at `/`, embedded into the binary.
const LANDING: &str = include_str!("../static/index.html");

struct App {
    cfg: Config,
    store: Arc<Store>,
    tg: Arc<Telegram>,
    llm: Arc<Llm>,
    agent: Agent,
    /// Messages of albums being collected, by `<chat>:<media_group_id>`.
    albums: Mutex<HashMap<String, Vec<Value>>>,
}

/// The messages of one album arrive one by one; wait this long for the rest before answering.
const ALBUM_WAIT: Duration = Duration::from_millis(1500);

/// Marks dictated input for the model: recognition may distort names, numbers and terms.
const VOICE_PREFIX: &str = "[voice message, transcribed by speech recognition; it may contain recognition errors]";

#[tokio::main]
async fn main() -> Result<()> {
    let cfg = Config::from_env()?;
    let store = Arc::new(Store::open(&cfg.data_dir)?);
    let llm = Arc::new(Llm::new(&cfg.proxy_base, &cfg.proxy_key, &cfg.stt_base, &cfg.stt_key)?);
    let tg = Arc::new(Telegram::new(&cfg.bot_token)?);
    let tools = Arc::new(Tools::new(cfg.clone(), store.clone(), llm.clone(), tg.clone()).await?);
    let agent = Agent::new(cfg.clone(), store.clone(), llm.clone(), tools)?;

    // `ebbi-core ask "<text>"`: one agent turn without Telegram (chat 0, thread 0), for checks from the shell.
    // `ebbi-core stt <file>`: speech recognition of a local audio file.
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("ask") => {
            // Streamed like a real Telegram turn, so this check covers the same model path.
            let (progress, _shown) = tokio::sync::watch::channel(String::new());
            println!("{}", agent.handle(0, 0, &args[2..].join(" "), Some(&progress)).await);
            agent.shutdown().await;
            return Ok(());
        }
        Some("stt") => {
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: ebbi-core stt <file>"))?;
            let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or("audio.ogg").to_string();
            println!("{}", llm.transcribe(&settings::model(&store, &cfg, "stt"), std::fs::read(path)?, &name).await?);
            return Ok(());
        }
        _ => {}
    }

    let app = Arc::new(App { cfg: cfg.clone(), store, tg, llm, agent, albums: Mutex::new(HashMap::new()) });

    eprintln!(
        "ebbi-core {VERSION}: model {}, search {}, stt {}, data {}",
        cfg.model,
        cfg.search_model,
        cfg.stt_model,
        cfg.data_dir.display()
    );

    // `/health` is open; `/v1/*` needs `Authorization: Bearer <EBBI_HTTP_KEY>` and is off while the key is empty.
    // `/` is the public landing page: static text only, nothing about the owner or the agent's state.
    let page = LANDING.replace("{{REPO_URL}}", &cfg.repo_url).replace("{{VERSION}}", VERSION);
    let http = axum::Router::new()
        .route("/", axum::routing::get(move || {
            let page = page.clone();
            async move { axum::response::Html(page) }
        }))
        .route("/health", axum::routing::get(|| async { axum::Json(json!({ "app": "ebbi-core", "version": VERSION })) }))
        .route("/v1/ask", axum::routing::post(api_ask))
        .route("/v1/voice", axum::routing::post(api_voice))
        // Settings Mini App opened from the bot's menu button; its API accepts only Telegram-signed
        // requests of the owner, see `settings.rs`.
        .route("/app", axum::routing::get(settings::page))
        .route("/app/api/state", axum::routing::get(settings::state))
        .route("/app/api/model", axum::routing::post(settings::set_model))
        .route("/app/api/topic/delete", axum::routing::post(settings::delete_topic))
        // Browser viewer: one-time links made by the agent (`browser_link`), see `view.rs`.
        .route("/view/{token}", axum::routing::get(view::open_page).post(view::open))
        .route("/view/app/{*path}", axum::routing::any(view::app_proxy))
        .layer(axum::extract::DefaultBodyLimit::max(25 * 1024 * 1024))
        .with_state(app.clone());
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", cfg.http_port)).await?;
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, http).await { eprintln!("http server stopped: {e}"); }
    });

    // The menu button of the bot opens the settings app (Telegram requires an https address).
    if cfg.public_url.starts_with("https://") {
        match app.tg.set_menu_app("Open", &format!("{}/app", cfg.public_url)).await {
            Ok(()) => eprintln!("telegram: menu button opens the settings app"),
            Err(e) => eprintln!("{e}"),
        }
    }

    tokio::spawn(task_loop(app.clone()));
    let poll = tokio::spawn(poll_loop(app.clone()));
    // PID 1 in a container ignores SIGTERM unless it is handled: exit at once on `docker stop`.
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        _ = term.recv() => eprintln!("SIGTERM, stopping"),
        _ = tokio::signal::ctrl_c() => eprintln!("SIGINT, stopping"),
        r = poll => eprintln!("poll loop ended: {r:?}"),
    }
    // End the MCP sessions so the servers free them (each request has a short timeout).
    app.agent.shutdown().await;
    Ok(())
}

type ApiReply = (axum::http::StatusCode, axum::Json<Value>);

fn api_error(status: axum::http::StatusCode, text: &str) -> ApiReply {
    (status, axum::Json(json!({ "ok": false, "error": text })))
}

/// Checks the bearer key of an API call. With no key configured the API does not exist (404).
fn api_auth(app: &App, headers: &axum::http::HeaderMap) -> Result<(), ApiReply> {
    use axum::http::StatusCode;
    if app.cfg.http_key.is_empty() { return Err(api_error(StatusCode::NOT_FOUND, "not found")); }
    let given = headers.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")).unwrap_or("");
    let want = app.cfg.http_key.as_bytes();
    // Constant-time comparison.
    let same = given.len() == want.len() && given.bytes().zip(want).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if same { Ok(()) } else { Err(api_error(StatusCode::UNAUTHORIZED, "unauthorized")) }
}

/// API calls talk to the agent as the owner: the same conversation as the owner's private chat,
/// or one of its topics when `thread_id` is given.
async fn api_run(app: &App, thread_id: i64, text: &str) -> String {
    let chat_id = app.cfg.owner_id;
    if app.store.topic(chat_id, thread_id).is_none() {
        let name = if thread_id == 0 { "main".to_string() } else { format!("topic {thread_id}") };
        let _ = app.store.upsert_topic(chat_id, thread_id, &name, "human");
    }
    app.agent.handle(chat_id, thread_id, text, None).await
}

/// `POST /v1/ask` with JSON `{"text": "...", "thread_id": 0}` → `{"ok": true, "answer": "..."}`.
async fn api_ask(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    headers: axum::http::HeaderMap,
    axum::Json(body): axum::Json<Value>,
) -> ApiReply {
    if let Err(e) = api_auth(&app, &headers) { return e; }
    let text = body["text"].as_str().unwrap_or("").trim();
    if text.is_empty() { return api_error(axum::http::StatusCode::BAD_REQUEST, "`text` is empty"); }
    let answer = api_run(&app, body["thread_id"].as_i64().unwrap_or(0), text).await;
    (axum::http::StatusCode::OK, axum::Json(json!({ "ok": true, "answer": answer })))
}

/// `POST /v1/voice` with the raw audio file as the body (optional headers `x-thread-id`, `x-file-name`)
/// → `{"ok": true, "text": "<recognized>", "answer": "..."}`.
async fn api_voice(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> ApiReply {
    use axum::http::StatusCode;
    if let Err(e) = api_auth(&app, &headers) { return e; }
    if body.is_empty() { return api_error(StatusCode::BAD_REQUEST, "empty body"); }
    let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
    let thread_id = header("x-thread-id").and_then(|v| v.parse().ok()).unwrap_or(0);
    let name = header("x-file-name").unwrap_or_else(|| "audio.ogg".into());
    let spoken = match app.llm.transcribe(&settings::model(&app.store, &app.cfg, "stt"), body.to_vec(), &name).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("api stt failed: {e}");
            return api_error(StatusCode::BAD_GATEWAY, &format!("speech recognition failed: {e}"));
        }
    };
    if spoken.is_empty() {
        return (StatusCode::OK, axum::Json(json!({ "ok": true, "text": "", "answer": "" })));
    }
    let answer = api_run(&app, thread_id, &format!("{VOICE_PREFIX}\n{spoken}")).await;
    (StatusCode::OK, axum::Json(json!({ "ok": true, "text": spoken, "answer": answer })))
}

/// Scheduler: fires due tasks as messages to the agent in the task's topic and sends the answer there.
async fn task_loop(app: Arc<App>) {
    let mut tick = tokio::time::interval(Duration::from_secs(15));
    loop {
        tick.tick().await;
        let now = time::now();
        let due = match app.store.tasks_due(now) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("tasks: {e}");
                continue;
            }
        };
        for t in due {
            // Move or remove the task BEFORE running it, so a slow run or a restart never fires it twice.
            let moved = if t.every_sec > 0 {
                let next = t.next_ts + ((now - t.next_ts) / t.every_sec + 1) * t.every_sec;
                app.store.task_reschedule(t.id, next)
            } else {
                app.store.task_delete(t.id).map(|_| ())
            };
            if let Err(e) = moved {
                eprintln!("task {}: {e}", t.id);
                continue;
            }
            eprintln!("task {} fired in {}/{}", t.id, t.chat_id, t.thread_id);
            let app = app.clone();
            tokio::spawn(async move {
                let text = format!("[scheduled task {}, set by you earlier]\n{}", t.id, t.prompt);
                let answer = app.agent.handle(t.chat_id, t.thread_id, &text, None).await;
                if let Err(e) = app.tg.send(t.chat_id, t.thread_id, &answer).await { eprintln!("{e}"); }
            });
        }
    }
}

async fn poll_loop(app: Arc<App>) {
    match app.tg.me().await {
        Ok(me) => eprintln!("telegram: @{}", me["username"].as_str().unwrap_or("?")),
        Err(e) => eprintln!("telegram getMe failed: {e}"),
    }
    let mut offset: i64 = app.store.kv_get("tg_offset").and_then(|v| v.parse().ok()).unwrap_or(0);
    loop {
        let updates = match app.tg.updates(offset).await {
            Ok(u) => u,
            Err(e) => {
                eprintln!("{e}");
                tokio::time::sleep(Duration::from_secs(5)).await;
                continue;
            }
        };
        for u in updates {
            if let Some(id) = u["update_id"].as_i64() { offset = offset.max(id + 1); }
            let msg = u["message"].clone();
            if msg.is_object() { on_message(&app, msg); }
        }
        let _ = app.store.kv_set("tg_offset", &offset.to_string());
    }
}

/// Names a new topic by the owner's first message there: renames it in Telegram and stores
/// a one-line note of what it is about. The owner can rename the topic later; that name is kept.
async fn name_topic(app: Arc<App>, chat_id: i64, thread_id: i64, text: String) {
    let sample: String = text.trim_start_matches(VOICE_PREFIX).trim().chars().take(1500).collect();
    let messages = [
        json!({ "role": "system", "content": format!(
            "You name a chat topic by its first message. Reply with exactly two lines in {}: \
             line 1 is the topic title, 2-4 words, no quotes, no period at the end; \
             line 2 is one short sentence saying what the topic is about. Nothing else.",
            app.cfg.language) }),
        json!({ "role": "user", "content": sample }),
    ];
    let reply = match app.llm.chat(&settings::model(&app.store, &app.cfg, "main"), &messages, &[], None).await {
        Ok(m) => m["content"].as_str().unwrap_or("").to_string(),
        Err(e) => {
            eprintln!("topic naming {chat_id}/{thread_id}: {e}");
            let _ = app.store.topic_auto_name(chat_id, thread_id, true);
            return;
        }
    };
    let mut lines = reply.lines().map(str::trim).filter(|l| !l.is_empty());
    let title: String = lines.next().unwrap_or("")
        .trim_matches(|c: char| matches!(c, '"' | '«' | '»' | '#' | '*' | '`' | '.' | ' '))
        .chars().take(60).collect();
    let about: String = lines.next().unwrap_or("").chars().take(300).collect();
    if title.is_empty() {
        let _ = app.store.topic_auto_name(chat_id, thread_id, true);
        return;
    }
    match app.tg.rename_topic(chat_id, thread_id, &title).await {
        Ok(()) => {
            let _ = app.store.topic_describe(chat_id, thread_id, Some(&title), Some(&about));
            eprintln!("topic {chat_id}/{thread_id} named: {title}");
        }
        Err(e) => {
            // The note is still useful even when Telegram refused the rename.
            let _ = app.store.topic_describe(chat_id, thread_id, None, Some(&about));
            eprintln!("{e}");
        }
    }
}

fn on_message(app: &Arc<App>, msg: Value) {
    // Service messages caused by the bot's own actions (a topic it created or renamed) are not conversations.
    if msg["from"]["is_bot"] == true { return; }
    // Only the owner talks to the agent. A stranger in a private chat gets one auto-reply per day
    // (never a model call); in groups strangers are ignored silently.
    let from_id = msg["from"]["id"].as_i64().unwrap_or(0);
    if from_id != app.cfg.owner_id {
        if msg["chat"]["type"] == "private" && !app.cfg.stranger_reply.is_empty() {
            let key = format!("stranger_{from_id}");
            let now = time::now();
            let last = app.store.kv_get(&key).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
            if now - last >= 86_400 {
                let _ = app.store.kv_set(&key, &now.to_string());
                eprintln!("stranger {from_id}: auto-reply");
                let app = app.clone();
                let chat = msg["chat"]["id"].as_i64().unwrap_or(0);
                tokio::spawn(async move {
                    if let Err(e) = app.tg.send(chat, 0, &app.cfg.stranger_reply).await { eprintln!("{e}"); }
                });
            }
        }
        return;
    }
    let chat_id = msg["chat"]["id"].as_i64().unwrap_or(0);
    let in_topic = msg["is_topic_message"] == true || msg["chat"]["type"] == "private";
    let thread_id = if in_topic { msg["message_thread_id"].as_i64().unwrap_or(0) } else { 0 };

    // Topics created or renamed by a human are picked up from Telegram service messages.
    // A new topic waits for a name from the agent (Telegram names it by the first message, e.g. "Media");
    // a rename by the owner is final.
    for (key, auto_name) in [("forum_topic_created", true), ("forum_topic_edited", false)] {
        if msg[key].is_object() {
            if let Some(name) = msg[key]["name"].as_str() {
                let _ = app.store.upsert_topic(chat_id, thread_id, name, "human");
                let _ = app.store.topic_auto_name(chat_id, thread_id, auto_name);
                eprintln!("topic {chat_id}/{thread_id}: {name}");
            }
            return;
        }
    }
    // An album arrives as several messages with one `media_group_id`: collect them and answer once.
    if let Some(group) = msg["media_group_id"].as_str() {
        let key = format!("{chat_id}:{group}");
        let first = {
            let mut albums = app.albums.lock().unwrap();
            let parts = albums.entry(key.clone()).or_default();
            parts.push(msg.clone());
            parts.len() == 1
        };
        if first {
            let app = app.clone();
            tokio::spawn(async move {
                tokio::time::sleep(ALBUM_WAIT).await;
                let parts = app.albums.lock().unwrap().remove(&key).unwrap_or_default();
                handle_message(&app, chat_id, thread_id, parts);
            });
        }
        return;
    }
    handle_message(app, chat_id, thread_id, vec![msg]);
}

/// File id of a picture in a message: the largest size of a photo, or an image sent as a file.
fn picture_id(msg: &Value) -> Option<String> {
    if let Some(sizes) = msg["photo"].as_array() {
        return sizes.last().and_then(|p| p["file_id"].as_str()).map(str::to_string);
    }
    let doc = &msg["document"];
    let image = doc["mime_type"].as_str().is_some_and(|m| m.starts_with("image/"));
    if image { doc["file_id"].as_str().map(str::to_string) } else { None }
}

/// Saves the owner's pictures under `workspace/inbox/` and prepares them for the model.
/// Returns a note for the message text and the pictures the model sees.
async fn receive_pictures(app: &App, ids: &[String]) -> (String, Vec<mcp::Image>) {
    let dir = app.cfg.workspace_dir().join("inbox");
    let _ = tokio::fs::create_dir_all(&dir).await;
    let stamp = time::now();
    let (mut saved, mut shown, mut failed) = (Vec::new(), Vec::new(), Vec::new());
    for (i, id) in ids.iter().enumerate() {
        let (bytes, name) = match app.tg.download(id).await {
            Ok(r) => r,
            Err(e) => { failed.push(e.to_string()); continue; }
        };
        let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).filter(|e| e.len() <= 5).unwrap_or_else(|| "jpg".into());
        let file = format!("{stamp}-{}.{ext}", i + 1);
        let path = dir.join(&file);
        if let Err(e) = tokio::fs::write(&path, &bytes).await { failed.push(e.to_string()); continue; }
        saved.push(format!("inbox/{file}"));
        match images::load(&path) {
            Ok((b, _, mime)) => { if let Some(im) = images::for_model(&b, &mime) { shown.push(im); } }
            Err(e) => failed.push(e.to_string()),
        }
    }
    eprintln!("pictures in: {} saved, {} failed", saved.len(), failed.len());
    let mut note = format!("[the owner attached {} picture(s), saved in the workspace: {}]", saved.len(), saved.join(", "));
    if !failed.is_empty() { note.push_str(&format!("\n[{} picture(s) could not be received: {}]", failed.len(), failed.join("; "))); }
    (note, shown)
}

fn handle_message(app: &Arc<App>, chat_id: i64, thread_id: i64, msgs: Vec<Value>) {
    let Some(msg) = msgs.first().cloned() else { return };
    let text = msgs.iter()
        .filter_map(|m| m["text"].as_str().or_else(|| m["caption"].as_str()))
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    // Voice, audio files and round video notes are recognized and handled like typed text.
    let audio = ["voice", "audio", "video_note"].iter().find_map(|k| msg[*k]["file_id"].as_str()).map(str::to_string);
    let pictures: Vec<String> = msgs.iter().filter_map(picture_id).collect();
    if text.is_empty() && audio.is_none() && pictures.is_empty() { return; }
    if app.store.topic(chat_id, thread_id).is_none() {
        let name = if thread_id == 0 {
            msg["chat"]["title"].as_str().unwrap_or("main").to_string()
        } else {
            format!("topic {thread_id}")
        };
        let _ = app.store.upsert_topic(chat_id, thread_id, &name, "human");
        if thread_id != 0 { let _ = app.store.topic_auto_name(chat_id, thread_id, true); }
    }

    let app = app.clone();
    let private = msg["chat"]["type"] == "private";
    // Draft ids must be nonzero; the id of the incoming message is unique within the chat.
    let draft_id = msg["message_id"].as_i64().filter(|v| *v != 0).unwrap_or(1);
    tokio::spawn(async move {
        let mut text = text;
        if let Some(file_id) = audio {
            app.tg.typing(chat_id, thread_id).await;
            let spoken = match app.tg.download(&file_id).await {
                Ok((bytes, name)) => app.llm.transcribe(&settings::model(&app.store, &app.cfg, "stt"), bytes, &name).await,
                Err(e) => Err(e),
            };
            match spoken {
                Ok(s) if !s.is_empty() => {
                    eprintln!("stt {chat_id}/{thread_id}: {} chars", s.chars().count());
                    text = if text.is_empty() { format!("{VOICE_PREFIX}\n{s}") } else { format!("{VOICE_PREFIX}\n{s}\n\n{text}") };
                }
                Ok(_) => {
                    if let Err(e) = app.tg.send(chat_id, thread_id, "✕ речь не распознана").await { eprintln!("{e}"); }
                    return;
                }
                Err(e) => {
                    eprintln!("stt failed: {e}");
                    if let Err(e) = app.tg.send(chat_id, thread_id, &format!("✕ распознавание: {e}")).await { eprintln!("{e}"); }
                    return;
                }
            }
        }
        let mut attached = Vec::new();
        if !pictures.is_empty() {
            app.tg.typing(chat_id, thread_id).await;
            let (note, got) = receive_pictures(&app, &pictures).await;
            attached = got;
            text = if text.is_empty() { note } else { format!("{text}\n\n{note}") };
        }
        let command = text.split_whitespace().next().unwrap_or("").split('@').next().unwrap_or("");
        let answer = match command {
            "/id" => format!("chat `{chat_id}` thread `{thread_id}`"),
            "/reset" => match app.store.clear_history(chat_id, thread_id) {
                Ok(n) => format!("история топика очищена: {n}"),
                Err(e) => format!("✕ {e}"),
            },
            _ => {
                if thread_id != 0 && app.store.topic_take_auto_name(chat_id, thread_id) {
                    tokio::spawn(name_topic(app.clone(), chat_id, thread_id, text.clone()));
                }
                // In private chats the answer is streamed into a draft while the model writes;
                // elsewhere (drafts are private-only) just the "typing" status is shown.
                let (progress, shown) = tokio::sync::watch::channel(String::new());
                let work = app.agent.handle_with(chat_id, thread_id, &text, attached, private.then_some(&progress));
                tokio::pin!(work);
                let mut tick = tokio::time::interval(Duration::from_millis(1200));
                let mut ticks = 0u32;
                let mut sent = String::new();
                let mut draft_error_logged = false;
                loop {
                    tokio::select! {
                        answer = &mut work => break answer,
                        _ = tick.tick() => {
                            let now = shown.borrow().clone();
                            if !now.is_empty() && now != sent {
                                // Half-written markup may be rejected; the next update usually passes.
                                if let Err(e) = app.tg.draft(chat_id, thread_id, draft_id, &now).await {
                                    if !draft_error_logged { eprintln!("{e}"); draft_error_logged = true; }
                                }
                                sent = now;
                            } else if ticks % 3 == 0 {
                                app.tg.typing(chat_id, thread_id).await;
                            }
                            ticks += 1;
                        }
                    }
                }
            }
        };
        if let Err(e) = app.tg.send(chat_id, thread_id, &answer).await { eprintln!("{e}"); }
    });
}
