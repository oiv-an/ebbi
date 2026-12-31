mod agent;
mod archive;
mod assistant;
mod browser;
mod config;
mod documents;
mod images;
mod llm;
mod mail;
mod mcp;
mod scratch;
mod secret;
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
use archive::Archive;
use config::Config;
use documents::{Docs, Incoming, Kind};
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
    docs: Arc<Docs>,
    /// Messages of albums being collected, by `<chat>:<media_group_id>`.
    albums: Mutex<HashMap<String, Vec<Value>>>,
}

/// The messages of one album arrive one by one; wait this long for the rest before answering.
const ALBUM_WAIT: Duration = Duration::from_millis(1500);
/// Characters of attached text files put into one message; the rest is read with `fs_read`.
const DOCUMENT_INLINE: usize = 30_000;
/// Turns interrupted longer ago than this (seconds) are not resumed after a restart.
const RESUME_AGE: i64 = 3600;

/// Marks dictated input for the model: recognition may distort names, numbers and terms.
/// Pictures of one answer returned to a voice device.
const DEVICE_IMAGES: usize = 4;
const VOICE_PREFIX: &str = "[voice message, transcribed by speech recognition; it may contain recognition errors]";
/// Added to phrases of voice devices (`x-thread-id: auto`), whose screens are tiny.
const DEVICE_PREFIX: &str = "[spoken through a voice device with a small screen: answer in 1-5 short lines of plain text without Markdown; \
send anything longer as a file or picture, it appears in the Telegram topic]";

#[tokio::main]
async fn main() -> Result<()> {
    let cfg = Config::from_env()?;
    let store = Arc::new(Store::open(&cfg.data_dir)?);
    let llm = Arc::new(Llm::new(&cfg.proxy_base, &cfg.proxy_key, &cfg.stt_base, &cfg.stt_key)?);
    let tg = Arc::new(Telegram::new(&cfg.bot_token)?);
    let docs = Arc::new(Docs::new(cfg.clone(), store.clone(), llm.clone(), tg.clone()));
    let archive = Arc::new(Archive::new(cfg.clone(), store.clone(), llm.clone()));
    let tools = Arc::new(Tools::new(cfg.clone(), store.clone(), llm.clone(), tg.clone(), docs.clone(), archive.clone()).await?);
    let agent = Agent::new(cfg.clone(), store.clone(), llm.clone(), tools.clone())?;

    // `ebbi-core ask "<text>"`: one agent turn without Telegram (chat 0, thread 0), for checks from the shell.
    // `ebbi-core stt <file>`: speech recognition of a local audio file.
    // `ebbi-core file <file> "<text>"`: one turn with a document attached, as if it came from Telegram.
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("ask") => {
            // Streamed like a real Telegram turn, so this check covers the same model path.
            let (progress, _shown) = tokio::sync::watch::channel(String::new());
            println!("{}", agent.handle(0, 0, &args[2..].join(" "), Some(&progress)).await);
            agent.shutdown().await;
            return Ok(());
        }
        // `ebbi-core index`: archive everything now. `ebbi-core recall "<question>"`: the archivist alone.
        // Run `index` only with another `EBBI_DATA_DIR`: the running core indexes its own data.
        Some("index") => {
            archive.maintain(true).await;
            return Ok(());
        }
        Some("recall") => {
            let ctx = ebbi_contract::CallContext { chat_id: 0, thread_id: 0 };
            println!("{}", tools.call("recall", &json!({ "question": args[2..].join(" ") }), &ctx).await);
            agent.shutdown().await;
            return Ok(());
        }
        Some("stt") => {
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: ebbi-core stt <file>"))?;
            let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or("audio.ogg").to_string();
            println!("{}", llm.transcribe(&settings::model(&store, &cfg, "stt"), std::fs::read(path)?, &name).await?);
            return Ok(());
        }
        Some("file") => {
            let path = args.get(2).ok_or_else(|| anyhow::anyhow!("usage: ebbi-core file <file> \"<text>\""))?;
            let name = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or("file").to_string();
            let mut left = DOCUMENT_INLINE;
            let bytes = std::fs::read(path)?;
            let note = if matches!(documents::kind_of(&bytes, &name), Kind::Text | Kind::Other) {
                save_document(&cfg.workspace_dir().join("inbox"), 1, &name, bytes, &mut left).await
            } else {
                let (ids, problems) = docs.take(0, 0, vec![Incoming { name, bytes, file: None }]).await?;
                docs.note(&ids, &problems)
            };
            println!("{note}\n-----");
            println!("{}", agent.handle(0, 0, &format!("{}\n\n{note}", args[3..].join(" ")), None).await);
            agent.shutdown().await;
            return Ok(());
        }
        _ => {}
    }

    let app = Arc::new(App { cfg: cfg.clone(), store, tg, llm, agent, docs, albums: Mutex::new(HashMap::new()) });

    eprintln!(
        "ebbi-core {VERSION}: model {}, search {}, stt {}, data {}",
        cfg.model,
        cfg.search_model,
        cfg.stt_model,
        cfg.data_dir.display()
    );

    assistant::close_interrupted(&app);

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
        .route("/v1/speech", axum::routing::post(api_speech))
        .route("/v1/apps/{name}", axum::routing::get(api_app_file))
        .route("/v1/assistant", axum::routing::post(assistant::ask).get(assistant::list))
        // Settings Mini App opened from the bot's menu button; its API accepts only Telegram-signed
        // requests of the owner, see `settings.rs`.
        .route("/app", axum::routing::get(settings::page))
        .route("/app/api/state", axum::routing::get(settings::state))
        .route("/app/api/model", axum::routing::post(settings::set_model))
        .route("/app/api/mcp/key", axum::routing::post(settings::set_mcp_key))
        .route("/app/api/mcp/delete", axum::routing::post(settings::delete_mcp))
        .route("/app/api/mail", axum::routing::post(settings::set_mail))
        .route("/app/api/mail/delete", axum::routing::post(settings::delete_mail))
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

    // Turns cut off by the last restart are finished first; the owner does not have to write again.
    for (chat_id, thread_id) in app.store.take_interrupted(RESUME_AGE)? {
        eprintln!("resuming the interrupted turn in {chat_id}/{thread_id}");
        let app = app.clone();
        tokio::spawn(async move {
            app.tg.typing(chat_id, thread_id).await;
            let answer = app.agent.resume(chat_id, thread_id).await;
            if answer.is_empty() { return; }
            match app.tg.send(chat_id, thread_id, &answer).await {
                Ok(_) => eprintln!("resumed turn answered in {chat_id}/{thread_id}"),
                Err(e) => eprintln!("{e}"),
            }
        });
    }

    // Messages whose files were still being downloaded or read are taken from the start.
    for (chat_id, thread_id, body) in app.store.take_jobs(RESUME_AGE)? {
        eprintln!("repeating the interrupted message in {chat_id}/{thread_id}");
        handle_message(&app, chat_id, thread_id, body.as_array().cloned().unwrap_or_default(), true);
    }

    tokio::spawn(async move {
        loop {
            archive.maintain(false).await;
            tokio::time::sleep(Duration::from_secs(60)).await;
        }
    });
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

/// One phrase of a voice device without topics, with an optional picture: the agent chooses the topic,
/// the phrase and the answer are also posted there in Telegram.
/// `screen` = the device shows pictures up to this width and height in pixels: those sent in this turn come back in `images`.
async fn device_turn(app: Arc<App>, spoken: String, picture: Option<Vec<u8>>, screen: Option<(u32, u32)>) -> ApiReply {
    use axum::http::StatusCode;
    // A separate task: when the device drops the connection, the work still finishes and lands in Telegram.
    let work = tokio::spawn(async move {
        let words = if spoken.is_empty() { "(no words, only the picture: say briefly what is on it)" } else { &spoken };
        let display = screen.map(|(w, h)| format!("[the device also shows pictures: what you send with `draw` or another picture tool in this turn appears on its screen, {w}x{h} px, \
possibly in one colour. Draw for it: viewBox 0 0 {w} {h}, fill this shape and lay the scheme out along its longer side, few elements, thick lines, text of at least 1/18 of the width, no meaning carried by colour alone]\n")).unwrap_or_default();
        let mut text = format!("{VOICE_PREFIX}\n{DEVICE_PREFIX}\n{display}{words}");
        let mut shown = Vec::new();
        let mut post = None;
        if let Some(bytes) = picture {
            let (mime, ext) = images::sniff(&bytes).unwrap_or(("image/jpeg", "jpg"));
            let name = format!("{}-device.{ext}", time::now());
            let dir = app.cfg.workspace_dir().join("inbox");
            let _ = tokio::fs::create_dir_all(&dir).await;
            match tokio::fs::write(dir.join(&name), &bytes).await {
                Ok(()) => text.push_str(&format!("\n\n[the owner attached a picture taken with the camera of the device, saved in the workspace: inbox/{name}]")),
                Err(e) => {
                    eprintln!("device picture not saved: {e}");
                    text.push_str("\n\n[the owner attached a picture taken with the camera of the device; it could not be saved in the workspace]");
                }
            }
            match images::for_model(&bytes, mime) {
                Some(im) => shown.push(im),
                None => text.push_str("\n[the picture is too large to be shown to you]"),
            }
            post = Some((bytes, name, mime.to_string()));
        }
        let drawn = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ((chat, thread), answer) = tools::FOR_DEVICE.scope(drawn.clone(), app.agent.handle_routed(&text, shown)).await;
        let topic = app.store.topic(chat, thread).map(|t| t.name).unwrap_or_default();
        // Silent: a phone notification could pop up on the device over the answer.
        let mut posts = Vec::new();
        if !spoken.is_empty() { posts.push(format!("🎤 {spoken}")); }
        posts.push(answer.clone());
        if let Some(item) = post {
            if let Err(e) = app.tg.send_images_silent(chat, thread, vec![item]).await { eprintln!("device picture post to {chat}/{thread}: {e}"); }
        }
        for text in posts {
            if let Err(e) = app.tg.send_silent(chat, thread, &text).await { eprintln!("voice post to {chat}/{thread}: {e}"); }
        }
        let mut reply = json!({ "ok": true, "text": spoken, "answer": answer, "topic": topic, "thread_id": thread });
        if let Some(px) = screen {
            let sent = std::mem::take(&mut *drawn.lock().unwrap());
            let mut out = Vec::new();
            for bytes in sent.into_iter().take(DEVICE_IMAGES) {
                match images::for_screen(bytes, px).await {
                    Ok(png) => out.push(images::encode_base64(&png)),
                    Err(e) => eprintln!("picture for the device: {e}"),
                }
            }
            reply["images"] = json!(out);
        }
        reply
    });
    match work.await {
        Ok(v) => (StatusCode::OK, axum::Json(v)),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("agent task failed: {e}")),
    }
}

/// Header `x-image-size`: the device shows pictures; `WIDTHxHEIGHT` in pixels, or one number for a square.
fn screen_of(headers: &axum::http::HeaderMap) -> Option<(u32, u32)> {
    let value = headers.get("x-image-size")?.to_str().ok()?.trim().to_ascii_lowercase();
    let (w, h) = value.split_once('x').unwrap_or((value.as_str(), value.as_str()));
    let side = |t: &str| t.trim().parse::<u32>().ok().map(|px| px.clamp(64, 2048));
    Some((side(w)?, side(h)?))
}

/// `POST /v1/ask` with JSON `{"text": "...", "thread_id": 0}` → `{"ok": true, "answer": "..."}`.
/// With `"thread_id": "auto"` it works like `/v1/voice` with `x-thread-id: auto` for text recognized on the device;
/// `image` (base64) adds a picture, and then `text` may be empty.
async fn api_ask(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    headers: axum::http::HeaderMap,
    axum::Json(body): axum::Json<Value>,
) -> ApiReply {
    if let Err(e) = api_auth(&app, &headers) { return e; }
    let text = body["text"].as_str().unwrap_or("").trim();
    if body["thread_id"] == "auto" {
        let picture = match body["image"].as_str().filter(|v| !v.is_empty()).map(images::decode_base64).transpose() {
            Ok(p) => p,
            Err(e) => return api_error(axum::http::StatusCode::BAD_REQUEST, &e.to_string()),
        };
        if text.is_empty() && picture.is_none() { return api_error(axum::http::StatusCode::BAD_REQUEST, "`text` and `image` are empty"); }
        return device_turn(app, text.to_string(), picture, screen_of(&headers)).await;
    }
    if text.is_empty() { return api_error(axum::http::StatusCode::BAD_REQUEST, "`text` is empty"); }
    let answer = api_run(&app, body["thread_id"].as_i64().unwrap_or(0), text).await;
    (axum::http::StatusCode::OK, axum::Json(json!({ "ok": true, "answer": answer })))
}

/// `POST /v1/voice` with the raw audio file as the body (optional headers `x-thread-id`, `x-file-name`)
/// → `{"ok": true, "text": "<recognized>", "answer": "..."}`.
/// With `x-thread-id: auto` the agent chooses the topic herself, the phrase and the answer are also posted
/// there in Telegram, and the reply has `topic` (name) and `thread_id`.
async fn api_voice(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> ApiReply {
    use axum::http::StatusCode;
    if let Err(e) = api_auth(&app, &headers) { return e; }
    if body.is_empty() { return api_error(StatusCode::BAD_REQUEST, "empty body"); }
    let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
    let auto = header("x-thread-id").is_some_and(|v| v.trim() == "auto");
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
    if auto { return device_turn(app, spoken, None, screen_of(&headers)).await; }
    let answer = api_run(&app, thread_id, &format!("{VOICE_PREFIX}\n{spoken}")).await;
    (StatusCode::OK, axum::Json(json!({ "ok": true, "text": spoken, "answer": answer })))
}

/// Longest text of one synthesis request (providers limit a clip to about 4096 characters).
const SPEECH_LIMIT: usize = 4000;

/// Leaves only what makes sense aloud: no links, no Markdown marks.
fn speakable(text: &str) -> String {
    let lines = text.lines().map(|line| {
        line.split_whitespace()
            .filter(|w| !w.contains("://"))
            .map(|w| w.replace(|c| "*`#_|".contains(c), ""))
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    });
    lines.filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n").chars().take(SPEECH_LIMIT).collect()
}

/// `GET /v1/apps/<file>`: a file from `<data>/apps`, so that a device app can update itself. Needs the key like the rest of `/v1`.
async fn api_app_file(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    headers: axum::http::HeaderMap,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> axum::response::Response {
    use axum::{http::{StatusCode, header}, response::IntoResponse};
    if let Err(e) = api_auth(&app, &headers) { return e.into_response(); }
    // A plain file name only: no folders, no hidden files.
    let plain = !name.starts_with('.') && name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    if !plain { return api_error(StatusCode::NOT_FOUND, "not found").into_response(); }
    match tokio::fs::read(app.cfg.data_dir.join("apps").join(&name)).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, "application/octet-stream"), (header::CACHE_CONTROL, "no-store")], bytes).into_response(),
        Err(_) => api_error(StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

/// `POST /v1/speech` with JSON `{"text": "..."}` → audio bytes. 204 when nothing is left to say.
async fn api_speech(
    axum::extract::State(app): axum::extract::State<Arc<App>>,
    headers: axum::http::HeaderMap,
    axum::Json(body): axum::Json<Value>,
) -> axum::response::Response {
    use axum::{http::StatusCode, response::IntoResponse};
    if let Err(e) = api_auth(&app, &headers) { return e.into_response(); }
    let cfg = &app.cfg;
    if cfg.tts_model.is_empty() { return api_error(StatusCode::NOT_FOUND, "speech synthesis is not configured (EBBI_TTS_MODEL)").into_response(); }
    let text = speakable(body["text"].as_str().unwrap_or(""));
    if text.is_empty() { return StatusCode::NO_CONTENT.into_response(); }
    match app.llm.speech(&cfg.tts_base, &cfg.tts_key, &cfg.tts_model, &cfg.tts_voice, &text).await {
        Ok((audio, mime)) => {
            eprintln!("speech: {} chars -> {} bytes", text.chars().count(), audio.len());
            ([(axum::http::header::CONTENT_TYPE, mime)], audio).into_response()
        }
        Err(e) => {
            eprintln!("{e}");
            api_error(StatusCode::BAD_GATEWAY, &e.to_string()).into_response()
        }
    }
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
/// a description of what it is about. The owner can rename the topic later; that name is kept.
async fn name_topic(app: Arc<App>, chat_id: i64, thread_id: i64, text: String) {
    let sample: String = text.trim_start_matches(VOICE_PREFIX).trim().chars().take(1500).collect();
    let messages = [
        json!({ "role": "system", "content": format!(
            "You name a chat topic by its first message. Reply with exactly two lines in {}: \
             line 1 is the topic title, 2-4 words, no quotes, no period at the end; \
             line 2 describes in 1-3 sentences what the topic is about, with the projects, names and terms mentioned. Nothing else.",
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
    let about: String = lines.next().unwrap_or("").chars().take(700).collect();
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
                handle_message(&app, chat_id, thread_id, parts, false);
            });
        }
        return;
    }
    handle_message(app, chat_id, thread_id, vec![msg], false);
}

/// Picture formats models accept; other images sent as files (TIFF, HEIC) go to the documents.
const PICTURE_TYPES: &[&str] = &["image/png", "image/jpeg", "image/webp", "image/gif", "image/svg+xml"];

/// `file_id` and `file_unique_id` of a picture in a message: the largest size of a photo, or an image sent as a file.
fn picture_id(msg: &Value) -> Option<(String, String)> {
    if let Some(sizes) = msg["photo"].as_array() { return sizes.last().and_then(documents::file_ids); }
    let doc = &msg["document"];
    let image = doc["mime_type"].as_str().is_some_and(|m| PICTURE_TYPES.contains(&m));
    if image { documents::file_ids(doc) } else { None }
}

/// Saves the owner's pictures under `workspace/inbox/` and prepares them for the model.
/// Returns a note for the message text and the pictures the model sees.
async fn receive_pictures(app: &App, ids: &[(String, String)]) -> (String, Vec<mcp::Image>) {
    let dir = app.cfg.workspace_dir().join("inbox");
    let _ = tokio::fs::create_dir_all(&dir).await;
    let stamp = time::now();
    let (mut saved, mut shown, mut failed) = (Vec::new(), Vec::new(), Vec::new());
    for (i, (id, unique)) in ids.iter().enumerate() {
        let (bytes, name) = match app.tg.download(id).await {
            Ok(r) => r,
            Err(e) => { failed.push(e.to_string()); continue; }
        };
        let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).filter(|e| e.len() <= 5).unwrap_or_else(|| "jpg".into());
        let file = format!("{stamp}-{}.{ext}", i + 1);
        let path = dir.join(&file);
        if let Err(e) = tokio::fs::write(&path, &bytes).await { failed.push(e.to_string()); continue; }
        saved.push(format!("inbox/{file}"));
        // `document_add` puts the picture into the documents without sending it to Telegram again.
        let _ = app.store.kv_set(&format!("file:inbox/{file}"), &format!("{id} {unique}"));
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

/// File ids and name of a document that is not a picture. A GIF also carries a `document` field: it is skipped.
fn document_of(msg: &Value) -> Option<((String, String), String)> {
    if msg["animation"].is_object() || picture_id(msg).is_some() { return None; }
    let doc = &msg["document"];
    Some((documents::file_ids(doc)?, doc["file_name"].as_str().unwrap_or("file").to_string()))
}

/// Text of a file, or `None` for a binary one. Old Windows-1251 files are recognized by a text extension.
fn text_of(bytes: &[u8], name: &str) -> Option<String> {
    if let Some((enc, _)) = encoding_rs::Encoding::for_bom(bytes) { return Some(enc.decode(bytes).0.into_owned()); }
    if bytes.contains(&0) || bytes.starts_with(b"%PDF") { return None; }
    if let Ok(t) = std::str::from_utf8(bytes) { return Some(t.to_string()); }
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    if !["txt", "text", "md", "markdown", "csv", "log", "srt", "ini", "html", "htm"].contains(&ext.as_str()) { return None; }
    Some(encoding_rs::WINDOWS_1251.decode(bytes).0.into_owned())
}

/// Saves one document into `dir` and returns a note for the model with its text, if it is readable.
/// `left` = how many characters still fit into this message.
async fn save_document(dir: &std::path::Path, number: usize, name: &str, bytes: Vec<u8>, left: &mut usize) -> String {
    let _ = tokio::fs::create_dir_all(dir).await;
    // Keep the end of a long name: the extension is there.
    let clean: Vec<char> = name.chars().map(|c| if c.is_alphanumeric() || ".-_".contains(c) { c } else { '_' }).collect();
    let clean: String = clean[clean.len().saturating_sub(80)..].iter().collect();
    let file = format!("{}-{number}-{clean}", time::now());
    let text = text_of(&bytes, name);
    // Text is stored as UTF-8, so that `fs_read` can open it.
    let data = text.as_ref().map(|t| t.as_bytes().to_vec()).unwrap_or(bytes);
    let size = data.len();
    if let Err(e) = tokio::fs::write(dir.join(&file), data).await {
        return format!("[the file «{name}» could not be saved: {e}]");
    }
    let head = format!("the owner attached the file «{name}», saved in the workspace: inbox/{file}");
    let Some(text) = text else { return format!("[{head}; {size} bytes, not a text file]") };
    let total = text.chars().count();
    let shown: String = text.chars().take(*left).collect();
    let n = shown.chars().count();
    *left -= n;
    if n < total {
        return format!("[{head}; only the first {n} of {total} characters are below, read the rest with `fs_read` and `offset` {n}. Its text:]\n{shown}\n[«{name}» continues in the saved file]");
    }
    format!("[{head}. Its text:]\n{shown}\n[end of «{name}»]")
}

/// Downloads the owner's documents and returns a note about them. Text files and unknown formats are saved
/// under `workspace/inbox/`; PDFs, scans, office files and archives go to the documents table.
async fn receive_documents(app: &App, chat_id: i64, thread_id: i64, docs: &[((String, String), String)]) -> String {
    let dir = app.cfg.workspace_dir().join("inbox");
    let mut left = DOCUMENT_INLINE;
    let mut notes = Vec::new();
    let mut files = Vec::new();
    for (i, (ids, name)) in docs.iter().enumerate() {
        match app.tg.download(&ids.0).await {
            Ok((bytes, _)) if matches!(documents::kind_of(&bytes, name), Kind::Text | Kind::Other) => {
                notes.push(save_document(&dir, i + 1, name, bytes, &mut left).await);
            }
            Ok((bytes, _)) => files.push(Incoming { name: name.clone(), bytes, file: Some(ids.clone()) }),
            Err(e) => {
                let hint = if e.to_string().contains("too big") { "; Telegram gives bots files up to 20 MB only: a larger one has to be split" } else { "" };
                notes.push(format!("[the file «{name}» could not be received: {e}{hint}]"));
            }
        }
    }
    eprintln!("documents in: {}", docs.len());
    if !files.is_empty() {
        notes.push(match app.docs.take(chat_id, thread_id, files).await {
            Ok((ids, problems)) => app.docs.note(&ids, &problems),
            Err(e) => format!("[the documents could not be processed: {e}]"),
        });
    }
    notes.join("\n\n")
}

/// Shows "typing" while a long job runs.
async fn with_typing<T>(app: &App, chat_id: i64, thread_id: i64, work: impl Future<Output = T>) -> T {
    tokio::pin!(work);
    let mut tick = tokio::time::interval(Duration::from_secs(4));
    loop {
        tokio::select! {
            r = &mut work => return r,
            _ = tick.tick() => app.tg.typing(chat_id, thread_id).await,
        }
    }
}

/// `repeated` = the message was interrupted by a restart; it is not remembered again, so it cannot loop.
fn handle_message(app: &Arc<App>, chat_id: i64, thread_id: i64, msgs: Vec<Value>, repeated: bool) {
    let Some(msg) = msgs.first().cloned() else { return };
    let text = msgs.iter()
        .filter_map(|m| m["text"].as_str().or_else(|| m["caption"].as_str()))
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    // Voice, audio files and round video notes are recognized and handled like typed text.
    let audio = ["voice", "audio", "video_note"].iter().find_map(|k| msg[*k]["file_id"].as_str()).map(str::to_string);
    let pictures: Vec<(String, String)> = msgs.iter().filter_map(picture_id).collect();
    let documents: Vec<((String, String), String)> = msgs.iter().filter_map(document_of).collect();
    if text.is_empty() && audio.is_none() && pictures.is_empty() && documents.is_empty() { return; }
    if app.store.topic(chat_id, thread_id).is_none() {
        let name = if thread_id == 0 {
            msg["chat"]["title"].as_str().unwrap_or("main").to_string()
        } else {
            format!("topic {thread_id}")
        };
        let _ = app.store.upsert_topic(chat_id, thread_id, &name, "human");
        if thread_id != 0 { let _ = app.store.topic_auto_name(chat_id, thread_id, true); }
    }

    // Voice from a device continues where the owner talked last, Telegram included.
    let _ = app.store.set_current_topic(chat_id, thread_id);

    let has_files = audio.is_some() || !pictures.is_empty() || !documents.is_empty();
    let job = if has_files && !repeated {
        app.store.job_add(chat_id, thread_id, &Value::Array(msgs)).map_err(|e| eprintln!("job: {e}")).ok()
    } else {
        None
    };
    let app = app.clone();
    let private = msg["chat"]["type"] == "private";
    // Draft ids must be nonzero; the id of the incoming message is unique within the chat.
    let draft_id = msg["message_id"].as_i64().filter(|v| *v != 0).unwrap_or(1);
    tokio::spawn(async move {
        let mut text = text;
        let job_done = || { if let Some(id) = job { if let Err(e) = app.store.job_delete(id) { eprintln!("job: {e}"); } } };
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
                    job_done();
                    if let Err(e) = app.tg.send(chat_id, thread_id, "✕ речь не распознана").await { eprintln!("{e}"); }
                    return;
                }
                Err(e) => {
                    job_done();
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
        if !documents.is_empty() {
            let note = with_typing(&app, chat_id, thread_id, receive_documents(&app, chat_id, thread_id, &documents)).await;
            text = if text.is_empty() { note } else { format!("{text}\n\n{note}") };
        }
        job_done();
        let command = text.split_whitespace().next().unwrap_or("").split('@').next().unwrap_or("");
        let answer = match command {
            "/id" => format!("chat `{chat_id}` thread `{thread_id}`"),
            "/reset" => match { app.agent.forget(chat_id, thread_id).await; app.store.clear_history(chat_id, thread_id) } {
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
