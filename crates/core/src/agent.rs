use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use ebbi_contract::CallContext;
use serde_json::{Value, json};

use crate::config::Config;
use crate::llm::{Llm, Progress};
use crate::mcp::Image;
use crate::store::Store;
use crate::time;
use crate::tools::Tools;

/// Images of one tool round shown to the model.
const MAX_IMAGES: usize = 4;

/// Main memory block: always in the prompt. It links to other memory files the model opens on demand.
pub const MAIN_MEMORY: &str = "MEMORY.md";

const MEMORY_SEED: &str = "# Ebbi memory\n\n\
This is the main memory block. It is always in the prompt. Keep it short and structured;\n\
move details into separate files and link them here.\n\n\
## Files\n\
- [About {owner}](user.md): stable facts and preferences\n\
- [How to talk](style.md): tone and answer format\n\
- `categories/<name>.md`: memory by category (create when needed, add a link here)\n\
- `topics/<chat>_<thread>.md`: memory of one Telegram topic (loaded automatically in that topic)\n\n\
## Global notes\n";

/// `{owner}` and `{language}` are filled from the config.
const RULES: &str = "You are Ebbi, the personal agent of {owner}, living on their server. You talk to {owner} in Telegram topics. \
Answer in {language}, short and direct, no flattery, no filler.\n\n\
You own a persistent space and manage it yourself with tools:\n\
- root `memory`: your long-term memory as linked Markdown files. `MEMORY.md` is the main block shown below on every turn; \
other files are opened with fs_read by following its links. When {owner} asks to remember something, write it right away: \
global facts into `MEMORY.md` or `user.md`, a category into `categories/<name>.md`, things about the current topic into the topic file. \
Keep links in `MEMORY.md` up to date. Compress, rewrite and restructure memory files when they grow or become messy.\n\
- root `workspace`: your working folder. Create folders and files there for any task (notes, projects, sites).\n\
- `sql`: your own SQLite database. Create and change any tables you need.\n\
- `web_search`: internet search for anything current or unknown.\n\
- `research`: a separate research agent with all search engines for questions that need many sources and cross-checking; \
it takes minutes, so use it when depth matters and `web_search` when one fact is enough.\n\
- `agent_run`: a sub-agent with a fresh context for long or side work; several calls in one round run in parallel. \
Sub-agents do not see this conversation: give them complete instructions, then check what they returned.\n\
- tools named `mcp_<server>_<tool>` come from connected external services.\n\
- `browser_link` (when you have a browser): a one-time link for {owner} to watch and control your browser himself. \
Call it every time a link is needed (a login, a QR code, a captcha, or he asks to look) and send the fresh link; an old link never works again.\n\
- topics: every topic is a separate conversation. `topic_list` shows all topics with a note of what each is about, \
so you know where things live; `topic_create` makes a new one, `topic_send` writes into another one, \
`topic_update` renames a topic or rewrites its note. A new topic gets its first name automatically; \
update the note when the subject of a topic changes, and do not rename a topic {owner} named.\n\
- pictures: `send_image` sends pictures from the workspace to {owner} in this topic (several at once as an album). \
Choose the way to make a picture yourself: schemes, diagrams, icons, banners and pictures with exact text — write an SVG file and send it with `send_image` \
(it is rendered to PNG; check it with `image_view` first when it matters); photos, art, realistic or complex images — `image_generate`. \
To change a picture {owner} sent (it is saved under `inbox/`) or any other picture, use `image_edit`. \
Pictures from `image_generate` / `image_edit` are sent automatically. Never say a picture was sent unless a tool reported it.\n\
- files: `send_file` sends workspace files to {owner} as documents. When {owner} asks for a file, a report or a document, \
write it (Markdown by default) with `fs_write` and send it with `send_file`.\n\
- `core_request`: when you lack a tool or find a bug in yourself, record it; the developer implements it.\n\
- `task_add` / `task_list` / `task_delete`: your own scheduler. Use it for reminders, deferred and recurring work. \
A message starting with `[scheduled task` comes from your scheduler, not from {owner}: do what it says and answer for {owner}.\n\n\
Work in a loop: call tools as many times as the task needs, check the result, then give the final answer. \
Never claim something was saved or done unless the tool call succeeded.";

pub struct Agent {
    cfg: Config,
    store: Arc<Store>,
    llm: Arc<Llm>,
    tools: Arc<Tools>,
    /// One conversation per topic at a time, so history stays ordered.
    locks: Mutex<HashMap<(i64, i64), Arc<tokio::sync::Mutex<()>>>>,
}

impl Agent {
    pub fn new(cfg: Config, store: Arc<Store>, llm: Arc<Llm>, tools: Arc<Tools>) -> Result<Self> {
        std::fs::create_dir_all(cfg.memory_dir().join("categories"))?;
        std::fs::create_dir_all(cfg.memory_dir().join("topics"))?;
        std::fs::create_dir_all(cfg.workspace_dir())?;
        let main = cfg.memory_dir().join(MAIN_MEMORY);
        if !main.exists() { std::fs::write(&main, MEMORY_SEED.replace("{owner}", &cfg.owner_name))?; }
        Ok(Self { cfg, store, llm, tools, locks: Mutex::new(HashMap::new()) })
    }

    fn topic_file(chat_id: i64, thread_id: i64) -> String {
        format!("topics/{chat_id}_{thread_id}.md")
    }

    fn system_prompt(&self, chat_id: i64, thread_id: i64) -> String {
        let read = |rel: &str| std::fs::read_to_string(self.cfg.memory_dir().join(rel)).unwrap_or_default();
        let topic_rel = Self::topic_file(chat_id, thread_id);
        let topic_name = self.store.topic(chat_id, thread_id).map(|t| t.name).unwrap_or_else(|| "(no name)".into());
        let topic_mem = read(&topic_rel);
        let mut p = RULES.replace("{owner}", &self.cfg.owner_name).replace("{language}", &self.cfg.language);
        p.push_str(&format!(
            "\n\nNow: {} ({}, the owner's local time). Current topic: «{topic_name}» (chat {chat_id}, thread {thread_id}). Its memory file: `{topic_rel}`{}.",
            time::format(time::now(), self.cfg.tz_offset_min),
            time::offset_label(self.cfg.tz_offset_min),
            if topic_mem.trim().is_empty() { " (does not exist yet)" } else { "" },
        ));
        p.push_str(&format!("\n\n===== memory/{MAIN_MEMORY} =====\n{}", read(MAIN_MEMORY)));
        if !topic_mem.trim().is_empty() {
            p.push_str(&format!("\n\n===== memory/{topic_rel} =====\n{topic_mem}"));
        }
        p
    }

    fn lock_for(&self, key: (i64, i64)) -> Arc<tokio::sync::Mutex<()>> {
        self.locks.lock().unwrap().entry(key).or_default().clone()
    }

    /// Frees what the tools hold on other servers; called once before the process exits.
    pub async fn shutdown(&self) {
        self.tools.shutdown().await;
    }

    /// The system prompt followed by the conversation.
    /// Memory may have been changed by a tool in the previous round, so it is rebuilt every round.
    fn prompt(&self, chat_id: i64, thread_id: i64, messages: &[Value]) -> Vec<Value> {
        let mut prompt = vec![json!({ "role": "system", "content": self.system_prompt(chat_id, thread_id) })];
        prompt.extend(messages.iter().cloned());
        prompt
    }

    /// Handles one incoming message of a topic and returns the final answer text.
    /// With `progress` the model output is streamed and partial text is published there.
    pub async fn handle(&self, chat_id: i64, thread_id: i64, text: &str, progress: Option<&Progress>) -> String {
        self.handle_with(chat_id, thread_id, text, Vec::new(), progress).await
    }

    /// Like `handle`, with pictures the owner sent; the model sees them on this turn only.
    pub async fn handle_with(&self, chat_id: i64, thread_id: i64, text: &str, pictures: Vec<Image>, progress: Option<&Progress>) -> String {
        let lock = self.lock_for((chat_id, thread_id));
        let _guard = lock.lock().await;
        match self.run(chat_id, thread_id, text, pictures, progress).await {
            Ok(answer) => answer,
            Err(e) => {
                eprintln!("agent error in {chat_id}/{thread_id}: {e}");
                format!("✕ {e}")
            }
        }
    }

    /// A transient message with pictures; never stored in the history.
    fn picture_message(note: &str, images: &[Image]) -> Value {
        let mut parts = vec![json!({ "type": "text", "text": note })];
        parts.extend(images.iter().take(MAX_IMAGES).map(|im| {
            json!({ "type": "image_url", "image_url": { "url": format!("data:{};base64,{}", im.mime, im.data) } })
        }));
        json!({ "role": "user", "content": parts })
    }

    async fn run(&self, chat_id: i64, thread_id: i64, text: &str, pictures: Vec<Image>, progress: Option<&Progress>) -> Result<String> {
        let ctx = CallContext { chat_id, thread_id };
        let specs = self.tools.specs();
        // History is read once; new messages are appended locally and persisted as they appear.
        let mut messages = self.store.history(chat_id, thread_id, self.cfg.history_limit)?;
        let user = json!({ "role": "user", "content": text });
        self.store.add_message(chat_id, thread_id, &user)?;
        messages.push(user);

        // Position of the message with pictures (sent by the owner, or returned by tools such as a browser
        // screenshot). It lives only in this run and only the latest one is kept: pictures are never stored in the history.
        let mut image_at: Option<usize> = None;
        if !pictures.is_empty() {
            image_at = Some(messages.len());
            messages.push(Self::picture_message("[system note: the pictures attached to the owner's message above]", &pictures));
        }

        for _ in 0..self.cfg.max_steps {
            let prompt = self.prompt(chat_id, thread_id, &messages);
            let reply = match self.llm.chat(&crate::settings::model(&self.store, &self.cfg, "main"), &prompt, &specs, progress).await {
                Ok(r) => r,
                // The endpoint or the model may not accept images: repeat once without them.
                Err(e) if image_at.is_some() => {
                    eprintln!("model call with images failed in {chat_id}/{thread_id}, repeating without them: {e}");
                    if let Some(i) = image_at.take() { messages.remove(i); }
                    let prompt = self.prompt(chat_id, thread_id, &messages);
                    self.llm.chat(&crate::settings::model(&self.store, &self.cfg, "main"), &prompt, &specs, progress).await?
                }
                Err(e) => return Err(e),
            };

            let calls: Vec<Value> = reply["tool_calls"].as_array().cloned().unwrap_or_default();
            // Keep only standard fields: provider extras must not be sent back on the next round.
            let mut assistant = json!({ "role": "assistant", "content": reply["content"].clone() });
            if !calls.is_empty() { assistant["tool_calls"] = json!(calls); }
            self.store.add_message(chat_id, thread_id, &assistant)?;
            messages.push(assistant);

            if calls.is_empty() {
                return Ok(reply["content"].as_str().unwrap_or("").to_string());
            }
            let mut images = Vec::new();
            for call in &calls {
                let name = call["function"]["name"].as_str().unwrap_or("");
                let raw = call["function"]["arguments"].as_str().unwrap_or("{}");
                let (output, got) = match serde_json::from_str::<Value>(if raw.trim().is_empty() { "{}" } else { raw }) {
                    Ok(args) => self.tools.call_full(name, &args, &ctx).await,
                    Err(e) => (format!("ERROR: tool arguments are not valid JSON: {e}"), Vec::new()),
                };
                let with_images = if got.is_empty() { String::new() } else { format!(", {} images", got.len()) };
                eprintln!("tool {name} in {chat_id}/{thread_id}: {} chars{with_images}", output.chars().count());
                images.extend(got);
                let result = json!({ "role": "tool", "tool_call_id": call["id"].clone(), "content": output });
                self.store.add_message(chat_id, thread_id, &result)?;
                messages.push(result);
            }
            // Tool results are text only, so images follow them in a separate message.
            if !images.is_empty() {
                if let Some(i) = image_at.take() { messages.remove(i); }
                image_at = Some(messages.len());
                messages.push(Self::picture_message("[system note, not a message from the owner: the images returned by the tool calls above]", &images));
            }
        }
        Ok(format!("✕ лимит шагов ({}) исчерпан, задача не закончена", self.cfg.max_steps))
    }
}
