use std::time::Duration;

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

/// Minimal Telegram Bot API client: long polling, rich messages (up to 32 768 chars), forum topics.
pub struct Telegram {
    http: reqwest::Client,
    api: String,
    /// Base URL for file downloads (also contains the token).
    files: String,
}

/// Rich messages hold up to 32 768 characters; plain sendMessage only 4 096.
const RICH_LIMIT: usize = 32_000;
const PLAIN_LIMIT: usize = 4_000;

fn chunks(text: &str, limit: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(limit).map(|c| c.iter().collect()).collect()
}

impl Telegram {
    pub fn new(token: &str) -> Result<Self> {
        // Long polling holds the request for 50 s, so the client timeout must be longer.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(75))
            .build()?;
        Ok(Self {
            http,
            api: format!("https://api.telegram.org/bot{token}"),
            files: format!("https://api.telegram.org/file/bot{token}"),
        })
    }

    /// Downloads a file sent to the bot (Bot API limit: 20 MB). Returns the bytes and the file name.
    pub async fn download(&self, file_id: &str) -> Result<(Vec<u8>, String)> {
        let info = self.call("getFile", &json!({ "file_id": file_id })).await?;
        let path = info["file_path"].as_str().ok_or_else(|| anyhow!("telegram getFile: no file_path"))?;
        let resp = self
            .http
            .get(format!("{}/{}", self.files, path))
            .send()
            .await
            // The URL contains the bot token: never let it reach logs or the model.
            .map_err(|e| anyhow!("telegram file download failed: {}", e.without_url()))?;
        if !resp.status().is_success() {
            return Err(anyhow!("telegram file download: HTTP {}", resp.status()));
        }
        let bytes = resp.bytes().await.map_err(|e| anyhow!("telegram file download failed: {}", e.without_url()))?;
        let name = path.rsplit('/').next().unwrap_or("audio.ogg").to_string();
        Ok((bytes.to_vec(), name))
    }

    async fn call(&self, method: &str, body: &Value) -> Result<Value> {
        let resp = self
            .http
            .post(format!("{}/{}", self.api, method))
            .json(body)
            .send()
            .await
            // The URL contains the bot token: never let it reach logs or the model.
            .map_err(|e| anyhow!("telegram {method} request failed: {}", e.without_url()))?;
        let v: Value = resp.json().await.map_err(|e| anyhow!("telegram {method}: bad JSON: {}", e.without_url()))?;
        if v["ok"] == true {
            Ok(v["result"].clone())
        } else {
            Err(anyhow!("telegram {method}: {}", v["description"].as_str().unwrap_or("unknown error")))
        }
    }

    pub async fn me(&self) -> Result<Value> {
        self.call("getMe", &json!({})).await
    }

    pub async fn updates(&self, offset: i64) -> Result<Vec<Value>> {
        let r = self
            .call("getUpdates", &json!({ "offset": offset, "timeout": 50, "allowed_updates": ["message"] }))
            .await?;
        Ok(r.as_array().cloned().unwrap_or_default())
    }

    fn target(chat_id: i64, thread_id: i64) -> Value {
        let mut b = json!({ "chat_id": chat_id });
        if thread_id != 0 { b["message_thread_id"] = json!(thread_id); }
        b
    }

    /// Sends the answer as a rich Markdown message; falls back to plain text if Telegram rejects the markup.
    pub async fn send(&self, chat_id: i64, thread_id: i64, text: &str) -> Result<()> {
        self.post(chat_id, thread_id, text, false).await
    }

    /// Like `send`, without a notification sound or popup.
    pub async fn send_silent(&self, chat_id: i64, thread_id: i64, text: &str) -> Result<()> {
        self.post(chat_id, thread_id, text, true).await
    }

    async fn post(&self, chat_id: i64, thread_id: i64, text: &str, silent: bool) -> Result<()> {
        let text = if text.trim().is_empty() { "…" } else { text };
        let mut rich_ok = true;
        for part in chunks(text, RICH_LIMIT) {
            if rich_ok {
                let mut b = Self::target(chat_id, thread_id);
                b["rich_message"] = json!({ "markdown": part });
                b["disable_notification"] = json!(silent);
                if self.call("sendRichMessage", &b).await.is_ok() { continue; }
                rich_ok = false;
            }
            for plain in chunks(&part, PLAIN_LIMIT) {
                let mut b = Self::target(chat_id, thread_id);
                b["text"] = json!(plain);
                b["disable_notification"] = json!(silent);
                self.call("sendMessage", &b).await?;
            }
        }
        Ok(())
    }

    /// Shows the answer while it is being generated (private chats only; the preview lives 30 s).
    /// The same `draft_id` animates updates of one draft. The final text is posted with `send`.
    pub async fn draft(&self, chat_id: i64, thread_id: i64, draft_id: i64, text: &str) -> Result<()> {
        let part: String = text.chars().take(RICH_LIMIT).collect();
        let mut b = Self::target(chat_id, thread_id);
        b["draft_id"] = json!(draft_id);
        b["rich_message"] = json!({ "markdown": part });
        self.call("sendRichMessageDraft", &b).await?;
        Ok(())
    }

    pub async fn typing(&self, chat_id: i64, thread_id: i64) {
        self.action(chat_id, thread_id, "typing").await;
    }

    pub async fn action(&self, chat_id: i64, thread_id: i64, action: &str) {
        let mut b = Self::target(chat_id, thread_id);
        b["action"] = json!(action);
        let _ = self.call("sendChatAction", &b).await;
    }

    async fn upload(&self, method: &str, form: reqwest::multipart::Form) -> Result<Value> {
        let resp = self
            .http
            .post(format!("{}/{}", self.api, method))
            .timeout(Duration::from_secs(180))
            .multipart(form)
            .send()
            .await
            .map_err(|e| anyhow!("telegram {method} request failed: {}", e.without_url()))?;
        let v: Value = resp.json().await.map_err(|e| anyhow!("telegram {method}: bad JSON: {}", e.without_url()))?;
        if v["ok"] == true {
            Ok(v["result"].clone())
        } else {
            Err(anyhow!("telegram {method}: {}", v["description"].as_str().unwrap_or("unknown error")))
        }
    }

    /// Sends pictures: one as a photo, 2–10 as an album; the caption goes under the first one.
    /// Each item is (bytes, file name, MIME type). `as_file` keeps the original quality (no compression).
    pub async fn send_images(&self, chat_id: i64, thread_id: i64, items: Vec<(Vec<u8>, String, String)>, caption: &str, as_file: bool, silent: bool) -> Result<()> {
        self.post_images(chat_id, thread_id, items, caption, as_file, silent).await.map(|_| ())
    }

    /// Uploads files (up to 10 as one album) without a notification and returns the sent messages in the same order:
    /// `document.file_id` of each one opens the file again later.
    pub async fn send_documents(&self, chat_id: i64, thread_id: i64, items: Vec<(Vec<u8>, String, String)>, caption: &str) -> Result<Vec<Value>> {
        self.post_images(chat_id, thread_id, items, caption, true, true).await
    }

    /// Sends a file Telegram already has, by its `file_id`. A photo id is not accepted as a document, so it goes as a photo.
    pub async fn send_known(&self, chat_id: i64, thread_id: i64, file_id: &str, caption: &str) -> Result<()> {
        let mut b = Self::target(chat_id, thread_id);
        b["caption"] = json!(caption.chars().take(1024).collect::<String>());
        b["document"] = json!(file_id);
        let Err(first) = self.call("sendDocument", &b).await else { return Ok(()) };
        if let Some(o) = b.as_object_mut() { o.remove("document"); }
        b["photo"] = json!(file_id);
        self.call("sendPhoto", &b).await.map(|_| ()).map_err(|_| first)
    }

    /// Photos without a caption, a notification sound or popup.
    pub async fn send_images_silent(&self, chat_id: i64, thread_id: i64, items: Vec<(Vec<u8>, String, String)>) -> Result<()> {
        self.post_images(chat_id, thread_id, items, "", false, true).await.map(|_| ())
    }

    async fn post_images(&self, chat_id: i64, thread_id: i64, items: Vec<(Vec<u8>, String, String)>, caption: &str, as_file: bool, silent: bool) -> Result<Vec<Value>> {
        use reqwest::multipart::{Form, Part};
        let caption: String = caption.chars().take(1024).collect();
        let kind = if as_file { "document" } else { "photo" };
        let mut form = Form::new().text("chat_id", chat_id.to_string()).text("disable_notification", silent.to_string());
        if thread_id != 0 { form = form.text("message_thread_id", thread_id.to_string()); }
        if items.len() == 1 {
            let (bytes, name, mime) = items.into_iter().next().unwrap();
            form = form.part(kind.to_string(), Part::bytes(bytes).file_name(name).mime_str(&mime)?);
            if !caption.is_empty() { form = form.text("caption", caption); }
            // Without this Telegram may turn a file into an animation or a sticker, which has no `document`.
            if as_file { form = form.text("disable_content_type_detection", "true"); }
            let method = if as_file { "sendDocument" } else { "sendPhoto" };
            return Ok(vec![self.upload(method, form).await?]);
        }
        let mut media = Vec::new();
        for (i, (bytes, name, mime)) in items.into_iter().enumerate() {
            let key = format!("file{i}");
            let mut m = json!({ "type": kind, "media": format!("attach://{key}") });
            if i == 0 && !caption.is_empty() { m["caption"] = json!(caption); }
            media.push(m);
            form = form.part(key, Part::bytes(bytes).file_name(name).mime_str(&mime)?);
        }
        form = form.text("media", Value::Array(media).to_string());
        let sent = self.upload("sendMediaGroup", form).await?;
        Ok(sent.as_array().cloned().unwrap_or_default())
    }

    /// Returns the new topic's `message_thread_id`.
    pub async fn create_topic(&self, chat_id: i64, name: &str) -> Result<i64> {
        let name: String = name.chars().take(128).collect();
        let r = self.call("createForumTopic", &json!({ "chat_id": chat_id, "name": name })).await?;
        r["message_thread_id"].as_i64().ok_or_else(|| anyhow!("createForumTopic: no message_thread_id"))
    }

    pub async fn rename_topic(&self, chat_id: i64, thread_id: i64, name: &str) -> Result<()> {
        let name: String = name.chars().take(128).collect();
        self.call("editForumTopic", &json!({ "chat_id": chat_id, "message_thread_id": thread_id, "name": name })).await?;
        Ok(())
    }

    /// Deletes a topic together with all its messages.
    pub async fn delete_topic(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        self.call("deleteForumTopic", &json!({ "chat_id": chat_id, "message_thread_id": thread_id })).await?;
        Ok(())
    }

    /// Replaces the bot's menu button in the private chat with a button that opens a Mini App.
    pub async fn set_menu_app(&self, text: &str, url: &str) -> Result<()> {
        self.call("setChatMenuButton", &json!({ "menu_button": { "type": "web_app", "text": text, "web_app": { "url": url } } })).await?;
        Ok(())
    }
}
