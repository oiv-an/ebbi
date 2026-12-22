use std::time::Duration;

use anyhow::{Result, anyhow};
use ebbi_contract::ToolSpec;
use futures_util::StreamExt;
use serde_json::{Value, json};

/// Receives the text of the answer while the model is still writing it (always the whole text so far).
pub type Progress = tokio::sync::watch::Sender<String>;

/// Model access through any OpenAI-compatible endpoint:
/// `/chat/completions` with tools for the agent loop, `/responses` with `web_search` for searches,
/// `/audio/transcriptions` for speech recognition.
pub struct Llm {
    http: reqwest::Client,
    base: String,
    key: String,
    /// Speech recognition endpoint and key (may differ from the main ones, e.g. Groq Whisper).
    stt_base: String,
    stt_key: String,
}

/// Request id for error messages: the common `x-request-id`, or a gateway's own id header.
fn request_id(headers: &reqwest::header::HeaderMap) -> String {
    ["x-request-id", "x-ivol-request-id"]
        .iter()
        .find_map(|h| headers.get(*h).and_then(|v| v.to_str().ok()))
        .unwrap_or("")
        .to_string()
}

impl Llm {
    pub fn new(base: &str, key: &str, stt_base: &str, stt_key: &str) -> Result<Self> {
        // Reasoning models may think for minutes: keep the timeout long.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .build()?;
        Ok(Self { http, base: base.to_string(), key: key.to_string(), stt_base: stt_base.to_string(), stt_key: stt_key.to_string() })
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let mut last = anyhow!("no attempt");
        for attempt in 0..3u64 {
            if attempt > 0 { tokio::time::sleep(Duration::from_secs(2 * attempt)).await; }
            let resp = match self.http.post(format!("{}{}", self.base, path)).bearer_auth(&self.key).json(body).send().await {
                Ok(r) => r,
                Err(e) => { last = anyhow!("proxy request failed: {e}"); continue; }
            };
            let status = resp.status();
            let request_id = request_id(resp.headers());
            let text = resp.text().await.unwrap_or_default();
            if status.is_success() {
                return serde_json::from_str(&text).map_err(|e| anyhow!("proxy returned invalid JSON: {e}"));
            }
            let short: String = text.chars().take(600).collect();
            last = anyhow!("proxy HTTP {status} (request {request_id}): {short}");
            // Client errors will not fix themselves; only retry overload and upstream failures.
            if status.is_client_error() && status.as_u16() != 429 { break; }
        }
        Err(last)
    }

    /// Ids of the models the endpoint offers to this key (`GET /models`), sorted.
    pub async fn models(&self) -> Result<Vec<String>> {
        let resp = self
            .http
            .get(format!("{}/models", self.base))
            .bearer_auth(&self.key)
            .timeout(Duration::from_secs(20))
            .send()
            .await
            .map_err(|e| anyhow!("model list request failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let short: String = text.chars().take(300).collect();
            return Err(anyhow!("model list HTTP {status}: {short}"));
        }
        let v: Value = serde_json::from_str(&text).map_err(|e| anyhow!("model list is not valid JSON: {e}"))?;
        let mut ids: Vec<String> = v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str()).map(str::to_string).collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }

    /// One agent round. Returns the assistant message object (may contain `tool_calls`).
    /// With `progress` the answer is streamed and partial text is published there.
    pub async fn chat(&self, model: &str, messages: &[Value], tools: &[ToolSpec], progress: Option<&Progress>) -> Result<Value> {
        let mut body = json!({ "model": model, "messages": messages });
        if !tools.is_empty() {
            body["tools"] = tools
                .iter()
                .map(|t| json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } }))
                .collect();
        }
        if let Some(progress) = progress {
            return self.chat_stream(body, progress).await;
        }
        let resp = self.post("/chat/completions", &body).await?;
        let msg = resp["choices"][0]["message"].clone();
        if !msg.is_object() {
            let short: String = resp.to_string().chars().take(400).collect();
            return Err(anyhow!("no message in model response: {short}"));
        }
        Ok(msg)
    }

    /// Streaming variant of one agent round (`stream: true`, server-sent events).
    async fn chat_stream(&self, mut body: Value, progress: &Progress) -> Result<Value> {
        body["stream"] = json!(true);
        let mut last = anyhow!("no attempt");
        for attempt in 0..3u64 {
            if attempt > 0 { tokio::time::sleep(Duration::from_secs(2 * attempt)).await; }
            let resp = match self.http.post(format!("{}/chat/completions", self.base)).bearer_auth(&self.key).json(&body).send().await {
                Ok(r) => r,
                Err(e) => { last = anyhow!("proxy request failed: {e}"); continue; }
            };
            let status = resp.status();
            if status.is_success() {
                // No retry after this point: part of the answer may already be shown to the user.
                return Self::read_stream(resp, progress).await;
            }
            let request_id = request_id(resp.headers());
            let text = resp.text().await.unwrap_or_default();
            let short: String = text.chars().take(600).collect();
            last = anyhow!("proxy HTTP {status} (request {request_id}): {short}");
            if status.is_client_error() && status.as_u16() != 429 { break; }
        }
        Err(last)
    }

    /// Collects stream chunks into one assistant message (text and tool calls).
    async fn read_stream(resp: reqwest::Response, progress: &Progress) -> Result<Value> {
        let is_sse = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|v| v.contains("event-stream"));
        if !is_sse {
            // The endpoint ignored `stream`: this is a plain JSON answer.
            let v: Value = resp.json().await.map_err(|e| anyhow!("proxy returned invalid JSON: {e}"))?;
            let msg = v["choices"][0]["message"].clone();
            if !msg.is_object() {
                let short: String = v.to_string().chars().take(400).collect();
                return Err(anyhow!("no message in model response: {short}"));
            }
            return Ok(msg);
        }
        let mut content = String::new();
        let mut calls: Vec<Value> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk.map_err(|e| anyhow!("model stream failed: {e}"))?);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let raw: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&raw);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data.is_empty() || data == "[DONE]" { continue; }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
                if !v["error"].is_null() {
                    let short: String = v["error"].to_string().chars().take(400).collect();
                    return Err(anyhow!("model stream error: {short}"));
                }
                let delta = &v["choices"][0]["delta"];
                if let Some(t) = delta["content"].as_str().filter(|t| !t.is_empty()) {
                    content.push_str(t);
                    progress.send_replace(content.clone());
                }
                for tc in delta["tool_calls"].as_array().into_iter().flatten() {
                    let i = tc["index"].as_u64().unwrap_or(0) as usize;
                    while calls.len() <= i {
                        calls.push(json!({ "id": "", "type": "function", "function": { "name": "", "arguments": "" } }));
                    }
                    if let Some(id) = tc["id"].as_str().filter(|s| !s.is_empty()) { calls[i]["id"] = json!(id); }
                    if let Some(name) = tc["function"]["name"].as_str().filter(|s| !s.is_empty()) {
                        if calls[i]["function"]["name"] == "" { calls[i]["function"]["name"] = json!(name); }
                    }
                    if let Some(part) = tc["function"]["arguments"].as_str() {
                        let old = calls[i]["function"]["arguments"].as_str().unwrap_or("").to_string();
                        calls[i]["function"]["arguments"] = json!(old + part);
                    }
                }
            }
        }
        if content.is_empty() && calls.is_empty() { return Err(anyhow!("empty model stream")); }
        let mut msg = json!({ "role": "assistant", "content": if content.is_empty() { Value::Null } else { json!(content) } });
        if !calls.is_empty() { msg["tool_calls"] = json!(calls); }
        Ok(msg)
    }

    /// Vectors of texts (`/embeddings`) in the same order, scaled to length 1.
    pub async fn embed(&self, model: &str, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() { return Ok(Vec::new()); }
        let v = self.post("/embeddings", &json!({ "model": model, "input": texts })).await?;
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); texts.len()];
        for (n, item) in v["data"].as_array().into_iter().flatten().enumerate() {
            let at = item["index"].as_u64().map(|i| i as usize).unwrap_or(n);
            let mut vec: Vec<f32> = item["embedding"].as_array().into_iter().flatten().filter_map(Value::as_f64).map(|x| x as f32).collect();
            let length = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            if length > 0.0 { vec.iter_mut().for_each(|x| *x /= length); }
            if let Some(slot) = out.get_mut(at) { *slot = vec; }
        }
        if out.iter().any(Vec::is_empty) { return Err(anyhow!("the embedding endpoint returned fewer vectors than texts")); }
        Ok(out)
    }

    /// Picture bytes from an images API answer: `data[].b64_json`, or `data[].url` downloaded.
    async fn image_results(&self, v: &Value) -> Result<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        for item in v["data"].as_array().into_iter().flatten() {
            if let Some(b64) = item["b64_json"].as_str().filter(|s| !s.is_empty()) {
                out.push(crate::images::decode_base64(b64)?);
            } else if let Some(url) = item["url"].as_str().filter(|s| !s.is_empty()) {
                if let Some(rest) = url.strip_prefix("data:") {
                    let b64 = rest.split_once(',').map(|(_, d)| d).unwrap_or("");
                    out.push(crate::images::decode_base64(b64)?);
                    continue;
                }
                let resp = self.http.get(url).timeout(Duration::from_secs(120)).send().await
                    .map_err(|e| anyhow!("image download failed: {}", e.without_url()))?;
                if !resp.status().is_success() { return Err(anyhow!("image download: HTTP {}", resp.status())); }
                out.push(resp.bytes().await.map_err(|e| anyhow!("image download failed: {}", e.without_url()))?.to_vec());
            }
        }
        if out.is_empty() {
            let short: String = v.to_string().chars().take(400).collect();
            return Err(anyhow!("the image endpoint returned no picture: {short}"));
        }
        Ok(out)
    }

    /// Text to picture (`/images/generations`). `size` like `1024x1024`, empty = the model's default.
    pub async fn image_generate(&self, model: &str, prompt: &str, size: &str, n: u32) -> Result<Vec<Vec<u8>>> {
        let mut body = json!({ "model": model, "prompt": prompt, "n": n.clamp(1, 4) });
        if !size.is_empty() { body["size"] = json!(size); }
        let v = self.post("/images/generations", &body).await?;
        self.image_results(&v).await
    }

    /// Edits pictures by instruction (`/images/edits`, multipart). Each input is (bytes, file name, MIME type).
    pub async fn image_edit(&self, model: &str, prompt: &str, inputs: Vec<(Vec<u8>, String, String)>, size: &str) -> Result<Vec<Vec<u8>>> {
        use reqwest::multipart::{Form, Part};
        let field = if inputs.len() > 1 { "image[]" } else { "image" };
        let mut form = Form::new().text("model", model.to_string()).text("prompt", prompt.to_string());
        if !size.is_empty() { form = form.text("size", size.to_string()); }
        for (bytes, name, mime) in inputs {
            form = form.part(field, Part::bytes(bytes).file_name(name).mime_str(&mime)?);
        }
        let resp = self.http.post(format!("{}/images/edits", self.base)).bearer_auth(&self.key).multipart(form).send().await
            .map_err(|e| anyhow!("proxy request failed: {e}"))?;
        let status = resp.status();
        let request_id = request_id(resp.headers());
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let short: String = text.chars().take(600).collect();
            return Err(anyhow!("proxy HTTP {status} (request {request_id}): {short}"));
        }
        let v: Value = serde_json::from_str(&text).map_err(|e| anyhow!("image endpoint returned invalid JSON: {e}"))?;
        self.image_results(&v).await
    }

    /// Speech synthesis (`/audio/speech`); returns the audio bytes and their MIME type.
    pub async fn speech(&self, base: &str, key: &str, model: &str, voice: &str, text: &str) -> Result<(Vec<u8>, String)> {
        let resp = self
            .http
            .post(format!("{base}/audio/speech"))
            .bearer_auth(key)
            .json(&json!({ "model": model, "voice": voice, "input": text }))
            .send()
            .await
            .map_err(|e| anyhow!("speech request failed: {e}"))?;
        let status = resp.status();
        let request_id = request_id(resp.headers());
        if !status.is_success() {
            let short: String = resp.text().await.unwrap_or_default().chars().take(600).collect();
            return Err(anyhow!("speech HTTP {status} (request {request_id}): {short}"));
        }
        let mime = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("audio/mpeg").to_string();
        let audio = resp.bytes().await.map_err(|e| anyhow!("speech download failed: {e}"))?;
        if audio.is_empty() { return Err(anyhow!("speech: empty audio (request {request_id})")); }
        Ok((audio.to_vec(), mime))
    }

    /// Speech recognition (`/audio/transcriptions`, any Whisper-compatible endpoint). Returns the recognized text.
    pub async fn transcribe(&self, model: &str, audio: Vec<u8>, filename: &str) -> Result<String> {
        // The file part carries an explicit Content-Type, like a browser or curl upload:
        // some web application firewalls reject multipart forms without it.
        let mime = match filename.rsplit('.').next().unwrap_or("").to_ascii_lowercase().as_str() {
            "ogg" | "oga" | "opus" => "audio/ogg",
            "wav" => "audio/wav",
            "mp3" => "audio/mpeg",
            "m4a" | "mp4" | "aac" => "audio/mp4",
            "flac" => "audio/flac",
            "webm" => "audio/webm",
            _ => "application/octet-stream",
        };
        let part = reqwest::multipart::Part::bytes(audio).file_name(filename.to_string()).mime_str(mime)?;
        let form = reqwest::multipart::Form::new()
            .text("model", model.to_string())
            .text("response_format", "json")
            .part("file", part);
        let resp = self
            .http
            .post(format!("{}/audio/transcriptions", self.stt_base))
            .bearer_auth(&self.stt_key)
            .multipart(form)
            .send()
            .await
            .map_err(|e| anyhow!("proxy request failed: {e}"))?;
        let status = resp.status();
        let request_id = request_id(resp.headers());
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let short: String = text.chars().take(600).collect();
            return Err(anyhow!("proxy HTTP {status} (request {request_id}): {short}"));
        }
        // Some endpoints answer with plain text even when JSON is requested: show what came back.
        let v: Value = serde_json::from_str(&text).map_err(|e| {
            let short: String = text.chars().take(300).collect();
            anyhow!("speech endpoint returned invalid JSON (HTTP {status}, request {request_id}, {} bytes): {e}; body: {short}", text.len())
        })?;
        Ok(v["text"].as_str().unwrap_or("").trim().to_string())
    }

    /// Search through a model with built-in web access (`/chat/completions`, e.g. Perplexity sonar).
    /// Returns the answer followed by the list of sources the endpoint reported.
    pub async fn answer_search(&self, model: &str, query: &str) -> Result<String> {
        let body = json!({
            "model": model,
            "messages": [
                { "role": "system", "content": "You are a web search tool called by another AI agent. Answer in the language of the question with facts, numbers and dates. No greetings, no follow-up questions." },
                { "role": "user", "content": query }
            ],
        });
        let resp = self.post("/chat/completions", &body).await?;
        let mut out = resp["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().to_string();
        if out.is_empty() {
            let short: String = resp.to_string().chars().take(400).collect();
            return Err(anyhow!("no text in search response: {short}"));
        }
        // Source lists come in different shapes: plain URLs or objects with `url` and `title`.
        let mut sources: Vec<String> = Vec::new();
        for key in ["citations", "search_results"] {
            for item in resp[key].as_array().into_iter().flatten() {
                let url = item.as_str().or_else(|| item["url"].as_str()).unwrap_or("");
                if url.is_empty() || sources.iter().any(|s| s.contains(url)) { continue; }
                match item["title"].as_str() {
                    Some(title) => sources.push(format!("{title} — {url}")),
                    None => sources.push(url.to_string()),
                }
            }
        }
        if !sources.is_empty() {
            out.push_str("\n\nSources:\n");
            for (i, s) in sources.iter().take(20).enumerate() { out.push_str(&format!("[{}] {s}\n", i + 1)); }
        }
        Ok(out)
    }

    /// Web search through the Responses API. `size` (`short` | `medium` | `long`) sets how detailed
    /// the answer must be. Returns the final text of the answer.
    pub async fn search(&self, model: &str, query: &str, size: &str) -> Result<String> {
        let detail = match size {
            "short" => "Answer in 1-3 sentences: only the fact that was asked, plus one source link.",
            "long" => "Give a detailed, structured answer: all relevant facts, numbers, dates, alternatives and caveats, with source links.",
            _ => "Answer in one or two short paragraphs or a compact list: the key facts with source links.",
        };
        let body = json!({
            "model": model,
            "instructions": format!("You are a web search tool called by another AI agent. Search the web and answer in the language of the question. No greetings, no follow-up questions. {detail}"),
            "input": query,
            "tools": [{ "type": "web_search" }],
        });
        let resp = self.post("/responses", &body).await?;
        if let Some(t) = resp["output_text"].as_str().filter(|t| !t.is_empty()) {
            return Ok(t.to_string());
        }
        let mut out = String::new();
        for item in resp["output"].as_array().into_iter().flatten() {
            if item["type"] != "message" { continue; }
            for part in item["content"].as_array().into_iter().flatten() {
                if let Some(t) = part["text"].as_str() {
                    if !out.is_empty() { out.push('\n'); }
                    out.push_str(t);
                }
            }
        }
        if out.is_empty() {
            let short: String = resp.to_string().chars().take(400).collect();
            return Err(anyhow!("no text in search response: {short}"));
        }
        Ok(out)
    }
}
