use std::path::PathBuf;

/// Everything comes from the environment (server-side ignored env file). No secrets in code or Git.
#[derive(Debug, Clone)]
pub struct Config {
    pub data_dir: PathBuf,
    pub bot_token: String,
    /// Only this Telegram user may talk to the agent.
    pub owner_id: i64,
    /// How the agent calls its owner in prompts and memory.
    pub owner_name: String,
    /// Auto-reply to anyone else who writes to the bot in a private chat (once a day per user); empty = stay silent.
    pub stranger_reply: String,
    /// Language of the agent's answers (free text for the prompt, e.g. `Russian`).
    pub language: String,
    /// Default forum group for new topics (optional until the group exists).
    pub group_id: Option<i64>,
    pub proxy_base: String,
    pub proxy_key: String,
    /// Main model, called through /chat/completions with tools.
    pub model: String,
    /// Model for web search, called through /responses with the web_search tool.
    pub search_model: String,
    /// Model that reads documents (scans, PDF pages) and describes them; it must accept pictures.
    pub documents_model: String,
    /// Embedding model (`/embeddings`) for search by meaning in old conversations; empty = search by words only.
    pub embed_model: String,
    /// Speech recognition model, called through /audio/transcriptions.
    pub stt_model: String,
    /// Speech synthesis (`/audio/speech`) for `/v1/speech`; off while the model is empty.
    pub tts_model: String,
    pub tts_voice: String,
    pub tts_base: String,
    pub tts_key: String,
    /// Endpoint and key for speech recognition only (e.g. Groq Whisper); default = the main endpoint and key.
    pub stt_base: String,
    pub stt_key: String,
    /// Local time = UTC + this many minutes (scheduler and the clock in the prompt).
    pub tz_offset_min: i64,
    pub http_port: u16,
    /// Bearer key of the HTTP API (`/v1/*`); empty = the API is off.
    pub http_key: String,
    /// Base URLs of module services (see ebbi-contract).
    pub modules: Vec<String>,
    /// MCP servers (Streamable HTTP) whose tools are offered to the model.
    pub mcp: Vec<McpServer>,
    /// Model of sub-agents (`agent_run`) and of the research agent (`research`).
    pub research_model: String,
    /// Search model with built-in web access called through /chat/completions (e.g. Perplexity `sonar-pro`); empty = off.
    pub answer_search_model: String,
    /// Exa API key (semantic search for the research agent); empty = off.
    pub exa_key: String,
    /// Parallel API key (search with long excerpts for the research agent); empty = off.
    pub parallel_key: String,
    /// Redis (`host:port`) for the short memory of the MCP sub-agent; empty = off.
    pub redis_addr: String,
    /// Hard cap of model/tool rounds for one incoming message.
    pub max_steps: usize,
    /// How many stored messages of a topic go into the prompt.
    pub history_limit: usize,
    /// Link to the source repository shown on the landing page (`GET /`); empty = the button says "soon".
    pub repo_url: String,
    /// Public address of this HTTP server (e.g. `https://ebbi.example.com`); needed for links the agent gives out.
    pub public_url: String,
    /// Viewers (noVNC) of the browser containers inside the compose network, as (name, `http://host:port`).
    /// `EBBI_BROWSER_VIEW_URL` is one URL (named `browser`) or `name=url,...`; empty = no viewer.
    pub browser_views: Vec<(String, String)>,
    /// Optional mailbox defaults from the environment (`EBBI_MAIL_*`); the settings app can set or override them.
    pub mail: MailEnv,
}

#[derive(Debug, Clone, Default)]
pub struct MailEnv {
    pub address: String,
    pub name: String,
    pub user: String,
    pub password: String,
    pub imap_host: String,
    pub imap_port: u16,
    pub smtp_host: String,
    pub smtp_port: u16,
    /// Seconds between background INBOX checks (`EBBI_MAIL_POLL_SECONDS`, default 60, 0 = off).
    pub poll_seconds: u64,
}

/// Parses `EBBI_BROWSER_VIEW_URL`. The viewer is tunnelled as plain TCP inside the compose network,
/// so only `http://host:port` is accepted.
fn browser_views() -> Vec<(String, String)> {
    let Some(list) = var("EBBI_BROWSER_VIEW_URL") else { return Vec::new() };
    list.split(',')
        .filter_map(|entry| {
            let entry = entry.trim();
            let (name, url) = match entry.split_once('=') {
                Some((n, u)) if !n.contains("://") => (n.trim(), u.trim()),
                _ => ("browser", entry),
            };
            let plain_name = !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
            (plain_name && url.starts_with("http://")).then(|| (name.to_string(), url.trim_end_matches('/').to_string()))
        })
        .collect()
}

/// One entry of `EBBI_MCP`: `name=url`. The optional bearer token comes from `EBBI_MCP_<NAME>_KEY`.
#[derive(Debug, Clone)]
pub struct McpServer {
    pub name: String,
    pub url: String,
    pub token: String,
    /// `Host` header sent instead of the one from the URL (`EBBI_MCP_<NAME>_HOST`), for servers
    /// that accept only their own host name (e.g. `localhost:9010`) while being reached by another.
    pub host: String,
}

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Name of the browser bundled in the image, as MCP server and as viewer.
const BUNDLED: &str = "browser";

/// The image sets `EBBI_BROWSER_BUNDLED`; `EBBI_BROWSER=off` keeps the browser stopped.
fn bundled_browser() -> bool {
    var("EBBI_BROWSER_BUNDLED").is_some() && !var("EBBI_BROWSER").is_some_and(|v| v.eq_ignore_ascii_case("off"))
}

fn mcp_servers() -> Vec<McpServer> {
    let Some(list) = var("EBBI_MCP") else { return Vec::new() };
    list.split(',')
        .filter_map(|entry| {
            let (name, url) = entry.trim().split_once('=')?;
            let (name, url) = (name.trim(), url.trim());
            if name.is_empty() || url.is_empty() { return None; }
            let key: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' }).collect();
            Some(McpServer {
                name: name.to_string(),
                url: url.to_string(),
                token: var(&format!("EBBI_MCP_{key}_KEY")).unwrap_or_default(),
                host: var(&format!("EBBI_MCP_{key}_HOST")).unwrap_or_default(),
            })
        })
        .collect()
}

impl Config {
    pub fn from_env() -> anyhow::Result<Self> {
        let need = |n: &str| var(n).ok_or_else(|| anyhow::anyhow!("env {n} is not set"));
        // The bundled browser listens on loopback inside the same container: MCP on 9010, viewer on 6080.
        let mut mcp = mcp_servers();
        let mut views = browser_views();
        if bundled_browser() {
            if !mcp.iter().any(|s| s.name == BUNDLED) {
                mcp.insert(0, McpServer { name: BUNDLED.into(), url: crate::browser::MCP_URL.into(), token: String::new(), host: String::new() });
            }
            if !views.iter().any(|(n, _)| n == BUNDLED) {
                views.insert(0, (BUNDLED.into(), crate::browser::VIEW_URL.into()));
            }
        }
        // Any OpenAI-compatible endpoint.
        let proxy_base = var("EBBI_API_BASE_URL")
            .unwrap_or_else(|| "https://api.openai.com/v1".into())
            .trim_end_matches('/')
            .to_string();
        let proxy_key = need("EBBI_API_KEY")?;
        let model = need("EBBI_MODEL")?;
        Ok(Self {
            data_dir: PathBuf::from(var("EBBI_DATA_DIR").unwrap_or_else(|| "/data".into())),
            bot_token: need("EBBI_BOT_TOKEN")?,
            owner_id: need("EBBI_OWNER_ID")?.parse()?,
            owner_name: var("EBBI_OWNER_NAME").unwrap_or_else(|| "the owner".into()),
            // `off` disables the auto-reply.
            stranger_reply: var("EBBI_STRANGER_REPLY")
                .map(|v| if v.eq_ignore_ascii_case("off") { String::new() } else { v })
                .unwrap_or_else(|| "This is a private assistant. It answers only its owner.".into()),
            language: var("EBBI_LANGUAGE").unwrap_or_else(|| "the language of the owner's messages".into()),
            group_id: var("EBBI_GROUP_ID").and_then(|v| v.parse().ok()),
            tts_base: var("EBBI_TTS_BASE_URL")
                .map(|v| v.trim_end_matches('/').to_string())
                .unwrap_or_else(|| proxy_base.clone()),
            tts_key: var("EBBI_TTS_API_KEY").unwrap_or_else(|| proxy_key.clone()),
            tts_model: var("EBBI_TTS_MODEL").unwrap_or_default(),
            tts_voice: var("EBBI_TTS_VOICE").unwrap_or_default(),
            stt_base: var("EBBI_STT_BASE_URL")
                .map(|v| v.trim_end_matches('/').to_string())
                .unwrap_or_else(|| proxy_base.clone()),
            stt_key: var("EBBI_STT_API_KEY").unwrap_or_else(|| proxy_key.clone()),
            proxy_base,
            proxy_key,
            search_model: var("EBBI_SEARCH_MODEL").unwrap_or_else(|| model.clone()),
            stt_model: var("EBBI_STT_MODEL").unwrap_or_else(|| "whisper-1".into()),
            tz_offset_min: var("EBBI_TZ_OFFSET_MIN").and_then(|v| v.parse().ok()).unwrap_or(0),
            http_port: var("EBBI_HTTP_PORT").and_then(|v| v.parse().ok()).unwrap_or(8787),
            http_key: var("EBBI_HTTP_KEY").unwrap_or_default(),
            modules: var("EBBI_MODULES")
                .map(|v| v.split(',').map(|s| s.trim().trim_end_matches('/').to_string()).filter(|s| !s.is_empty()).collect())
                .unwrap_or_default(),
            mcp,
            research_model: var("EBBI_RESEARCH_MODEL").unwrap_or_else(|| model.clone()),
            documents_model: var("EBBI_DOCUMENTS_MODEL").unwrap_or_else(|| model.clone()),
            embed_model: var("EBBI_EMBED_MODEL").unwrap_or_default(),
            model,
            answer_search_model: var("EBBI_ANSWER_SEARCH_MODEL").unwrap_or_default(),
            exa_key: var("EXA_API_KEY").unwrap_or_default(),
            parallel_key: var("PARALLEL_API_KEY").unwrap_or_default(),
            redis_addr: var("EBBI_REDIS_URL")
                .map(|v| v.trim_start_matches("redis://").trim_end_matches('/').to_string())
                .unwrap_or_default(),
            max_steps: var("EBBI_MAX_STEPS").and_then(|v| v.parse().ok()).unwrap_or(40),
            history_limit: var("EBBI_HISTORY_LIMIT").and_then(|v| v.parse().ok()).unwrap_or(60),
            // Only http(s) links are accepted: the value is inserted into the page markup.
            repo_url: var("EBBI_REPO_URL")
                .filter(|v| (v.starts_with("https://") || v.starts_with("http://")) && !v.contains(['"', '<', '>', ' ']))
                .unwrap_or_default(),
            public_url: var("EBBI_PUBLIC_URL")
                .filter(|v| v.starts_with("https://") || v.starts_with("http://"))
                .map(|v| v.trim_end_matches('/').to_string())
                .unwrap_or_default(),
            browser_views: views,
            mail: {
                let address = var("EBBI_MAIL_ADDRESS").unwrap_or_default();
                let imap_host = var("EBBI_MAIL_IMAP_HOST").unwrap_or_default();
                MailEnv {
                    user: var("EBBI_MAIL_USER").unwrap_or_else(|| address.clone()),
                    name: var("EBBI_MAIL_NAME").unwrap_or_default(),
                    password: var("EBBI_MAIL_PASSWORD").unwrap_or_default(),
                    smtp_host: var("EBBI_MAIL_SMTP_HOST").unwrap_or_else(|| imap_host.clone()),
                    imap_port: var("EBBI_MAIL_IMAP_PORT").and_then(|v| v.parse().ok()).unwrap_or(993),
                    smtp_port: var("EBBI_MAIL_SMTP_PORT").and_then(|v| v.parse().ok()).unwrap_or(465),
                    poll_seconds: var("EBBI_MAIL_POLL_SECONDS").and_then(|v| v.parse().ok()).unwrap_or(60),
                    address,
                    imap_host,
                }
            },
        })
    }

    pub fn memory_dir(&self) -> PathBuf { self.data_dir.join("memory") }
    pub fn workspace_dir(&self) -> PathBuf { self.data_dir.join("workspace") }
    /// The agent writes here what must be done or fixed in the core (read from the dev workspace over SSH).
    pub fn requests_file(&self) -> PathBuf { self.data_dir.join("CORE_REQUESTS.md") }
}
