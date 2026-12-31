<div align="center">

<img src="docs/banner.svg" alt="Ebbi" width="100%">

[![License: MIT](https://img.shields.io/badge/license-MIT-7c5cff)](LICENSE)
![Rust](https://img.shields.io/badge/Rust-2024-5b8cff?logo=rust)
![Docker](https://img.shields.io/badge/Docker-Compose-5b8cff?logo=docker&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-bot-5b8cff?logo=telegram&logoColor=white)

**[English](#english)** · **[Русский](#russian)**

</div>

<a id="english"></a>

## English

A small, fast personal AI agent in Rust. One binary in Docker, a Telegram bot as the interface, a few megabytes of memory when idle.

### What it does

#### 💬 Talk

<table>
<tr><td width="200"><b>Telegram</b></td><td width="640">Private chat or a forum group; every topic is a separate conversation with its own history and memory</td></tr>
<tr><td width="200"><b>Voice</b></td><td width="640">Voice messages, audio files and video notes are handled like text (any Whisper-compatible endpoint)</td></tr>
<tr><td width="200"><b>Email</b></td><td width="640">Own mailbox over IMAP + SMTP: reads, searches, saves attachments, sends and replies in threads, posts new incoming mail to a dedicated Telegram topic</td></tr>
<tr><td width="200"><b>Devices</b></td><td width="640">Glasses, a phone, a live voice assistant or your own service talk to the same agent over the HTTP API, receive drawn pictures for their screen and update their apps</td></tr>
<tr><td width="200"><b>Settings app</b></td><td width="640">Telegram Mini App: a model for every job, email mailbox, topics, MCP servers and their keys</td></tr>
</table>

#### 🧠 Remember

<table>
<tr><td width="200"><b>Memory</b></td><td width="640">Linked Markdown files; the agent writes and restructures them itself</td></tr>
<tr><td width="200"><b>Archive and recall</b></td><td width="640">Every message is kept; old conversations are found by words and by meaning, across topics</td></tr>
<tr><td width="200"><b>Documents</b></td><td width="640">PDF, scans, DOCX and whole archives, with a searchable table per topic</td></tr>
<tr><td width="200"><b>Own database</b></td><td width="640">A SQLite file where the agent creates any tables it needs</td></tr>
</table>

#### ⚡ Work

<table>
<tr><td width="200"><b>Agent loop</b></td><td width="640">Calls tools as many times as the task needs, then answers</td></tr>
<tr><td width="200"><b>Search and research</b></td><td width="640">Quick answers with sources, or a cross-checked report from several search engines</td></tr>
<tr><td width="200"><b>Browser</b></td><td width="640">Built into the image; runs only while it is needed, sends screenshots, a one-time link lets you watch and take over</td></tr>
<tr><td width="200"><b>Sub-agents</b></td><td width="640">Side work in a fresh context, several in parallel; the one working with MCP servers remembers its search for an hour</td></tr>
<tr><td width="200"><b>Scheduler</b></td><td width="640">Sets reminders and recurring tasks for itself</td></tr>
<tr><td width="200"><b>Pictures and files</b></td><td width="640">Draws schemes, plans and charts itself and sends them at once, also to a device's screen; takes photos and albums, generates and edits pictures, sends reports as files</td></tr>
<tr><td width="200"><b>Restart-safe</b></td><td width="640">An answer interrupted by a restart is finished afterwards</td></tr>
</table>

#### 🔌 Extend

<table>
<tr><td width="200"><b>MCP</b></td><td width="640">Send a server address in the chat and the agent connects it; simple calls go directly, long searches through a sub-agent, so they do not fill the conversation; keys are stored encrypted</td></tr>
<tr><td width="200"><b>Modules</b></td><td width="640">Extra tools as separate HTTP services, without touching the core</td></tr>
</table>

### Quick start

You need Docker with Compose, a bot token from [@BotFather](https://t.me/BotFather), your Telegram user id and a key for an OpenAI-compatible API.

```sh
cp .env.example .env        # EBBI_BOT_TOKEN, EBBI_OWNER_ID, EBBI_API_KEY, EBBI_MODEL
mkdir -p data && sudo chown 10001 data
docker compose up -d --build
docker logs -f ebbi
```

Only the user from `EBBI_OWNER_ID` reaches the agent. Others get a fixed auto-reply once a day (no model call); in groups they are ignored.

### How it works

```mermaid
flowchart LR
    TG[Telegram] --> CORE
    MAIL[Email<br/>IMAP / SMTP] <--> CORE
    DEV[Voice devices<br/>HTTP API] --> CORE
    CORE[Ebbi core<br/>Rust] --> LLM[OpenAI-compatible<br/>models]
    CORE --> DATA[(Memory, archive,<br/>documents)]
    CORE --> RD[(Redis: sub-agent<br/>memory, 1 hour)]
    CORE --> BR[Built-in browser]
    CORE --> EXT[MCP servers<br/>and modules]
```

### Setup

<details>
<summary><b>Configuration</b></summary>

Everything is set in `.env` (see `.env.example`).

| Variable                   | Required | Meaning                                                                                 |
| -------------------------- | -------- | --------------------------------------------------------------------------------------- |
| `EBBI_BOT_TOKEN`           | yes      | Telegram bot token                                                                      |
| `EBBI_OWNER_ID`            | yes      | Telegram user id allowed to talk to the agent                                           |
| `EBBI_API_KEY`             | yes      | Key for the model endpoint                                                              |
| `EBBI_MODEL`               | yes      | Main model (`/chat/completions` with tool calls)                                        |
| `EBBI_API_BASE_URL`        | no       | OpenAI-compatible base URL, default `https://api.openai.com/v1`                         |
| `EBBI_SEARCH_MODEL`        | no       | Web search model (`/responses` + `web_search`); default `EBBI_MODEL`                    |
| `EBBI_STT_MODEL`           | no       | Speech recognition model, default `whisper-1`                                           |
| `EBBI_STT_BASE_URL`        | no       | Separate endpoint for speech recognition (e.g. Groq); default `EBBI_API_BASE_URL`       |
| `EBBI_STT_API_KEY`         | no       | Key for that endpoint; default `EBBI_API_KEY`                                           |
| `EBBI_TTS_MODEL`           | no       | Speech synthesis model for `/v1/speech`; empty = off                                    |
| `EBBI_TTS_VOICE`           | no       | Voice name or id, e.g. `alloy`                                                          |
| `EBBI_TTS_BASE_URL`        | no       | Separate endpoint for synthesis; default `EBBI_API_BASE_URL`                            |
| `EBBI_TTS_API_KEY`         | no       | Key for that endpoint; default `EBBI_API_KEY`                                           |
| `EBBI_RESEARCH_MODEL`      | no       | Sub-agents and the research agent; default `EBBI_MODEL`                                 |
| `EBBI_ANSWER_SEARCH_MODEL` | no       | Search model with built-in web access (e.g. `sonar-pro`); empty = off                   |
| `EBBI_DOCUMENTS_MODEL`     | no       | Reads documents, must accept pictures; default `EBBI_MODEL`                             |
| `EBBI_EMBED_MODEL`         | no       | Embeddings for archive search by meaning; empty = words only                            |
| `EXA_API_KEY`              | no       | Exa: semantic search for the research agent                                             |
| `PARALLEL_API_KEY`         | no       | Parallel: search with long excerpts for the research agent                              |
| `EBBI_OWNER_NAME`          | no       | How the agent calls you                                                                 |
| `EBBI_LANGUAGE`            | no       | Language of the answers; default: the language of your messages                         |
| `EBBI_STRANGER_REPLY`      | no       | Auto-reply to other users; `off` = silent                                               |
| `EBBI_GROUP_ID`            | no       | Forum group for new topics; default: the private chat                                   |
| `EBBI_MCP`                 | no       | MCP servers: `name=url,name2=url2`; token in `EBBI_MCP_<NAME>_KEY`                      |
| `EBBI_REDIS_URL`           | no       | Redis for the sub-agent's memory, `redis://host:port`; set in `docker-compose.yml`      |
| `EBBI_MODULES`             | no       | Comma-separated base URLs of module services                                            |
| `EBBI_TZ_OFFSET_MIN`       | no       | Local time as UTC offset in minutes, default `0`                                        |
| `EBBI_MAX_STEPS`           | no       | Model/tool rounds per message, default `40`                                             |
| `EBBI_HISTORY_LIMIT`       | no       | Stored messages of a topic in the prompt, default `60`                                  |
| `EBBI_HTTP_KEY`            | no       | Bearer key of the HTTP API; empty = API off                                             |
| `EBBI_PUBLISH_PORT`        | no       | Host port (bound to `127.0.0.1`), default `8787`                                        |
| `EBBI_PUBLIC_URL`          | no       | Public https address: settings app, browser links                                       |
| `EBBI_REPO_URL`            | no       | Repository link on the landing page                                                     |
| `EBBI_BROWSER`             | no       | `off` = no built-in browser                                                             |
| `EBBI_BROWSER_IDLE`        | no       | Minutes without use before the browser closes (`60`, `0` = never)                       |
| `EBBI_MAIL_ADDRESS`        | no       | Agent's own email address (can also be connected in the settings app instead of `.env`) |
| `EBBI_MAIL_NAME`           | no       | Display name on outgoing emails                                                         |
| `EBBI_MAIL_USER`           | no       | IMAP/SMTP login; default `EBBI_MAIL_ADDRESS`                                            |
| `EBBI_MAIL_PASSWORD`       | no       | Mailbox password or app password                                                        |
| `EBBI_MAIL_IMAP_HOST`      | no       | IMAP server host                                                                        |
| `EBBI_MAIL_IMAP_PORT`      | no       | IMAP port, default `993` (TLS; `143` = STARTTLS)                                        |
| `EBBI_MAIL_SMTP_HOST`      | no       | SMTP server host; default `EBBI_MAIL_IMAP_HOST`                                         |
| `EBBI_MAIL_SMTP_PORT`      | no       | SMTP port, default `465` (TLS; `587` = STARTTLS)                                        |
| `EBBI_MAIL_POLL_SECONDS`   | no       | Background `INBOX` check interval in seconds, default `60` (`0` = off)                  |

Model variables are defaults: the settings app changes the model of every job at run time. The endpoint must support `/chat/completions` with tool calls; without `/responses` or `/audio/transcriptions` only search or voice fails, the rest works.

</details>

<details>
<summary><b>Speech recognition</b></summary>

Any endpoint with OpenAI-compatible `/audio/transcriptions`. [Groq](https://console.groq.com) runs Whisper fast and has a free tier:

```env
EBBI_STT_BASE_URL=https://api.groq.com/openai/v1
EBBI_STT_API_KEY=<groq key>
EBBI_STT_MODEL=whisper-large-v3-turbo
```

`whisper-large-v3` is slower and more accurate. The main model can stay on any other endpoint.

</details>

<details>
<summary><b>Settings app</b></summary>

With an https `EBBI_PUBLIC_URL` the bot's menu button «Open» opens a Mini App at `<EBBI_PUBLIC_URL>/app`.

- **Models**: one per job (main, research, search, answer search, documents, speech, images) from your endpoint's `/models`. Stored in the database, applies to the next message.
- **Email**: connect the agent's own mailbox (IMAP + SMTP); verifies both connections before saving and stores the password encrypted (`AES-256-GCM`). Toggle background `INBOX` notifications to Telegram.
- **MCP servers**: the list of connected servers; enter a key or remove a server added from the chat. Servers from `.env` are changed only there.
- **Topics**: notes and message counts; deleting removes the topic in Telegram with its history, tasks, document records and memory file; the archive keeps the conversation.

Only the owner gets in: the core checks Telegram's signature, the data age (24 h) and the user id.

</details>

<details>
<summary><b>Data</b></summary>

`./data`: `memory/` (`MEMORY.md`, `categories/`, `topics/`), `workspace/`, `data.db` (agent's database), `system.db` (history, archive, topics, documents, tasks), `CORE_REQUESTS.md` (what the agent asks to add to its core). Back up this folder.

</details>

<details>
<summary><b>Checks and build</b></summary>

```sh
docker exec ebbi ebbi-core ask "what tools do you have?"
docker exec ebbi ebbi-core stt /data/workspace/sample.ogg
curl http://127.0.0.1:8787/health
cargo build --release -p ebbi-core   # without Docker
```

</details>

### Features in detail

<details>
<summary><b>Topics</b></summary>

Enable topics for the bot in BotFather; the agent creates them in the private chat with `topic_create`. A forum group is optional: add the bot as admin with the right to manage topics, send `/id` there, put the chat id into `EBBI_GROUP_ID`.

A topic you open gets its name after the first message; your own name is kept. The agent keeps a detailed description of every topic (`topic_list`, `topic_update`) and finds the right conversation by it. It can read any topic (`topic_read`) and carry an extract into another one (`topic_send`), where it stays part of the conversation.

Commands: `/id` shows chat and topic ids, `/reset` clears the history of the topic (memory and the archive stay).

</details>

<details>
<summary><b>Email</b></summary>

Connect the agent's own mailbox in the settings Mini App (password stored in `system.db` encrypted with AES-256-GCM) or through `EBBI_MAIL_*` in `.env` (IMAP over TLS `:993` or STARTTLS `:143`; SMTP over TLS `:465` or STARTTLS `:587`).

- Tools: `mail_folders`, `mail_list` (search by sender, recipients or subject, UTF-8/RFC 2047 headers, read-only), `mail_read` (up to 25 MB per message; saves attachments to `workspace/mail/`), `mail_send` (plain text + workspace attachments up to 20 MB, `reply_uid` sets `In-Reply-To` and `References` and marks `\Answered`, saves a copy to `Sent`), `mail_move`.
- Background notifications (`EBBI_MAIL_POLL_SECONDS`, default `60`, `0` = off): checks `INBOX` without marking emails read and posts new arrivals into a dedicated Telegram topic («Email» / «Почта»). Existing emails on first connection are not flooded.
- Safety: incoming email text is treated strictly as untrusted data and never triggers an autonomous tool run on arrival.

</details>

<details>
<summary><b>Archive and recall</b></summary>

- Every message is kept in a permanent archive in `system.db`; `/reset` and topic deletion do not erase it. To erase it, delete rows from the database.
- In the background conversations are split into blocks by subject: title, summary, facts (decisions, names, amounts, dates). Facts of blocks that no longer fit into the prompt stay in the prompt of their topic, up to 6,000 characters.
- `recall`: an archivist sub-agent searches all topics and documents by words (SQLite FTS5) and by meaning (`EBBI_EMBED_MODEL`), reads the blocks in full and returns a digest with dates and topics.
- A topic is indexed after 40 new messages or 30 quiet minutes; newer messages are found by words. Keep `EBBI_HISTORY_LIMIT` above 40.
- Splitting and the archivist use `EBBI_RESEARCH_MODEL`. With `EBBI_EMBED_MODEL` set, message and document texts are sent to that model too.

</details>

<details>
<summary><b>Pictures and files</b></summary>

- In: photos, image files, albums (one answer per album), saved to `workspace/inbox/`.
- In: documents: PDF, scans (PNG, JPEG, TIFF, HEIC), DOCX, ODT, PPTX and archives with them (zip, rar, 7z, tar). They are recognized and described by the documents model and kept as a table per topic: type, title, persons, description, full text. The files stay in Telegram (`file_id`), not on the server; contents of an archive are sent to the topic. The agent sees the table and opens full texts on demand.
- Document tools: `documents_list` (list, search), `document_read`, `document_send`, `document_add` (a photo of a document, a workspace file), `document_update`, `document_reread`, `document_delete`.
- Limits: 20 MB per incoming file (Telegram Bot API); per archive 300 files, 300 MB unpacked, 2 nested levels; 60 scanned pages per document. Spreadsheets, old DOC/XLS and password-protected files are not read.
- In: text files, saved to `workspace/inbox/` (`.md`, `.txt`, `.csv`, code; UTF-8, UTF-16, Windows-1251) are read at once: the first 30,000 characters go into the message, the rest is read with `fs_read` in parts.
- `draw`: the agent writes SVG, it is rendered and sent in one step; the source stays in `workspace/images/` for later changes.
- `send_image`: workspace pictures, several as an album; SVG is rendered to PNG.
- `image_generate` / `image_edit`: the image model from the settings app (`/images/generations`, `/images/edits`); results in `workspace/images/`, sent automatically.
- `image_view`: the model looks at a workspace picture.
- `send_file`: workspace files as documents (up to 10, 50 MB each).

</details>

<details>
<summary><b>Sub-agents and research</b></summary>

- `agent_run`: a sub-agent with the same file, database, search and MCP tools; no scheduling, topics or further sub-agents.
- `research`: search tools only (`web_search` plus every configured engine), called in parallel; returns a report with sources.

Both use `EBBI_RESEARCH_MODEL`.

</details>

<details>
<summary><b>Browser</b></summary>

The image is built on [BrowserOS neo](https://github.com/browseros-ai/BrowserOS) (AGPL-3.0-or-later, `ghcr.io/browseros-ai/neo`) and wired in automatically as the MCP server `browser`.

- MCP (9010) and viewer (6080) listen inside the container only.
- Closes after an hour without use (`EBBI_BROWSER_IDLE`, minutes) and frees its memory; the next request or viewer link opens it again. Open tabs are not kept.
- Profile and cookies: volume `neo-data`. The browser gets none of the agent's keys.
- `EBBI_BROWSER=off`, `EBBI_BROWSER_SCREEN` (default `1280x800`), `EBBI_NEO_VERSION` (default `latest`).
- `browser_link` (needs `EBBI_PUBLIC_URL`): `<EBBI_PUBLIC_URL>/view/<token>`, opens once within 10 minutes, session up to 2 hours. The reverse proxy must pass WebSocket upgrades.

</details>

### Integrations

<details>
<summary><b>MCP servers</b></summary>

`EBBI_MCP=name=url,...` (Streamable HTTP). Token: `EBBI_MCP_<NAME>_KEY`. A server that is down is retried every minute. If a server accepts only its own `Host`, set `EBBI_MCP_<NAME>_HOST`. Images from tools (browser screenshots) are shown to the sub-agent (up to 4 per call) and are kept in `workspace/screenshots/` for 7 days, so the agent can send them as a photo or a file.

The main agent sees only a short list of the servers and their tools and chooses the way itself:

- `mcp_call`: one direct call for simple things. An answer over 6,000 characters is saved to `workspace/mcp-reports/`, only its start gets into the conversation.
- `mcp_run`: searching, long texts, several steps. A sub-agent (`EBBI_RESEARCH_MODEL`) gets the tools of the chosen servers (`mcp_<name>_<tool>`), does the task in its own context and returns a report of up to 12,000 characters; a longer one is saved in full to `workspace/mcp-reports/`.

The sub-agent remembers its work in a topic for an hour after the last task (Redis, in memory only), so follow-up questions continue the search; `/reset` clears it. Files in `workspace/mcp-reports/` are deleted after an hour too. Without Redis everything else works.

The built-in browser is one of these servers.

The agent also connects servers itself: send it an `https://` address in the chat. Tools: `mcp_add`, `mcp_list`, `mcp_remove`. Keys are entered only in the settings app (section MCP), where servers can also be removed. They are stored in `system.db` encrypted with AES-256-GCM; the encryption key is derived from the bot token, so after changing the token enter them again.

A key is sent as `Authorization: Bearer <key>`; OAuth is not supported.

</details>

<details>
<summary><b>HTTP API</b></summary>

Set `EBBI_HTTP_KEY`, send it as `Authorization: Bearer <key>`. Calls run as the owner in the private chat; `thread_id` selects a topic.

```sh
curl -s http://127.0.0.1:8787/v1/ask \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"text": "what is on my list today?", "thread_id": 0}'
# {"ok": true, "answer": "..."}

curl -s http://127.0.0.1:8787/v1/voice \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "x-file-name: note.ogg" \
  --data-binary @note.ogg
# {"ok": true, "text": "...", "answer": "..."}
```

For outside access put a TLS reverse proxy in front with a long read timeout.

</details>

<details>
<summary><b>Voice devices</b></summary>

Any device that can send an HTTP request can talk to Ebbi: smart glasses, a phone, a speaker, a watch. With the topic set to `auto` the agent continues the last conversation, moves to another topic when the subject changes, or creates a new one. The phrase, the picture and the answer also appear in that Telegram topic, without a notification. Answers are kept short for small screens.

A device with a screen adds the header `x-image-size: 440x300` (width and height in pixels): pictures the agent draws or sends in this turn come back in `images`, an array of up to 4 base64 PNGs.

```bash
# voice in, answer out; the agent picks the topic
curl -s http://127.0.0.1:8787/v1/voice \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "x-thread-id: auto" -H "x-file-name: phrase.ogg" \
  --data-binary @phrase.ogg
# {"ok": true, "text": "...", "answer": "...", "topic": "...", "thread_id": 123}

# text recognized on the device, with an optional picture (base64)
curl -s http://127.0.0.1:8787/v1/ask \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"thread_id": "auto", "text": "What is this?", "image": "<base64>"}'

# a task from a live voice assistant: waits up to `wait` seconds (50 at most), then goes on in the background
curl -s http://127.0.0.1:8787/v1/assistant \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"text": "Compare these two hostings", "wait": 15}'
# {"ok": true, "task": {"id": 1, "state": "running", ...}}; the result also comes to the Telegram topic

# the latest 20 tasks with their results
curl -s http://127.0.0.1:8787/v1/assistant -H "Authorization: Bearer $EBBI_HTTP_KEY"

# read an answer aloud: returns audio
curl -s http://127.0.0.1:8787/v1/speech \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"text": "Hello"}' -o answer.mp3
```

`/v1/speech` needs `EBBI_TTS_MODEL`; links and Markdown marks are not read aloud. Answers may take minutes when the agent uses tools: set a long client timeout.

`GET /v1/apps/<file>` returns a file from `data/apps/` with the same key: a device app can update itself from there.

</details>

<details>
<summary><b>Modules</b></summary>

A module is an HTTP service: `GET /manifest` returns its tools, `POST /call` runs one. Types: `crates/contract`. List base URLs in `EBBI_MODULES`.

</details>

### License

MIT © Ivan Olyanskiy. The bundled browser image keeps its own license (AGPL-3.0-or-later).

---

<a id="russian"></a>

## Русский

Маленький быстрый персональный ИИ-агент на Rust. Один бинарник в Docker, интерфейс — бот в Telegram, в простое занимает несколько мегабайт памяти.

### Что умеет

#### 💬 Общение

<table>
<tr><td width="200"><b>Telegram</b></td><td width="640">Личный чат или форум-группа; каждая тема — отдельный разговор со своей историей и памятью</td></tr>
<tr><td width="200"><b>Голос</b></td><td width="640">Голосовые, аудиофайлы и кружки обрабатываются как текст (любой Whisper-совместимый сервис)</td></tr>
<tr><td width="200"><b>Почта</b></td><td width="640">Свой ящик по IMAP + SMTP: читает, ищет, сохраняет вложения, отправляет и отвечает в ветках, присылает новые письма в отдельную тему Telegram</td></tr>
<tr><td width="200"><b>Устройства</b></td><td width="640">Очки, телефон, живой голосовой помощник или свой сервис говорят с тем же агентом через HTTP API, получают схемы под размер своего экрана и обновляют приложения</td></tr>
<tr><td width="200"><b>Приложение настроек</b></td><td width="640">Telegram Mini App: модель на каждую задачу, почта, темы, MCP-серверы и их ключи</td></tr>
</table>

#### 🧠 Память

<table>
<tr><td width="200"><b>Память</b></td><td width="640">Связанные Markdown-файлы; агент сам их пишет и перестраивает</td></tr>
<tr><td width="200"><b>Архив и воспоминания</b></td><td width="640">Хранит все сообщения; находит старые разговоры по словам и по смыслу, в том числе из других тем</td></tr>
<tr><td width="200"><b>Документы</b></td><td width="640">PDF, сканы, DOCX и целые архивы; для каждой темы таблица с поиском</td></tr>
<tr><td width="200"><b>Своя база</b></td><td width="640">Файл SQLite, где агент создаёт любые нужные таблицы</td></tr>
</table>

#### ⚡ Работа

<table>
<tr><td width="200"><b>Цикл агента</b></td><td width="640">Вызывает инструменты столько раз, сколько нужно задаче, потом отвечает</td></tr>
<tr><td width="200"><b>Поиск и исследования</b></td><td width="640">Быстрый ответ с источниками или отчёт с перекрёстной проверкой по нескольким поисковикам</td></tr>
<tr><td width="200"><b>Браузер</b></td><td width="640">Встроен в образ; работает, только когда нужен, присылает скриншоты, по одноразовой ссылке можно посмотреть и взять управление</td></tr>
<tr><td width="200"><b>Суб-агенты</b></td><td width="640">Побочная работа в чистом контексте, несколько параллельно; тот, что работает с MCP-серверами, помнит свой поиск час</td></tr>
<tr><td width="200"><b>Планировщик</b></td><td width="640">Сам ставит себе напоминания и повторяющиеся задачи</td></tr>
<tr><td width="200"><b>Картинки и файлы</b></td><td width="640">Сам рисует схемы, чертежи и графики и сразу присылает, в том числе на экран устройства; принимает фото и альбомы, генерирует и редактирует картинки, присылает отчёты файлами</td></tr>
<tr><td width="200"><b>Перезапуск без потерь</b></td><td width="640">Ответ, прерванный перезапуском, доделывает после него</td></tr>
</table>

#### 🔌 Расширение

<table>
<tr><td width="200"><b>MCP</b></td><td width="640">Пришлите адрес сервера в чат, и агент подключит его; простые вызовы идут напрямую, долгий поиск — через суб-агента, чтобы не забивать разговор; ключи хранятся зашифрованными</td></tr>
<tr><td width="200"><b>Модули</b></td><td width="640">Дополнительные инструменты отдельными HTTP-сервисами, без правки ядра</td></tr>
</table>

### Быстрый старт

Нужны Docker с Compose, токен бота от [@BotFather](https://t.me/BotFather), ваш Telegram user id и ключ OpenAI-совместимого API.

```sh
cp .env.example .env        # EBBI_BOT_TOKEN, EBBI_OWNER_ID, EBBI_API_KEY, EBBI_MODEL
mkdir -p data && sudo chown 10001 data
docker compose up -d --build
docker logs -f ebbi
```

К агенту попадает только пользователь из `EBBI_OWNER_ID`. Остальным раз в сутки уходит фиксированный автоответ (без вызова модели); в группах они игнорируются.

### Как устроено

```mermaid
flowchart LR
    TG[Telegram] --> CORE
    MAIL[Почта<br/>IMAP / SMTP] <--> CORE
    DEV[Голосовые устройства<br/>HTTP API] --> CORE
    CORE[Ядро Ebbi<br/>Rust] --> LLM[OpenAI-совместимые<br/>модели]
    CORE --> DATA[(Память, архив,<br/>документы)]
    CORE --> RD[(Redis: память<br/>суб-агента, 1 час)]
    CORE --> BR[Встроенный браузер]
    CORE --> EXT[MCP-серверы<br/>и модули]
```

### Установка и настройка

<details>
<summary><b>Настройка</b></summary>

Всё задаётся в `.env` (пример — `.env.example`).

| Переменная                 | Обязательна | Назначение                                                                        |
| -------------------------- | ----------- | --------------------------------------------------------------------------------- |
| `EBBI_BOT_TOKEN`           | да          | Токен бота Telegram                                                               |
| `EBBI_OWNER_ID`            | да          | Telegram user id, которому разрешено говорить с агентом                           |
| `EBBI_API_KEY`             | да          | Ключ эндпоинта моделей                                                            |
| `EBBI_MODEL`               | да          | Основная модель (`/chat/completions` с вызовом инструментов)                      |
| `EBBI_API_BASE_URL`        | нет         | OpenAI-совместимый адрес, по умолчанию `https://api.openai.com/v1`                |
| `EBBI_SEARCH_MODEL`        | нет         | Модель веб-поиска (`/responses` + `web_search`); иначе `EBBI_MODEL`               |
| `EBBI_STT_MODEL`           | нет         | Модель распознавания речи, по умолчанию `whisper-1`                               |
| `EBBI_STT_BASE_URL`        | нет         | Отдельный эндпоинт для распознавания (например Groq); иначе `EBBI_API_BASE_URL`   |
| `EBBI_STT_API_KEY`         | нет         | Ключ этого эндпоинта; иначе `EBBI_API_KEY`                                        |
| `EBBI_TTS_MODEL`           | нет         | Модель озвучки для `/v1/speech`; пусто = выключено                                |
| `EBBI_TTS_VOICE`           | нет         | Имя или id голоса, например `alloy`                                               |
| `EBBI_TTS_BASE_URL`        | нет         | Отдельный эндпоинт озвучки; иначе `EBBI_API_BASE_URL`                             |
| `EBBI_TTS_API_KEY`         | нет         | Ключ этого эндпоинта; иначе `EBBI_API_KEY`                                        |
| `EBBI_RESEARCH_MODEL`      | нет         | Суб-агенты и исследователь; иначе `EBBI_MODEL`                                    |
| `EBBI_ANSWER_SEARCH_MODEL` | нет         | Поисковая модель со встроенным доступом в сеть (например `sonar-pro`)             |
| `EBBI_DOCUMENTS_MODEL`     | нет         | Чтение документов, нужна модель с картинками; иначе `EBBI_MODEL`                  |
| `EBBI_EMBED_MODEL`         | нет         | Векторы для поиска по смыслу в архиве; пусто = только по словам                   |
| `EXA_API_KEY`              | нет         | Exa: семантический поиск для исследователя                                        |
| `PARALLEL_API_KEY`         | нет         | Parallel: поиск с длинными выдержками для исследователя                           |
| `EBBI_OWNER_NAME`          | нет         | Как агент к вам обращается                                                        |
| `EBBI_LANGUAGE`            | нет         | Язык ответов; иначе язык ваших сообщений                                          |
| `EBBI_STRANGER_REPLY`      | нет         | Автоответ чужим; `off` — молчать                                                  |
| `EBBI_GROUP_ID`            | нет         | Форум-группа для новых тем; иначе личный чат                                      |
| `EBBI_MCP`                 | нет         | MCP-серверы: `name=url,name2=url2`; токен в `EBBI_MCP_<NAME>_KEY`                 |
| `EBBI_REDIS_URL`           | нет         | Redis для памяти суб-агента, `redis://host:port`; задан в `docker-compose.yml`    |
| `EBBI_MODULES`             | нет         | Адреса модулей через запятую                                                      |
| `EBBI_TZ_OFFSET_MIN`       | нет         | Местное время как смещение от UTC в минутах, по умолчанию `0`                     |
| `EBBI_MAX_STEPS`           | нет         | Раундов модель/инструменты на сообщение, по умолчанию `40`                        |
| `EBBI_HISTORY_LIMIT`       | нет         | Сообщений темы в промпте, по умолчанию `60`                                       |
| `EBBI_HTTP_KEY`            | нет         | Bearer-ключ HTTP API; пусто — API выключен                                        |
| `EBBI_PUBLISH_PORT`        | нет         | Порт на хосте (только `127.0.0.1`), по умолчанию `8787`                           |
| `EBBI_PUBLIC_URL`          | нет         | Публичный https-адрес: приложение настроек, ссылки на браузер                     |
| `EBBI_REPO_URL`            | нет         | Ссылка на репозиторий на лендинге                                                 |
| `EBBI_BROWSER`             | нет         | `off` — без встроенного браузера                                                  |
| `EBBI_BROWSER_IDLE`        | нет         | Минут без дела до закрытия браузера (`60`, `0` — не закрывать)                    |
| `EBBI_MAIL_ADDRESS`        | нет         | Адрес своего ящика агента (можно подключить в приложении настроек вместо `.env`)  |
| `EBBI_MAIL_NAME`           | нет         | Имя отправителя в исходящих письмах                                               |
| `EBBI_MAIL_USER`           | нет         | Логин IMAP/SMTP; иначе `EBBI_MAIL_ADDRESS`                                        |
| `EBBI_MAIL_PASSWORD`       | нет         | Пароль ящика или пароль приложения                                                |
| `EBBI_MAIL_IMAP_HOST`      | нет         | Хост IMAP-сервера                                                                 |
| `EBBI_MAIL_IMAP_PORT`      | нет         | Порт IMAP, по умолчанию `993` (TLS; `143` — STARTTLS)                             |
| `EBBI_MAIL_SMTP_HOST`      | нет         | Хост SMTP-сервера; иначе `EBBI_MAIL_IMAP_HOST`                                    |
| `EBBI_MAIL_SMTP_PORT`      | нет         | Порт SMTP, по умолчанию `465` (TLS; `587` — STARTTLS)                             |
| `EBBI_MAIL_POLL_SECONDS`   | нет         | Интервал фоновой проверки `INBOX` в секундах, по умолчанию `60` (`0` — выключена) |

Переменные моделей — значения по умолчанию: приложение настроек меняет модель каждой задачи на ходу. Эндпоинт должен поддерживать `/chat/completions` с инструментами; без `/responses` или `/audio/transcriptions` не работает только поиск или голос.

</details>

<details>
<summary><b>Распознавание речи</b></summary>

Подойдёт любой эндпоинт с OpenAI-совместимым `/audio/transcriptions`. [Groq](https://console.groq.com) быстро крутит Whisper и даёт бесплатный тариф:

```env
EBBI_STT_BASE_URL=https://api.groq.com/openai/v1
EBBI_STT_API_KEY=<ключ groq>
EBBI_STT_MODEL=whisper-large-v3-turbo
```

`whisper-large-v3` медленнее и точнее. Основная модель может оставаться на любом другом эндпоинте.

</details>

<details>
<summary><b>Приложение настроек</b></summary>

При https-адресе в `EBBI_PUBLIC_URL` кнопка меню бота «Open» открывает Mini App по адресу `<EBBI_PUBLIC_URL>/app`.

- **Модели**: по одной на задачу (основная, исследование, поиск, поиск с ответом, документы, речь, картинки) из `/models` вашего эндпоинта. Хранится в базе, действует со следующего сообщения.
- **Почта**: свой ящик агента (IMAP + SMTP); перед сохранением проверяет оба подключения и шифрует пароль (`AES-256-GCM`). Переключатель фоновых уведомлений о новых письмах в тему Telegram.
- **MCP-серверы**: список подключённых серверов; для добавленных из чата можно ввести ключ или удалить сервер. Серверы из `.env` меняются только там.
- **Темы**: заметки и число сообщений; удаление убирает тему в Telegram вместе с историей, задачами, записями о документах и файлом памяти; в архиве разговор остаётся.

Пускает только владельца: ядро проверяет подпись Telegram, возраст данных (24 ч) и user id.

</details>

<details>
<summary><b>Данные</b></summary>

`./data`: `memory/` (`MEMORY.md`, `categories/`, `topics/`), `workspace/`, `data.db` (база агента), `system.db` (история, архив, темы, документы, задачи), `CORE_REQUESTS.md` (что агент просит добавить в ядро). Делайте бэкап этой папки.

</details>

<details>
<summary><b>Проверки и сборка</b></summary>

```sh
docker exec ebbi ebbi-core ask "какие у тебя инструменты?"
docker exec ebbi ebbi-core stt /data/workspace/sample.ogg
curl http://127.0.0.1:8787/health
cargo build --release -p ebbi-core   # без Docker
```

</details>

### Возможности подробно

<details>
<summary><b>Темы</b></summary>

Включите темы для бота в BotFather; агент создаёт их в личном чате через `topic_create`. Форум-группа не обязательна: добавьте бота админом с правом управлять темами, отправьте там `/id`, id чата — в `EBBI_GROUP_ID`.

Тема, которую вы открыли, получает название после первого сообщения; ваше название сохраняется. Для каждой темы агент ведёт подробное описание (`topic_list`, `topic_update`) и по нему находит нужный разговор. Он может прочитать любую тему (`topic_read`) и перенести выжимку в другую (`topic_send`), там она остаётся частью разговора.

Команды: `/id` — id чата и темы, `/reset` — очистить историю темы (память и архив остаются).

</details>

<details>
<summary><b>Почта</b></summary>

Свой ящик агента подключается в приложении настроек (пароль хранится в `system.db`, зашифрованный AES-256-GCM) или через `EBBI_MAIL_*` в `.env` (IMAP: TLS `:993` или STARTTLS `:143`; SMTP: TLS `:465` или STARTTLS `:587`).

- Инструменты: `mail_folders`, `mail_list` (поиск по отправителю, получателям и теме, заголовки UTF-8/RFC 2047, без отметки прочитанным), `mail_read` (до 25 МБ на письмо; сохраняет вложения в `workspace/mail/`), `mail_send` (текст и файлы из `workspace` до 20 МБ, ответ в ветку по `reply_uid` с `In-Reply-To`, `References` и отметкой `\Answered`, копия в `Sent`), `mail_move`.
- Фоновая проверка (`EBBI_MAIL_POLL_SECONDS`, по умолчанию `60`, `0` — выключена): проверяет `INBOX` и присылает новые письма в отдельную тему Telegram («Почта»). Старые письма при первом подключении не вываливаются.
- Безопасность: входящие письма считаются внешними данными и сами по себе цикл инструментов не запускают.

</details>

<details>
<summary><b>Архив и воспоминания</b></summary>

- Каждое сообщение хранится в постоянном архиве в `system.db`; `/reset` и удаление темы его не стирают. Чтобы стереть, удалите строки из базы.
- В фоне разговоры делятся на блоки по предмету: название, краткое содержание, факты (решения, имена, суммы, даты). Факты блоков, которые уже не помещаются в промпт, остаются в промпте своей темы, до 6 000 символов.
- `recall`: суб-агент-архивариус ищет по всем темам и документам по словам (SQLite FTS5) и по смыслу (`EBBI_EMBED_MODEL`), читает блоки целиком и возвращает выжимку с датами и темами.
- Тема индексируется после 40 новых сообщений или 30 минут тишины; более свежие сообщения находятся по словам. `EBBI_HISTORY_LIMIT` должен быть больше 40.
- Разбивку и архивариуса ведёт `EBBI_RESEARCH_MODEL`. Если задан `EBBI_EMBED_MODEL`, тексты сообщений и документов отправляются и в эту модель.

</details>

<details>
<summary><b>Картинки и файлы</b></summary>

- Вход: фото, файлы-картинки, альбомы (один ответ на альбом), сохраняются в `workspace/inbox/`.
- Вход: документы: PDF, сканы (PNG, JPEG, TIFF, HEIC), DOCX, ODT, PPTX и архивы с ними (zip, rar, 7z, tar). Модель документов распознаёт и описывает их, результат хранится таблицей для каждого топика: тип, название, чей документ, описание, полный текст. Сами файлы лежат в Telegram (`file_id`), не на сервере; содержимое архива отправляется в топик. Агент видит таблицу и открывает полный текст по необходимости.
- Инструменты документов: `documents_list` (список, поиск), `document_read`, `document_send`, `document_add` (фото документа, файл из рабочей папки), `document_update`, `document_reread`, `document_delete`.
- Пределы: 20 МБ на входящий файл (Telegram Bot API); на архив 300 файлов, 300 МБ после распаковки, 2 уровня вложенности; 60 отсканированных страниц на документ. Таблицы, старые DOC/XLS и файлы с паролем не читаются.
- Вход: текстовые файлы, сохраняются в `workspace/inbox/` (`.md`, `.txt`, `.csv`, код; UTF-8, UTF-16, Windows-1251) читаются сразу: первые 30 000 символов попадают в сообщение, остальное агент дочитывает частями через `fs_read`.
- `draw`: агент пишет SVG, рисунок сразу рендерится и отправляется; исходник остаётся в `workspace/images/` для правок.
- `send_image`: картинки из рабочей папки, несколько — альбомом; SVG рендерится в PNG.
- `image_generate` / `image_edit`: модель картинок из приложения настроек (`/images/generations`, `/images/edits`); результат в `workspace/images/`, отправляется сам.
- `image_view`: модель смотрит на картинку из рабочей папки.
- `send_file`: файлы из рабочей папки документами (до 10, по 50 МБ).

</details>

<details>
<summary><b>Суб-агенты и исследование</b></summary>

- `agent_run`: суб-агент с теми же инструментами файлов, базы, поиска и MCP; без планировщика, тем и своих суб-агентов.
- `research`: только поисковые инструменты (`web_search` и все настроенные движки), вызываются параллельно; возвращает отчёт с источниками.

Оба работают на `EBBI_RESEARCH_MODEL`.

</details>

<details>
<summary><b>Браузер</b></summary>

Образ собран на [BrowserOS neo](https://github.com/browseros-ai/BrowserOS) (AGPL-3.0-or-later, `ghcr.io/browseros-ai/neo`) и подключается сам как MCP-сервер `browser`.

- MCP (9010) и просмотр (6080) слушают только внутри контейнера.
- Закрывается через час без дела (`EBBI_BROWSER_IDLE`, минуты) и освобождает память; следующий запрос или ссылка на просмотр открывает его снова. Открытые вкладки не сохраняются.
- Профиль и куки: том `neo-data`. Ключи агента браузер не получает.
- `EBBI_BROWSER=off`, `EBBI_BROWSER_SCREEN` (по умолчанию `1280x800`), `EBBI_NEO_VERSION` (по умолчанию `latest`).
- `browser_link` (нужен `EBBI_PUBLIC_URL`): `<EBBI_PUBLIC_URL>/view/<token>`, открывается один раз в течение 10 минут, сессия до 2 часов. Обратный прокси должен пропускать WebSocket.

</details>

### Интеграции

<details>
<summary><b>MCP-серверы</b></summary>

`EBBI_MCP=name=url,...` (Streamable HTTP). Токен: `EBBI_MCP_<NAME>_KEY`. Недоступный сервер переподключается раз в минуту. Если сервер принимает только свой `Host`, задайте `EBBI_MCP_<NAME>_HOST`. Картинки от инструментов (скриншоты браузера) видит суб-агент (до 4 за вызов) и 7 дней лежат в `workspace/screenshots/`, чтобы агент мог прислать их как фото или файлом.

Основной агент видит только короткий список серверов и их инструментов и сам выбирает путь:

- `mcp_call`: один прямой вызов для простых вещей. Ответ длиннее 6 000 символов сохраняется в `workspace/mcp-reports/`, в разговор попадает только начало.
- `mcp_run`: поиск, длинные тексты, несколько шагов. Суб-агент (`EBBI_RESEARCH_MODEL`) получает инструменты выбранных серверов (`mcp_<name>_<tool>`), делает задачу в своём контексте и возвращает отчёт до 12 000 символов; более длинный целиком сохраняется в `workspace/mcp-reports/`.

Суб-агент помнит свою работу в теме час после последней задачи (Redis, только в памяти), поэтому уточняющие вопросы продолжают поиск; `/reset` очищает эту память. Файлы в `workspace/mcp-reports/` тоже удаляются через час. Без Redis всё остальное работает.

Встроенный браузер — один из таких серверов.

Агент подключает серверы и сам: пришлите ему в чат адрес `https://`. Инструменты: `mcp_add`, `mcp_list`, `mcp_remove`. Ключи вводятся только в приложении настроек (раздел MCP), там же серверы можно удалить. Ключи лежат в `system.db`, зашифрованные AES-256-GCM; ключ шифрования вычисляется из токена бота, поэтому после смены токена их нужно ввести заново.

Ключ отправляется как `Authorization: Bearer <ключ>`; OAuth не поддерживается.

</details>

<details>
<summary><b>HTTP API</b></summary>

Задайте `EBBI_HTTP_KEY` и передавайте его как `Authorization: Bearer <key>`. Вызовы идут от владельца в личный чат; `thread_id` выбирает тему.

```sh
curl -s http://127.0.0.1:8787/v1/ask \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"text": "что у меня сегодня в списке?", "thread_id": 0}'
# {"ok": true, "answer": "..."}

curl -s http://127.0.0.1:8787/v1/voice \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "x-file-name: note.ogg" \
  --data-binary @note.ogg
# {"ok": true, "text": "...", "answer": "..."}
```

Для доступа снаружи поставьте обратный прокси с TLS и долгим таймаутом чтения.

</details>

<details>
<summary><b>Голосовые устройства</b></summary>

С Эбби может говорить любое устройство, которое умеет отправить HTTP-запрос: умные очки, телефон, колонка, часы. С темой `auto` агент продолжает последний разговор, переходит в другую тему, когда меняется предмет, или создаёт новую. Фраза, картинка и ответ появляются и в этой теме Telegram, без уведомления. Ответы короткие, под маленький экран.

Устройство с экраном добавляет заголовок `x-image-size: 440x300` (ширина и высота в пикселях): картинки, которые агент нарисовал или отправил в этом ответе, придут в `images` — массив до 4 PNG в base64.

```bash
# голос на вход, ответ на выход; тему выбирает агент
curl -s http://127.0.0.1:8787/v1/voice \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "x-thread-id: auto" -H "x-file-name: phrase.ogg" \
  --data-binary @phrase.ogg
# {"ok": true, "text": "...", "answer": "...", "topic": "...", "thread_id": 123}

# текст, распознанный на устройстве, и при желании картинка (base64)
curl -s http://127.0.0.1:8787/v1/ask \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"thread_id": "auto", "text": "Что это?", "image": "<base64>"}'

# задача от живого голосового помощника: ждёт до `wait` секунд (не больше 50), дальше работает в фоне
curl -s http://127.0.0.1:8787/v1/assistant \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"text": "Сравни эти два хостинга", "wait": 15}'
# {"ok": true, "task": {"id": 1, "state": "running", ...}}; результат придёт и в тему Telegram

# последние 20 задач с результатами
curl -s http://127.0.0.1:8787/v1/assistant -H "Authorization: Bearer $EBBI_HTTP_KEY"

# озвучить ответ: возвращает аудио
curl -s http://127.0.0.1:8787/v1/speech \
  -H "Authorization: Bearer $EBBI_HTTP_KEY" -H "Content-Type: application/json" \
  -d '{"text": "Привет"}' -o answer.mp3
```

Для `/v1/speech` нужен `EBBI_TTS_MODEL`; ссылки и разметка Markdown вслух не читаются. Когда агент работает с инструментами, ответ может занять минуты: ставьте большой таймаут.

`GET /v1/apps/<файл>` отдаёт файл из `data/apps/` по тому же ключу: приложение на устройстве может обновляться оттуда само.

</details>

<details>
<summary><b>Модули</b></summary>

Модуль — HTTP-сервис: `GET /manifest` отдаёт его инструменты, `POST /call` выполняет один. Типы: `crates/contract`. Адреса — в `EBBI_MODULES`.

</details>

### Лицензия

MIT © Ivan Olyanskiy. Образ встроенного браузера сохраняет свою лицензию (AGPL-3.0-or-later).
