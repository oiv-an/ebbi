use std::path::Path;
use std::sync::Mutex;

use anyhow::Result;
use rusqlite::{Connection, params, types::ValueRef};
use serde_json::{Value, json};

/// Two SQLite files: `system.db` (history, topics, offsets — owned by the core) and `data.db`
/// (the agent's own database: it creates, alters and fills any tables through the `sql` tool).
pub struct Store {
    sys: Mutex<Connection>,
    data: Mutex<Connection>,
}

#[derive(Debug, Clone)]
pub struct Topic {
    pub chat_id: i64,
    pub thread_id: i64,
    pub name: String,
    /// Description of what is discussed in the topic (written by the agent).
    pub about: String,
    /// Time of the last stored message, or of the topic's creation.
    pub last_ts: i64,
}

const TOPIC_COLUMNS: &str = "chat_id, thread_id, name, about, COALESCE((SELECT MAX(m.ts) FROM messages m \
     WHERE m.chat_id=topics.chat_id AND m.thread_id=topics.thread_id), topics.ts)";

fn topic_row(r: &rusqlite::Row) -> rusqlite::Result<Topic> {
    Ok(Topic { chat_id: r.get(0)?, thread_id: r.get(1)?, name: r.get(2)?, about: r.get(3)?, last_ts: r.get(4)? })
}

/// One readable line of a conversation: who, when, what.
#[derive(Debug, Clone)]
pub struct Line {
    pub ts: i64,
    pub role: String,
    pub text: String,
}

/// A scheduled task: at `next_ts` the agent gets `prompt` as a message in the topic.
#[derive(Debug, Clone)]
pub struct Task {
    pub id: i64,
    pub chat_id: i64,
    pub thread_id: i64,
    pub prompt: String,
    pub next_ts: i64,
    /// Repeat interval in seconds; 0 = run once.
    pub every_sec: i64,
}

/// A document of a topic. The file itself stays in Telegram (`file_id`); only what was read from it is kept here.
#[derive(Debug, Clone, Default)]
pub struct Document {
    pub id: i64,
    pub chat_id: i64,
    pub thread_id: i64,
    pub file_id: String,
    /// Telegram's `file_unique_id`: the same for every copy of one uploaded file.
    pub unique_id: String,
    pub name: String,
    /// Name of the archive the file came from; empty = sent on its own.
    pub source: String,
    pub size: i64,
    pub pages: i64,
    /// Type of the document (passport, contract, invoice...), written by the recognition model.
    pub kind: String,
    pub title: String,
    pub about: String,
    /// Whom the document belongs to or concerns.
    pub persons: String,
    pub text: String,
    /// `new` = not read yet, `ready`, or `failed` (the reason is in `about`).
    pub status: String,
}

const DOC_COLUMNS: &str = "id, chat_id, thread_id, file_id, unique_id, name, source, size, pages, kind, title, about, persons, text, status";

fn doc_row(r: &rusqlite::Row) -> rusqlite::Result<Document> {
    Ok(Document {
        id: r.get(0)?, chat_id: r.get(1)?, thread_id: r.get(2)?, file_id: r.get(3)?, unique_id: r.get(4)?, name: r.get(5)?,
        source: r.get(6)?, size: r.get(7)?, pages: r.get(8)?, kind: r.get(9)?, title: r.get(10)?, about: r.get(11)?,
        persons: r.get(12)?, text: r.get(13)?, status: r.get(14)?,
    })
}

/// The permanent archive. Triggers copy every message into it, so `/reset` and topic deletion lose nothing.
/// Chat 0 (checks from the shell) is not archived. Words are indexed with FTS5; `ё` is stored as `е`.
const ARCHIVE_SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS archive(
        id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
        body TEXT NOT NULL, ts INTEGER NOT NULL);
    CREATE INDEX IF NOT EXISTS archive_topic ON archive(chat_id, thread_id, id);
    CREATE TABLE IF NOT EXISTS archive_topics(
        chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL, name TEXT NOT NULL, PRIMARY KEY(chat_id, thread_id));
    CREATE TABLE IF NOT EXISTS blocks(
        id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
        first_id INTEGER NOT NULL, last_id INTEGER NOT NULL, first_ts INTEGER NOT NULL, last_ts INTEGER NOT NULL,
        title TEXT NOT NULL, summary TEXT NOT NULL, facts TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS blocks_topic ON blocks(chat_id, thread_id, last_id);
    CREATE TABLE IF NOT EXISTS vectors(
        kind TEXT NOT NULL, ref INTEGER NOT NULL, part INTEGER NOT NULL, model TEXT NOT NULL, vec BLOB NOT NULL,
        PRIMARY KEY(kind, ref, part, model));
    CREATE VIRTUAL TABLE IF NOT EXISTS archive_fts USING fts5(text);
    CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(text);

    CREATE TRIGGER IF NOT EXISTS messages_archive AFTER INSERT ON messages WHEN NEW.chat_id != 0 BEGIN
        INSERT OR IGNORE INTO archive(id, chat_id, thread_id, body, ts)
            VALUES(NEW.id, NEW.chat_id, NEW.thread_id, NEW.body, NEW.ts);
    END;
    CREATE TRIGGER IF NOT EXISTS archive_words AFTER INSERT ON archive
        WHEN json_extract(NEW.body, '$.role') IN ('user', 'assistant') AND json_type(NEW.body, '$.content') = 'text' BEGIN
        INSERT INTO archive_fts(rowid, text)
            VALUES(NEW.id, replace(replace(json_extract(NEW.body, '$.content'), 'ё', 'е'), 'Ё', 'Е'));
    END;
    CREATE TRIGGER IF NOT EXISTS archive_gone AFTER DELETE ON archive BEGIN
        DELETE FROM archive_fts WHERE rowid = OLD.id;
    END;
    CREATE TRIGGER IF NOT EXISTS documents_words AFTER UPDATE ON documents WHEN NEW.chat_id != 0 BEGIN
        DELETE FROM documents_fts WHERE rowid = NEW.id;
        INSERT INTO documents_fts(rowid, text) VALUES(NEW.id, replace(replace(
            NEW.name || ' ' || NEW.kind || ' ' || NEW.title || ' ' || NEW.persons || ' ' || NEW.about || ' ' || NEW.text, 'ё', 'е'), 'Ё', 'Е'));
        DELETE FROM vectors WHERE kind = 'document' AND ref = NEW.id;
    END;
    CREATE TRIGGER IF NOT EXISTS documents_gone AFTER DELETE ON documents BEGIN
        DELETE FROM documents_fts WHERE rowid = OLD.id;
        DELETE FROM vectors WHERE kind = 'document' AND ref = OLD.id;
    END;

    INSERT OR IGNORE INTO archive(id, chat_id, thread_id, body, ts)
        SELECT id, chat_id, thread_id, body, ts FROM messages WHERE chat_id != 0;
    INSERT INTO documents_fts(rowid, text) SELECT id, replace(replace(
            name || ' ' || kind || ' ' || title || ' ' || persons || ' ' || about || ' ' || text, 'ё', 'е'), 'Ё', 'Е')
        FROM documents WHERE chat_id != 0 AND id NOT IN (SELECT rowid FROM documents_fts);";

/// One archived message.
#[derive(Debug, Clone)]
pub struct Archived {
    pub id: i64,
    pub chat_id: i64,
    pub thread_id: i64,
    pub body: Value,
    pub ts: i64,
}

/// A part of a conversation about one subject.
#[derive(Debug, Clone, Default)]
pub struct Block {
    pub id: i64,
    pub chat_id: i64,
    pub thread_id: i64,
    /// First and last archived message.
    pub first_id: i64,
    pub last_id: i64,
    pub first_ts: i64,
    pub last_ts: i64,
    pub title: String,
    pub summary: String,
    /// Decisions, agreements, names, amounts, dates: what must not be forgotten.
    pub facts: String,
}

const BLOCK_COLUMNS: &str = "id, chat_id, thread_id, first_id, last_id, first_ts, last_ts, title, summary, facts";

fn block_row(r: &rusqlite::Row) -> rusqlite::Result<Block> {
    Ok(Block {
        id: r.get(0)?, chat_id: r.get(1)?, thread_id: r.get(2)?, first_id: r.get(3)?, last_id: r.get(4)?,
        first_ts: r.get(5)?, last_ts: r.get(6)?, title: r.get(7)?, summary: r.get(8)?, facts: r.get(9)?,
    })
}

const TASK_COLUMNS: &str = "id, chat_id, thread_id, prompt, next_ts, every_sec";

fn task_row(r: &rusqlite::Row) -> rusqlite::Result<Task> {
    Ok(Task { id: r.get(0)?, chat_id: r.get(1)?, thread_id: r.get(2)?, prompt: r.get(3)?, next_ts: r.get(4)?, every_sec: r.get(5)? })
}

fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

impl Store {
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let sys = Connection::open(dir.join("system.db"))?;
        sys.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS messages(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
                 body TEXT NOT NULL, ts INTEGER NOT NULL);
             CREATE INDEX IF NOT EXISTS messages_topic ON messages(chat_id, thread_id, id);
             CREATE TABLE IF NOT EXISTS topics(
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
                 name TEXT NOT NULL, created_by TEXT NOT NULL, ts INTEGER NOT NULL,
                 PRIMARY KEY(chat_id, thread_id));
             CREATE TABLE IF NOT EXISTS notes(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
                 body TEXT NOT NULL, ts INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS turns(
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL, ts INTEGER NOT NULL,
                 PRIMARY KEY(chat_id, thread_id));
             CREATE TABLE IF NOT EXISTS jobs(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
                 body TEXT NOT NULL, ts INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS documents(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
                 file_id TEXT NOT NULL, unique_id TEXT NOT NULL,
                 name TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',
                 size INTEGER NOT NULL DEFAULT 0, pages INTEGER NOT NULL DEFAULT 0,
                 kind TEXT NOT NULL DEFAULT '', title TEXT NOT NULL DEFAULT '', about TEXT NOT NULL DEFAULT '',
                 persons TEXT NOT NULL DEFAULT '', text TEXT NOT NULL DEFAULT '',
                 status TEXT NOT NULL DEFAULT 'new', ts INTEGER NOT NULL);
             CREATE INDEX IF NOT EXISTS documents_topic ON documents(chat_id, thread_id, id);
             CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS tasks(
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL,
                 prompt TEXT NOT NULL, next_ts INTEGER NOT NULL,
                 every_sec INTEGER NOT NULL DEFAULT 0, ts INTEGER NOT NULL);",
        )?;
        // Columns added after the first release; the error "duplicate column" on later starts is expected.
        let _ = sys.execute("ALTER TABLE topics ADD COLUMN about TEXT NOT NULL DEFAULT ''", []);
        let _ = sys.execute("ALTER TABLE topics ADD COLUMN auto_name INTEGER NOT NULL DEFAULT 0", []);
        sys.execute_batch(ARCHIVE_SCHEMA)?;
        let data = Connection::open(dir.join("data.db"))?;
        data.execute_batch("PRAGMA journal_mode=WAL;")?;
        Ok(Self { sys: Mutex::new(sys), data: Mutex::new(data) })
    }

    // ---------- history ----------

    /// `body` is one chat-completions message object (role, content, tool_calls, tool_call_id).
    pub fn add_message(&self, chat_id: i64, thread_id: i64, body: &Value) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "INSERT INTO messages(chat_id, thread_id, body, ts) VALUES(?1, ?2, ?3, ?4)",
            params![chat_id, thread_id, body.to_string(), now()],
        )?;
        Ok(())
    }

    /// Last `limit` messages of a topic, oldest first, starting at a user message so that tool results
    /// never appear without the assistant message that requested them.
    pub fn history(&self, chat_id: i64, thread_id: i64, limit: usize) -> Result<Vec<Value>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(
            "SELECT body FROM messages WHERE chat_id=?1 AND thread_id=?2 ORDER BY id DESC LIMIT ?3",
        )?;
        let mut rows: Vec<Value> = st
            .query_map(params![chat_id, thread_id, limit as i64], |r| r.get::<_, String>(0))?
            .filter_map(|r| r.ok())
            .filter_map(|s| serde_json::from_str(&s).ok())
            .collect();
        rows.reverse();
        let start = rows.iter().position(|m| m["role"] == "user").unwrap_or(rows.len());
        Ok(rows.split_off(start))
    }

    pub fn clear_history(&self, chat_id: i64, thread_id: i64) -> Result<usize> {
        let c = self.sys.lock().unwrap();
        c.execute("DELETE FROM notes WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        Ok(c.execute("DELETE FROM messages WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?)
    }

    /// Marks a topic whose message is being answered; the mark survives a restart of the process.
    pub fn turn_begin(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "INSERT OR REPLACE INTO turns(chat_id, thread_id, ts) VALUES(?1, ?2, ?3)",
            params![chat_id, thread_id, now()],
        )?;
        Ok(())
    }

    pub fn turn_end(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        self.sys.lock().unwrap().execute("DELETE FROM turns WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        Ok(())
    }

    /// True while a message of the topic is being answered.
    pub fn turn_running(&self, chat_id: i64, thread_id: i64) -> bool {
        self.sys.lock().unwrap()
            .query_row("SELECT 1 FROM turns WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id], |_| Ok(()))
            .is_ok()
    }

    /// Topics whose turn was cut off by a restart less than `max_age` seconds ago. All marks are removed,
    /// so a turn that brings the process down is not repeated forever.
    pub fn take_interrupted(&self, max_age: i64) -> Result<Vec<(i64, i64)>> {
        let c = self.sys.lock().unwrap();
        let rows = c.prepare("SELECT chat_id, thread_id FROM turns WHERE chat_id != 0 AND ts >= ?1 ORDER BY ts")?
            .query_map(params![now() - max_age], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<Vec<(i64, i64)>>>()?;
        c.execute("DELETE FROM turns", [])?;
        Ok(rows)
    }

    /// Remembers an incoming message (Telegram JSON) while its files are downloaded and read,
    /// before it becomes a part of the conversation.
    pub fn job_add(&self, chat_id: i64, thread_id: i64, body: &Value) -> Result<i64> {
        let c = self.sys.lock().unwrap();
        c.execute(
            "INSERT INTO jobs(chat_id, thread_id, body, ts) VALUES(?1, ?2, ?3, ?4)",
            params![chat_id, thread_id, body.to_string(), now()],
        )?;
        Ok(c.last_insert_rowid())
    }

    pub fn job_delete(&self, id: i64) -> Result<()> {
        self.sys.lock().unwrap().execute("DELETE FROM jobs WHERE id=?1", params![id])?;
        Ok(())
    }

    /// Messages whose files were being read when the process stopped. All of them are removed: one repeat each.
    pub fn take_jobs(&self, max_age: i64) -> Result<Vec<(i64, i64, Value)>> {
        let c = self.sys.lock().unwrap();
        let rows = c.prepare("SELECT chat_id, thread_id, body FROM jobs WHERE ts >= ?1 ORDER BY id")?
            .query_map(params![now() - max_age], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, String>(2)?)))?
            .collect::<rusqlite::Result<Vec<(i64, i64, String)>>>()?;
        c.execute("DELETE FROM jobs", [])?;
        Ok(rows.into_iter().filter_map(|(chat, thread, body)| Some((chat, thread, serde_json::from_str(&body).ok()?))).collect())
    }

    /// Id of the newest stored message; a mark for `rollback`.
    pub fn last_message_id(&self) -> Result<i64> {
        Ok(self.sys.lock().unwrap().query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |r| r.get(0))?)
    }

    /// Removes the messages of a topic stored after `mark` (a turn that moved to another topic), also from
    /// the archive: the phrase is stored again in the topic it moved to.
    pub fn rollback(&self, chat_id: i64, thread_id: i64, mark: i64) -> Result<()> {
        let c = self.sys.lock().unwrap();
        for table in ["messages", "archive"] {
            c.execute(
                &format!("DELETE FROM {table} WHERE chat_id=?1 AND thread_id=?2 AND id>?3"),
                params![chat_id, thread_id, mark],
            )?;
        }
        Ok(())
    }

    /// Leaves a message for another topic. It joins that history at the start of the topic's next turn:
    /// writing there directly could split a tool call from its result while a turn is running.
    pub fn add_note(&self, chat_id: i64, thread_id: i64, body: &Value) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "INSERT INTO notes(chat_id, thread_id, body, ts) VALUES(?1, ?2, ?3, ?4)",
            params![chat_id, thread_id, body.to_string(), now()],
        )?;
        Ok(())
    }

    /// Moves waiting notes of a topic into its history. Call only while holding the topic's turn lock.
    pub fn flush_notes(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        let c = self.sys.lock().unwrap();
        let tx = c.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO messages(chat_id, thread_id, body, ts)
             SELECT chat_id, thread_id, body, ts FROM notes WHERE chat_id=?1 AND thread_id=?2 ORDER BY id",
            params![chat_id, thread_id],
        )?;
        tx.execute("DELETE FROM notes WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        tx.commit()?;
        Ok(())
    }

    /// Last `limit` spoken lines of a topic (no tool traffic), oldest first; `query` keeps only lines containing it.
    pub fn transcript(&self, chat_id: i64, thread_id: i64, query: &str, limit: usize) -> Result<Vec<Line>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(
            "SELECT body, ts FROM (
                 SELECT 1 AS part, id, body, ts FROM notes WHERE chat_id=?1 AND thread_id=?2
                 UNION ALL SELECT 0, id, body, ts FROM messages WHERE chat_id=?1 AND thread_id=?2)
             ORDER BY part DESC, id DESC",
        )?;
        let query = query.to_lowercase();
        let mut lines: Vec<Line> = st
            .query_map(params![chat_id, thread_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?
            .filter_map(|r| r.ok())
            .filter_map(|(body, ts)| {
                let m: Value = serde_json::from_str(&body).ok()?;
                let role = m["role"].as_str().filter(|r| matches!(*r, "user" | "assistant"))?.to_string();
                let text = m["content"].as_str().map(str::trim).filter(|t| !t.is_empty())?.to_string();
                if !query.is_empty() && !text.to_lowercase().contains(&query) { return None; }
                Some(Line { ts, role, text })
            })
            .take(limit)
            .collect();
        lines.reverse();
        Ok(lines)
    }

    // ---------- topics ----------

    pub fn upsert_topic(&self, chat_id: i64, thread_id: i64, name: &str, created_by: &str) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "INSERT INTO topics(chat_id, thread_id, name, created_by, ts) VALUES(?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(chat_id, thread_id) DO UPDATE SET name=excluded.name",
            params![chat_id, thread_id, name, created_by, now()],
        )?;
        Ok(())
    }

    pub fn topic(&self, chat_id: i64, thread_id: i64) -> Option<Topic> {
        self.sys.lock().unwrap().query_row(
            &format!("SELECT {TOPIC_COLUMNS} FROM topics WHERE chat_id=?1 AND thread_id=?2"),
            params![chat_id, thread_id],
            topic_row,
        ).ok()
    }

    pub fn topics(&self) -> Result<Vec<Topic>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(&format!("SELECT {TOPIC_COLUMNS} FROM topics ORDER BY topics.ts"))?;
        let v = st.query_map([], topic_row)?.filter_map(|r| r.ok()).collect();
        Ok(v)
    }

    /// The topic the owner talked in last, by voice or in Telegram; `None` when unknown or deleted.
    pub fn current_topic(&self) -> Option<Topic> {
        let v = self.kv_get("current_topic")?;
        let (chat, thread) = v.split_once(':')?;
        self.topic(chat.parse().ok()?, thread.parse().ok()?)
    }

    pub fn set_current_topic(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        self.kv_set("current_topic", &format!("{chat_id}:{thread_id}"))
    }

    /// Changes the stored name and/or the note of a topic; `None` leaves the field as it is.
    pub fn topic_describe(&self, chat_id: i64, thread_id: i64, name: Option<&str>, about: Option<&str>) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "UPDATE topics SET name=COALESCE(?3, name), about=COALESCE(?4, about) WHERE chat_id=?1 AND thread_id=?2",
            params![chat_id, thread_id, name, about],
        )?;
        Ok(())
    }

    /// Marks a topic as waiting for a name from the agent (set for new topics, cleared on a human rename).
    pub fn topic_auto_name(&self, chat_id: i64, thread_id: i64, pending: bool) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "UPDATE topics SET auto_name=?3 WHERE chat_id=?1 AND thread_id=?2",
            params![chat_id, thread_id, pending as i64],
        )?;
        Ok(())
    }

    /// Returns true exactly once for a topic that waits for a name.
    pub fn topic_take_auto_name(&self, chat_id: i64, thread_id: i64) -> bool {
        self.sys.lock().unwrap().execute(
            "UPDATE topics SET auto_name=0 WHERE chat_id=?1 AND thread_id=?2 AND auto_name=1",
            params![chat_id, thread_id],
        ).map(|n| n > 0).unwrap_or(false)
    }

    /// Number of stored messages of a topic.
    pub fn message_count(&self, chat_id: i64, thread_id: i64) -> i64 {
        self.sys.lock().unwrap().query_row(
            "SELECT COUNT(*) FROM messages WHERE chat_id=?1 AND thread_id=?2",
            params![chat_id, thread_id],
            |r| r.get(0),
        ).unwrap_or(0)
    }

    /// Removes a topic with its history, scheduled tasks and document records. The archive keeps the conversation.
    pub fn delete_topic(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        let c = self.sys.lock().unwrap();
        c.execute(
            "INSERT OR REPLACE INTO archive_topics(chat_id, thread_id, name) SELECT chat_id, thread_id, name FROM topics WHERE chat_id=?1 AND thread_id=?2",
            params![chat_id, thread_id],
        )?;
        c.execute("DELETE FROM messages WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        c.execute("DELETE FROM notes WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        c.execute("DELETE FROM tasks WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        c.execute("DELETE FROM documents WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        c.execute("DELETE FROM topics WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        Ok(())
    }

    // ---------- key/value ----------

    pub fn kv_get(&self, k: &str) -> Option<String> {
        self.sys.lock().unwrap().query_row("SELECT v FROM kv WHERE k=?1", params![k], |r| r.get(0)).ok()
    }

    pub fn kv_set(&self, k: &str, v: &str) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "INSERT INTO kv(k, v) VALUES(?1, ?2) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            params![k, v],
        )?;
        Ok(())
    }

    pub fn kv_delete(&self, k: &str) -> Result<()> {
        self.sys.lock().unwrap().execute("DELETE FROM kv WHERE k=?1", params![k])?;
        Ok(())
    }

    // ---------- scheduled tasks ----------

    pub fn task_add(&self, chat_id: i64, thread_id: i64, prompt: &str, next_ts: i64, every_sec: i64) -> Result<i64> {
        let c = self.sys.lock().unwrap();
        c.execute(
            "INSERT INTO tasks(chat_id, thread_id, prompt, next_ts, every_sec, ts) VALUES(?1, ?2, ?3, ?4, ?5, ?6)",
            params![chat_id, thread_id, prompt, next_ts, every_sec, now()],
        )?;
        Ok(c.last_insert_rowid())
    }

    pub fn tasks(&self) -> Result<Vec<Task>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(&format!("SELECT {TASK_COLUMNS} FROM tasks ORDER BY next_ts"))?;
        let v = st.query_map([], task_row)?.filter_map(|r| r.ok()).collect();
        Ok(v)
    }

    pub fn tasks_due(&self, ts: i64) -> Result<Vec<Task>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(&format!("SELECT {TASK_COLUMNS} FROM tasks WHERE next_ts <= ?1 ORDER BY next_ts"))?;
        let v = st.query_map(params![ts], task_row)?.filter_map(|r| r.ok()).collect();
        Ok(v)
    }

    pub fn task_reschedule(&self, id: i64, next_ts: i64) -> Result<()> {
        self.sys.lock().unwrap().execute("UPDATE tasks SET next_ts=?2 WHERE id=?1", params![id, next_ts])?;
        Ok(())
    }

    pub fn task_delete(&self, id: i64) -> Result<usize> {
        Ok(self.sys.lock().unwrap().execute("DELETE FROM tasks WHERE id=?1", params![id])?)
    }

    // ---------- documents ----------

    /// Adds a document that is not read yet and returns its id. A file already known in this topic keeps
    /// its record, so sending it twice makes no duplicate.
    pub fn doc_add(&self, d: &Document) -> Result<i64> {
        let c = self.sys.lock().unwrap();
        if !d.unique_id.is_empty() {
            let known = c.query_row(
                "SELECT id FROM documents WHERE chat_id=?1 AND thread_id=?2 AND unique_id=?3",
                params![d.chat_id, d.thread_id, d.unique_id],
                |r| r.get::<_, i64>(0),
            );
            if let Ok(id) = known { return Ok(id); }
        }
        c.execute(
            "INSERT INTO documents(chat_id, thread_id, file_id, unique_id, name, source, size, ts) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![d.chat_id, d.thread_id, d.file_id, d.unique_id, d.name, d.source, d.size, now()],
        )?;
        Ok(c.last_insert_rowid())
    }

    /// Stores everything that was read from the document (also used for corrections).
    pub fn doc_save(&self, d: &Document) -> Result<()> {
        self.sys.lock().unwrap().execute(
            "UPDATE documents SET pages=?2, kind=?3, title=?4, about=?5, persons=?6, text=?7, status=?8 WHERE id=?1",
            params![d.id, d.pages, d.kind, d.title, d.about, d.persons, d.text, d.status],
        )?;
        Ok(())
    }

    pub fn doc(&self, id: i64) -> Option<Document> {
        self.sys.lock().unwrap()
            .query_row(&format!("SELECT {DOC_COLUMNS} FROM documents WHERE id=?1"), params![id], doc_row)
            .ok()
    }

    /// Documents of one topic, or of all topics with `None`, oldest first.
    pub fn docs(&self, topic: Option<(i64, i64)>) -> Result<Vec<Document>> {
        let c = self.sys.lock().unwrap();
        let (chat, thread) = topic.unwrap_or((0, 0));
        let mut st = c.prepare(&format!(
            "SELECT {DOC_COLUMNS} FROM documents WHERE ?1 OR (chat_id=?2 AND thread_id=?3) ORDER BY id"
        ))?;
        let v = st.query_map(params![topic.is_none(), chat, thread], doc_row)?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(v)
    }

    /// Removes the record only; the file stays in Telegram.
    pub fn doc_delete(&self, id: i64) -> Result<usize> {
        Ok(self.sys.lock().unwrap().execute("DELETE FROM documents WHERE id=?1", params![id])?)
    }

    // ---------- archive ----------

    /// Name of a topic, also of a deleted one.
    pub fn archive_topic_name(&self, chat_id: i64, thread_id: i64) -> String {
        self.sys.lock().unwrap().query_row(
            "SELECT COALESCE((SELECT name FROM topics WHERE chat_id=?1 AND thread_id=?2),
                             (SELECT name || ' (deleted)' FROM archive_topics WHERE chat_id=?1 AND thread_id=?2), '(no name)')",
            params![chat_id, thread_id],
            |r| r.get(0),
        ).unwrap_or_default()
    }

    /// Archived messages of a topic with ids from `from` to `to`, oldest first.
    pub fn archive_range(&self, chat_id: i64, thread_id: i64, from: i64, to: i64, limit: usize) -> Result<Vec<Archived>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(
            "SELECT id, chat_id, thread_id, body, ts FROM archive WHERE chat_id=?1 AND thread_id=?2 AND id BETWEEN ?3 AND ?4 ORDER BY id LIMIT ?5",
        )?;
        let rows = st.query_map(params![chat_id, thread_id, from, to, limit as i64], |r| {
            Ok(Archived {
                id: r.get(0)?, chat_id: r.get(1)?, thread_id: r.get(2)?,
                body: serde_json::from_str(&r.get::<_, String>(3)?).unwrap_or(Value::Null), ts: r.get(4)?,
            })
        })?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Chat, thread and time of an archived message.
    pub fn archive_place(&self, id: i64) -> Option<(i64, i64, i64)> {
        self.sys.lock().unwrap()
            .query_row("SELECT chat_id, thread_id, ts FROM archive WHERE id=?1", params![id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .ok()
    }

    /// Topics with messages not yet put into blocks: chat, thread, last id in a block, number of messages, time of the newest.
    pub fn archive_pending(&self) -> Result<Vec<(i64, i64, i64, i64, i64)>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(
            "SELECT a.chat_id, a.thread_id, COALESCE(b.last, 0), COUNT(*), MAX(a.ts) FROM archive a
             LEFT JOIN (SELECT chat_id, thread_id, MAX(last_id) AS last FROM blocks GROUP BY chat_id, thread_id) b
                 ON b.chat_id=a.chat_id AND b.thread_id=a.thread_id
             WHERE a.id > COALESCE(b.last, 0) GROUP BY a.chat_id, a.thread_id",
        )?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Ids found by an FTS5 expression, best first. `table` = `archive_fts` or `documents_fts`.
    pub fn words_search(&self, table: &str, expression: &str, limit: usize) -> Result<Vec<i64>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(&format!("SELECT rowid FROM {table} WHERE {table} MATCH ?1 ORDER BY rank LIMIT ?2"))?;
        let rows = st.query_map(params![expression, limit as i64], |r| r.get(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn blocks_add(&self, blocks: &[Block]) -> Result<()> {
        let c = self.sys.lock().unwrap();
        let tx = c.unchecked_transaction()?;
        for b in blocks {
            tx.execute(
                "INSERT INTO blocks(chat_id, thread_id, first_id, last_id, first_ts, last_ts, title, summary, facts) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![b.chat_id, b.thread_id, b.first_id, b.last_id, b.first_ts, b.last_ts, b.title, b.summary, b.facts],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn block(&self, id: i64) -> Option<Block> {
        self.sys.lock().unwrap()
            .query_row(&format!("SELECT {BLOCK_COLUMNS} FROM blocks WHERE id=?1"), params![id], block_row).ok()
    }

    /// The block an archived message belongs to; `None` while it is not in a block yet.
    pub fn block_of(&self, chat_id: i64, thread_id: i64, message: i64) -> Option<Block> {
        self.sys.lock().unwrap().query_row(
            &format!("SELECT {BLOCK_COLUMNS} FROM blocks WHERE chat_id=?1 AND thread_id=?2 AND first_id<=?3 AND last_id>=?3"),
            params![chat_id, thread_id, message],
            block_row,
        ).ok()
    }

    /// Blocks of one topic (or of all with `None`), oldest first.
    pub fn blocks(&self, topic: Option<(i64, i64)>) -> Result<Vec<Block>> {
        let c = self.sys.lock().unwrap();
        let (chat, thread) = topic.unwrap_or((0, 0));
        let mut st = c.prepare(&format!("SELECT {BLOCK_COLUMNS} FROM blocks WHERE ?1 OR (chat_id=?2 AND thread_id=?3) ORDER BY first_id"))?;
        let rows = st.query_map(params![topic.is_none(), chat, thread], block_row)?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Id of the oldest message among the last `limit` ones of a topic: where the visible history begins.
    pub fn window_start(&self, chat_id: i64, thread_id: i64, limit: usize) -> Option<i64> {
        self.sys.lock().unwrap().query_row(
            "SELECT MIN(id) FROM (SELECT id FROM messages WHERE chat_id=?1 AND thread_id=?2 ORDER BY id DESC LIMIT ?3)",
            params![chat_id, thread_id, limit as i64],
            |r| r.get::<_, Option<i64>>(0),
        ).ok().flatten()
    }

    /// Blocks and read documents that have no vector of this model yet.
    pub fn vectors_missing(&self, model: &str, limit: usize) -> Result<Vec<(String, i64)>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare(
            "SELECT 'block', id FROM blocks WHERE id NOT IN (SELECT ref FROM vectors WHERE kind='block' AND model=?1)
             UNION ALL SELECT 'document', id FROM documents WHERE chat_id != 0 AND status='ready'
                 AND id NOT IN (SELECT ref FROM vectors WHERE kind='document' AND model=?1) LIMIT ?2",
        )?;
        let rows = st.query_map(params![model, limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Stores all vectors of one block or document (little-endian f32).
    pub fn vectors_set(&self, kind: &str, id: i64, model: &str, parts: &[Vec<f32>]) -> Result<()> {
        let c = self.sys.lock().unwrap();
        let tx = c.unchecked_transaction()?;
        for (n, v) in parts.iter().enumerate() {
            let blob: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            tx.execute("INSERT OR REPLACE INTO vectors(kind, ref, part, model, vec) VALUES(?1, ?2, ?3, ?4, ?5)", params![kind, id, n as i64, model, blob])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Blocks and documents closest to `query` (unit vectors, so the dot product is the cosine), best first.
    pub fn vectors_search(&self, model: &str, query: &[f32], limit: usize) -> Result<Vec<(String, i64, f32)>> {
        let mut best: std::collections::HashMap<(String, i64), f32> = std::collections::HashMap::new();
        {
            let c = self.sys.lock().unwrap();
            let mut st = c.prepare("SELECT kind, ref, vec FROM vectors WHERE model=?1")?;
            let mut rows = st.query(params![model])?;
            while let Some(r) = rows.next()? {
                let ValueRef::Blob(blob) = r.get_ref(2)? else { continue };
                if blob.len() != query.len() * 4 { continue; }
                let score: f32 = blob.chunks_exact(4).zip(query).map(|(b, q)| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * q).sum();
                let entry = best.entry((r.get(0)?, r.get(1)?)).or_insert(f32::MIN);
                *entry = entry.max(score);
            }
        }
        let mut out: Vec<(String, i64, f32)> = best.into_iter().map(|((k, id), s)| (k, id, s)).collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out.truncate(limit);
        Ok(out)
    }

    // ---------- the agent's own database ----------

    /// Runs any SQL against `data.db`. A statement that returns rows gives `{columns, rows}` (capped);
    /// anything else (DDL, INSERT, several statements) is executed as a batch.
    pub fn sql(&self, sql: &str, max_rows: usize) -> Result<Value> {
        let c = self.data.lock().unwrap();
        let returns_rows = c.prepare(sql).map(|st| st.column_count() > 0).unwrap_or(false);
        if !returns_rows {
            c.execute_batch(sql)?;
            return Ok(json!({ "ok": true, "changes": c.changes() }));
        }
        let mut st = c.prepare(sql)?;
        let columns: Vec<String> = st.column_names().map(|s| s.to_string()).collect();
        let n = columns.len();
        let mut rows = st.query([])?;
        let mut out: Vec<Value> = Vec::new();
        let mut truncated = false;
        while let Some(r) = rows.next()? {
            if out.len() >= max_rows { truncated = true; break; }
            let mut row = Vec::with_capacity(n);
            for i in 0..n {
                row.push(match r.get_ref(i)? {
                    ValueRef::Null => Value::Null,
                    ValueRef::Integer(v) => json!(v),
                    ValueRef::Real(v) => json!(v),
                    ValueRef::Text(t) => json!(String::from_utf8_lossy(t)),
                    ValueRef::Blob(b) => json!(format!("<blob {} bytes>", b.len())),
                });
            }
            out.push(Value::Array(row));
        }
        Ok(json!({ "columns": columns, "rows": out, "truncated": truncated }))
    }
}
