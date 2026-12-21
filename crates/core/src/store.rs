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
    /// One-line note of what the topic is about (written by the agent).
    pub about: String,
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
        Ok(self.sys.lock().unwrap().execute(
            "DELETE FROM messages WHERE chat_id=?1 AND thread_id=?2",
            params![chat_id, thread_id],
        )?)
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
            "SELECT chat_id, thread_id, name, about FROM topics WHERE chat_id=?1 AND thread_id=?2",
            params![chat_id, thread_id],
            |r| Ok(Topic { chat_id: r.get(0)?, thread_id: r.get(1)?, name: r.get(2)?, about: r.get(3)? }),
        ).ok()
    }

    pub fn topics(&self) -> Result<Vec<Topic>> {
        let c = self.sys.lock().unwrap();
        let mut st = c.prepare("SELECT chat_id, thread_id, name, about FROM topics ORDER BY ts")?;
        let v = st
            .query_map([], |r| Ok(Topic { chat_id: r.get(0)?, thread_id: r.get(1)?, name: r.get(2)?, about: r.get(3)? }))?
            .filter_map(|r| r.ok())
            .collect();
        Ok(v)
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

    /// Removes a topic with its history and scheduled tasks.
    pub fn delete_topic(&self, chat_id: i64, thread_id: i64) -> Result<()> {
        let c = self.sys.lock().unwrap();
        c.execute("DELETE FROM messages WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
        c.execute("DELETE FROM tasks WHERE chat_id=?1 AND thread_id=?2", params![chat_id, thread_id])?;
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
