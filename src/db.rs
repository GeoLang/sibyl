use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

pub const MAX_LOADED_HISTORY_MESSAGES: usize = 200;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Session {
    pub id: String,
    pub name: String,
    pub created_at: String,
    pub active: bool,
    /// the verified `sub` of whoever created it, NULL when sibyl runs with no
    /// gate and on rows that predate the column
    #[serde(skip)]
    pub subject: Option<String>,
    #[serde(skip)]
    pub summary: Option<String>,
    #[serde(skip)]
    pub summary_watermark: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredMessage {
    pub id: i64,
    pub role: String,
    pub content: Option<String>,
    /// raw json array of tool calls as the model sent them
    pub tool_calls: Option<String>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

/// message to append, without the row id
#[derive(Debug, Clone, Default)]
pub struct NewMessage {
    pub role: String,
    pub content: Option<String>,
    pub tool_calls: Option<String>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl NewMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            ..Default::default()
        }
    }

    pub fn assistant(content: Option<String>, tool_calls: Option<String>) -> Self {
        Self {
            role: "assistant".into(),
            content,
            tool_calls,
            ..Default::default()
        }
    }

    pub fn tool(tool_call_id: String, name: String, content: String) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content),
            tool_call_id: Some(tool_call_id),
            name: Some(name),
            ..Default::default()
        }
    }
}

pub struct Db {
    conn: Mutex<Connection>,
}

pub fn now() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .expect("rfc3339 formatting")
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 0,
                summary TEXT,
                summary_watermark INTEGER
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls TEXT,
                tool_call_id TEXT,
                name TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS messages_session_idx ON messages(session_id, id);
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_spend (
                month TEXT PRIMARY KEY,
                usd REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_choices (
                subject TEXT PRIMARY KEY,
                profile TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS daily_usage (
                subject TEXT NOT NULL,
                day TEXT NOT NULL,
                runs INTEGER NOT NULL DEFAULT 0,
                tokens INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (subject, day)
            );",
        )?;
        migrate_sessions(&conn)?;
        migrate_memories(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().expect("db mutex poisoned")
    }

    pub fn list_sessions(&self, subject: Option<&str>) -> Result<Vec<Session>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, name, created_at, active, summary, summary_watermark, subject
             FROM sessions WHERE subject IS ?1 ORDER BY created_at DESC, rowid DESC",
        )?;
        let rows = stmt
            .query_map(params![subject], row_to_session)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// the session `subject` owns under `id`. A row owned by anyone else reads
    /// as absent, so an id cannot be probed
    pub fn get_session(&self, id: &str, subject: Option<&str>) -> Result<Option<Session>> {
        let conn = self.conn();
        let session = conn
            .query_row(
                "SELECT id, name, created_at, active, summary, summary_watermark, subject
                 FROM sessions WHERE id = ?1 AND subject IS ?2",
                params![id, subject],
                row_to_session,
            )
            .optional()?;
        Ok(session)
    }

    /// no ownership check: for callers that already resolved the session
    pub fn session_row(&self, id: &str) -> Result<Option<Session>> {
        let conn = self.conn();
        let session = conn
            .query_row(
                "SELECT id, name, created_at, active, summary, summary_watermark, subject
                 FROM sessions WHERE id = ?1",
                params![id],
                row_to_session,
            )
            .optional()?;
        Ok(session)
    }

    pub fn active_session(&self, subject: Option<&str>) -> Result<Option<Session>> {
        let conn = self.conn();
        let session = conn
            .query_row(
                "SELECT id, name, created_at, active, summary, summary_watermark, subject
                 FROM sessions WHERE active = 1 AND subject IS ?1 LIMIT 1",
                params![subject],
                row_to_session,
            )
            .optional()?;
        Ok(session)
    }

    /// creates a session and makes it the only active one of that subject
    pub fn create_session(&self, name: &str, subject: Option<&str>) -> Result<Session> {
        let session = Session {
            id: uuid::Uuid::new_v4().to_string(),
            name: name.to_string(),
            created_at: now(),
            active: true,
            subject: subject.map(str::to_string),
            summary: None,
            summary_watermark: 0,
        };
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute(
            "UPDATE sessions SET active = 0 WHERE subject IS ?1",
            params![subject],
        )?;
        tx.execute(
            "INSERT INTO sessions (id, name, created_at, active, summary, summary_watermark, subject)
             VALUES (?1, ?2, ?3, 1, NULL, 0, ?4)",
            params![session.id, session.name, session.created_at, subject],
        )?;
        tx.commit()?;
        Ok(session)
    }

    /// look up `id`, or insert it under `subject` without touching the active
    /// flag. None when the id is already someone else's
    pub fn get_or_create_session(
        &self,
        id: &str,
        name: &str,
        subject: Option<&str>,
    ) -> Result<Option<Session>> {
        if let Some(session) = self.session_row(id)? {
            if session.subject.as_deref() != subject {
                return Ok(None);
            }
            return Ok(Some(session));
        }
        let session = Session {
            id: id.to_string(),
            name: name.to_string(),
            created_at: now(),
            active: false,
            subject: subject.map(str::to_string),
            summary: None,
            summary_watermark: 0,
        };
        self.conn().execute(
            "INSERT INTO sessions (id, name, created_at, active, summary, summary_watermark, subject)
             VALUES (?1, ?2, ?3, 0, NULL, 0, ?4)",
            params![session.id, session.name, session.created_at, subject],
        )?;
        Ok(Some(session))
    }

    pub fn activate_session(&self, id: &str, subject: Option<&str>) -> Result<Option<Session>> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let updated = tx.execute(
            "UPDATE sessions SET active = 1 WHERE id = ?1 AND subject IS ?2",
            params![id, subject],
        )?;
        if updated == 0 {
            return Ok(None);
        }
        tx.execute(
            "UPDATE sessions SET active = 0 WHERE id != ?1 AND subject IS ?2",
            params![id, subject],
        )?;
        tx.commit()?;
        drop(conn);
        self.get_session(id, subject)
    }

    pub fn rename_session(
        &self,
        id: &str,
        name: &str,
        subject: Option<&str>,
    ) -> Result<Option<Session>> {
        let updated = self.conn().execute(
            "UPDATE sessions SET name = ?2 WHERE id = ?1 AND subject IS ?3",
            params![id, name, subject],
        )?;
        if updated == 0 {
            return Ok(None);
        }
        self.get_session(id, subject)
    }

    pub fn delete_session(&self, id: &str, subject: Option<&str>) -> Result<bool> {
        let deleted = self.conn().execute(
            "DELETE FROM sessions WHERE id = ?1 AND subject IS ?2",
            params![id, subject],
        )?;
        Ok(deleted > 0)
    }

    pub fn delete_sessions_idle_since(&self, cutoff: OffsetDateTime) -> Result<usize> {
        let deleted = self.conn().execute(
            "DELETE FROM sessions WHERE COALESCE(
                (SELECT messages.created_at FROM messages
                 WHERE messages.session_id = sessions.id
                 ORDER BY messages.id DESC LIMIT 1),
                sessions.created_at
             ) < ?1",
            params![cutoff.format(&Rfc3339)?],
        )?;
        Ok(deleted)
    }

    pub fn append_message(&self, session_id: &str, msg: &NewMessage) -> Result<i64> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, name, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                session_id,
                msg.role,
                msg.content,
                msg.tool_calls,
                msg.tool_call_id,
                msg.name,
                now()
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// history after the summary watermark, oldest first
    pub fn messages_after(&self, session_id: &str, watermark: i64) -> Result<Vec<StoredMessage>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, role, content, tool_calls, tool_call_id, name FROM (
                SELECT id, role, content, tool_calls, tool_call_id, name
                FROM messages WHERE session_id = ?1 AND id > ?2 ORDER BY id DESC LIMIT ?3
             ) ORDER BY id",
        )?;
        let rows = stmt
            .query_map(
                params![session_id, watermark, MAX_LOADED_HISTORY_MESSAGES as i64],
                |row| {
                    Ok(StoredMessage {
                        id: row.get(0)?,
                        role: row.get(1)?,
                        content: row.get(2)?,
                        tool_calls: row.get(3)?,
                        tool_call_id: row.get(4)?,
                        name: row.get(5)?,
                    })
                },
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn set_summary(&self, session_id: &str, summary: &str, watermark: i64) -> Result<()> {
        self.conn().execute(
            "UPDATE sessions SET summary = ?2, summary_watermark = ?3 WHERE id = ?1",
            params![session_id, summary, watermark],
        )?;
        Ok(())
    }

    pub fn get_config(&self, key: &str) -> Result<Option<String>> {
        let value = self
            .conn()
            .query_row(
                "SELECT value FROM config WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()?;
        Ok(value)
    }

    pub fn set_config(&self, key: &str, value: &str) -> Result<()> {
        self.conn().execute(
            "INSERT INTO config (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn month_spend(&self, month: &str) -> Result<f64> {
        let usd = self
            .conn()
            .query_row(
                "SELECT usd FROM model_spend WHERE month = ?1",
                params![month],
                |row| row.get(0),
            )
            .optional()?;
        Ok(usd.unwrap_or(0.0))
    }

    pub fn add_spend(&self, month: &str, usd: f64) -> Result<()> {
        self.conn().execute(
            "INSERT INTO model_spend (month, usd) VALUES (?1, ?2)
             ON CONFLICT(month) DO UPDATE SET usd = usd + excluded.usd",
            params![month, usd],
        )?;
        Ok(())
    }

    pub fn model_choice(&self, subject: &str) -> Result<Option<String>> {
        let profile = self
            .conn()
            .query_row(
                "SELECT profile FROM model_choices WHERE subject = ?1",
                params![subject],
                |row| row.get(0),
            )
            .optional()?;
        Ok(profile)
    }

    pub fn set_model_choice(&self, subject: &str, profile: &str) -> Result<()> {
        self.conn().execute(
            "INSERT INTO model_choices (subject, profile) VALUES (?1, ?2)
             ON CONFLICT(subject) DO UPDATE SET profile = excluded.profile",
            params![subject, profile],
        )?;
        Ok(())
    }

    // one lock across the read and the bump, else two runs take the last slot
    pub fn count_run(&self, subject: &str, day: &str, runs_per_day: u64) -> Result<bool> {
        let conn = self.conn();
        let runs: i64 = conn
            .query_row(
                "SELECT runs FROM daily_usage WHERE subject = ?1 AND day = ?2",
                params![subject, day],
                |row| row.get(0),
            )
            .optional()?
            .unwrap_or(0);
        if runs as u64 >= runs_per_day {
            return Ok(false);
        }
        conn.execute(
            "INSERT INTO daily_usage (subject, day, runs) VALUES (?1, ?2, 1)
             ON CONFLICT(subject, day) DO UPDATE SET runs = runs + 1",
            params![subject, day],
        )?;
        Ok(true)
    }

    pub fn day_tokens(&self, subject: &str, day: &str) -> Result<i64> {
        let tokens = self
            .conn()
            .query_row(
                "SELECT tokens FROM daily_usage WHERE subject = ?1 AND day = ?2",
                params![subject, day],
                |row| row.get(0),
            )
            .optional()?;
        Ok(tokens.unwrap_or(0))
    }

    pub fn month_tokens(&self, subject: &str, month: &str) -> Result<i64> {
        let tokens = self.conn().query_row(
            "SELECT COALESCE(SUM(tokens), 0) FROM daily_usage
             WHERE subject = ?1 AND day LIKE ?2 || '-%'",
            params![subject, month],
            |row| row.get(0),
        )?;
        Ok(tokens)
    }

    pub fn add_tokens(&self, subject: &str, day: &str, tokens: i64) -> Result<()> {
        self.conn().execute(
            "INSERT INTO daily_usage (subject, day, tokens) VALUES (?1, ?2, ?3)
             ON CONFLICT(subject, day) DO UPDATE SET tokens = tokens + excluded.tokens",
            params![subject, day, tokens],
        )?;
        Ok(())
    }

    pub fn add_memory(&self, session_id: &str, content: &str) -> Result<i64> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO memories (session_id, content, created_at) VALUES (?1, ?2, ?3)",
            params![session_id, content, now()],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// oldest first, capped so injected context stays bounded
    pub fn list_memories(&self, session_id: &str, limit: usize) -> Result<Vec<Memory>> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, content, created_at FROM memories
             WHERE session_id = ?1
             ORDER BY id DESC LIMIT ?2",
        )?;
        let mut memories = stmt
            .query_map(params![session_id, limit as i64], |row| {
                Ok(Memory {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    created_at: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        memories.reverse();
        Ok(memories)
    }

    pub fn delete_memories_matching(&self, session_id: &str, needle: &str) -> Result<usize> {
        let deleted = self.conn().execute(
            "DELETE FROM memories WHERE session_id = ?1 AND content LIKE '%' || ?2 || '%'",
            params![session_id, needle],
        )?;
        Ok(deleted)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Memory {
    pub id: i64,
    pub content: String,
    pub created_at: String,
}

fn has_column(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    // a pragma argument cannot be bound, and both tables are named in this file
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn migrate_sessions(conn: &Connection) -> Result<()> {
    // rows from before sessions had an owner keep a NULL subject, which no
    // authenticated caller matches
    if !has_column(conn, "sessions", "subject")? {
        conn.execute_batch("ALTER TABLE sessions ADD COLUMN subject TEXT;")?;
    }
    Ok(())
}

fn migrate_memories(conn: &Connection) -> Result<()> {
    // old memories had no session and leaked across users; drop them
    if !has_column(conn, "memories", "session_id")? {
        conn.execute_batch("DROP TABLE IF EXISTS memories;")?;
    }
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS memories_session_idx ON memories(session_id, id);",
    )?;
    Ok(())
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    Ok(Session {
        id: row.get(0)?,
        name: row.get(1)?,
        created_at: row.get(2)?,
        active: row.get::<_, i64>(3)? != 0,
        summary: row.get(4)?,
        summary_watermark: row.get::<_, Option<i64>>(5)?.unwrap_or(0),
        subject: row.get(6)?,
    })
}

#[cfg(test)]
pub mod testing {
    use super::{Db, OffsetDateTime, Rfc3339, params};
    use std::path::PathBuf;

    /// temp sqlite file removed when the test ends
    pub struct TempDb {
        pub db: Db,
        path: PathBuf,
    }

    impl TempDb {
        pub fn new() -> Self {
            let path = std::env::temp_dir()
                .join("sibyl-tests")
                .join(format!("{}.db", uuid::Uuid::new_v4()));
            let db = Db::open(&path).expect("opening temp db");
            Self { db, path }
        }

        pub fn date_session(&self, session_id: &str, at: OffsetDateTime) {
            let dated = self.db.conn().execute(
                "UPDATE sessions SET created_at = ?2 WHERE id = ?1",
                params![session_id, at.format(&Rfc3339).unwrap()],
            );
            assert_eq!(dated.unwrap(), 1);
        }

        pub fn date_messages(&self, session_id: &str, at: OffsetDateTime) {
            let dated = self.db.conn().execute(
                "UPDATE messages SET created_at = ?2 WHERE session_id = ?1",
                params![session_id, at.format(&Rfc3339).unwrap()],
            );
            assert!(dated.unwrap() > 0);
        }

        /// opens the same file again, standing in for a restart
        pub fn reopen(&self) -> Db {
            Db::open(&self.path).expect("reopening temp db")
        }
    }

    impl Drop for TempDb {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::TempDb;
    use super::*;

    #[test]
    fn create_activates_and_deactivates_others() {
        let temp = TempDb::new();
        let first = temp.db.create_session("first", None).unwrap();
        let second = temp.db.create_session("second", None).unwrap();

        let active = temp.db.active_session(None).unwrap().unwrap();
        assert_eq!(active.id, second.id);
        assert!(
            !temp
                .db
                .get_session(&first.id, None)
                .unwrap()
                .unwrap()
                .active
        );

        let activated = temp.db.activate_session(&first.id, None).unwrap().unwrap();
        assert!(activated.active);
        assert_eq!(temp.db.active_session(None).unwrap().unwrap().id, first.id);
        assert!(temp.db.activate_session("missing", None).unwrap().is_none());
    }

    #[test]
    fn get_or_create_does_not_steal_active() {
        let temp = TempDb::new();
        let first = temp.db.create_session("first", None).unwrap();
        let other = temp
            .db
            .get_or_create_session("thread-a", "tab", None)
            .unwrap()
            .unwrap();
        assert_eq!(other.id, "thread-a");
        assert!(!other.active);
        assert_eq!(temp.db.active_session(None).unwrap().unwrap().id, first.id);
        let again = temp
            .db
            .get_or_create_session("thread-a", "ignored", None)
            .unwrap()
            .unwrap();
        assert_eq!(again.id, other.id);
        assert_eq!(again.name, "tab");
    }

    #[test]
    fn list_is_newest_first_and_rename_sticks() {
        let temp = TempDb::new();
        let first = temp.db.create_session("first", None).unwrap();
        let second = temp.db.create_session("second", None).unwrap();

        let listed = temp.db.list_sessions(None).unwrap();
        assert_eq!(
            listed.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            vec![second.id.as_str(), first.id.as_str()]
        );

        temp.db.rename_session(&first.id, "renamed", None).unwrap();
        assert_eq!(
            temp.db.get_session(&first.id, None).unwrap().unwrap().name,
            "renamed"
        );
        assert!(
            temp.db
                .rename_session("missing", "x", None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn delete_removes_session_and_its_messages() {
        let temp = TempDb::new();
        let session = temp.db.create_session("gone", None).unwrap();
        temp.db
            .append_message(&session.id, &NewMessage::user("hello"))
            .unwrap();
        temp.db
            .add_memory(&session.id, "a fact that should go with the session")
            .unwrap();

        assert!(temp.db.delete_session(&session.id, None).unwrap());
        assert!(temp.db.get_session(&session.id, None).unwrap().is_none());
        assert!(temp.db.messages_after(&session.id, 0).unwrap().is_empty());
        assert!(temp.db.list_memories(&session.id, 50).unwrap().is_empty());
        assert!(!temp.db.delete_session(&session.id, None).unwrap());
    }

    #[test]
    fn each_subject_has_its_own_active_session() {
        let temp = TempDb::new();
        let mine = temp.db.create_session("mine", Some("alice")).unwrap();
        let theirs = temp.db.create_session("theirs", Some("bob")).unwrap();

        assert_eq!(
            temp.db.active_session(Some("alice")).unwrap().unwrap().id,
            mine.id
        );
        assert_eq!(
            temp.db.active_session(Some("bob")).unwrap().unwrap().id,
            theirs.id
        );
        assert!(temp.db.active_session(None).unwrap().is_none());

        let second = temp.db.create_session("second", Some("alice")).unwrap();
        assert_eq!(
            temp.db.active_session(Some("alice")).unwrap().unwrap().id,
            second.id
        );
        // bob's stays where it was: creating is not a process-wide switch
        assert_eq!(
            temp.db.active_session(Some("bob")).unwrap().unwrap().id,
            theirs.id
        );

        temp.db.activate_session(&mine.id, Some("alice")).unwrap();
        assert_eq!(
            temp.db.active_session(Some("bob")).unwrap().unwrap().id,
            theirs.id
        );
    }

    #[test]
    fn a_foreign_subject_sees_nothing_and_changes_nothing() {
        let temp = TempDb::new();
        let mine = temp.db.create_session("mine", Some("alice")).unwrap();
        temp.db.create_session("theirs", Some("bob")).unwrap();

        let listed = temp.db.list_sessions(Some("bob")).unwrap();
        assert_eq!(
            listed.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["theirs"]
        );
        assert!(temp.db.list_sessions(None).unwrap().is_empty());

        assert!(
            temp.db
                .get_session(&mine.id, Some("bob"))
                .unwrap()
                .is_none()
        );
        assert!(
            temp.db
                .activate_session(&mine.id, Some("bob"))
                .unwrap()
                .is_none()
        );
        assert!(
            temp.db
                .rename_session(&mine.id, "stolen", Some("bob"))
                .unwrap()
                .is_none()
        );
        assert!(!temp.db.delete_session(&mine.id, Some("bob")).unwrap());
        assert!(
            temp.db
                .get_or_create_session(&mine.id, "stolen", Some("bob"))
                .unwrap()
                .is_none()
        );

        let untouched = temp
            .db
            .get_session(&mine.id, Some("alice"))
            .unwrap()
            .unwrap();
        assert_eq!(untouched.name, "mine");
        assert!(untouched.active);
    }

    /// sessions written before the column exists keep a NULL subject, which no
    /// authenticated caller matches
    #[test]
    fn a_session_from_before_the_column_has_no_owner() {
        let path = std::env::temp_dir()
            .join("sibyl-tests")
            .join(format!("{}.db", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE sessions (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0,
                    summary TEXT,
                    summary_watermark INTEGER
                );
                INSERT INTO sessions (id, name, created_at, active, summary, summary_watermark)
                VALUES ('old', 'before owners', '2020-01-01T00:00:00Z', 1, NULL, 0);",
            )
            .unwrap();
        }

        let db = Db::open(&path).unwrap();
        assert!(db.get_session("old", Some("alice")).unwrap().is_none());
        assert!(db.list_sessions(Some("alice")).unwrap().is_empty());
        assert_eq!(
            db.get_session("old", None).unwrap().unwrap().name,
            "before owners"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn messages_append_in_order_and_respect_the_watermark() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        temp.db
            .append_message(&session.id, &NewMessage::user("one"))
            .unwrap();
        let second = temp
            .db
            .append_message(
                &session.id,
                &NewMessage::assistant(Some("two".into()), None),
            )
            .unwrap();
        temp.db
            .append_message(
                &session.id,
                &NewMessage::tool("call-1".into(), "search".into(), "three".into()),
            )
            .unwrap();

        let all = temp.db.messages_after(&session.id, 0).unwrap();
        assert_eq!(
            all.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
            vec!["user", "assistant", "tool"]
        );
        assert_eq!(all[2].tool_call_id.as_deref(), Some("call-1"));

        let after = temp.db.messages_after(&session.id, second).unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].content.as_deref(), Some("three"));
    }

    #[test]
    fn config_survives_a_restart() {
        let temp = TempDb::new();
        assert_eq!(temp.db.get_config("active_model").unwrap(), None);

        temp.db.set_config("active_model", "local").unwrap();
        temp.db.set_config("active_model", "cloud").unwrap();

        let restarted = temp.reopen();
        assert_eq!(
            restarted.get_config("active_model").unwrap().as_deref(),
            Some("cloud")
        );
        assert_eq!(restarted.get_config("missing").unwrap(), None);
    }

    #[test]
    fn summary_round_trips() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        temp.db.set_summary(&session.id, "earlier work", 7).unwrap();

        let stored = temp.db.get_session(&session.id, None).unwrap().unwrap();
        assert_eq!(stored.summary.as_deref(), Some("earlier work"));
        assert_eq!(stored.summary_watermark, 7);
    }

    #[test]
    fn memories_are_scoped_to_a_session() {
        let temp = TempDb::new();
        let a = temp.db.create_session("a", None).unwrap();
        let b = temp.db.create_session("b", None).unwrap();
        temp.db.add_memory(&a.id, "lisbon").unwrap();
        temp.db.add_memory(&b.id, "porto").unwrap();

        let from_a = temp.db.list_memories(&a.id, 50).unwrap();
        assert_eq!(
            from_a
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["lisbon"]
        );
        let from_b = temp.db.list_memories(&b.id, 50).unwrap();
        assert_eq!(
            from_b
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["porto"]
        );

        assert_eq!(
            temp.db.delete_memories_matching(&a.id, "lisbon").unwrap(),
            1
        );
        assert!(temp.db.list_memories(&a.id, 50).unwrap().is_empty());
        assert_eq!(temp.db.list_memories(&b.id, 50).unwrap().len(), 1);
    }

    #[test]
    fn old_global_memories_are_dropped_on_open() {
        let path = std::env::temp_dir()
            .join("sibyl-tests")
            .join(format!("{}.db", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                INSERT INTO memories (content, created_at)
                VALUES ('leaked secret', '2020-01-01T00:00:00Z');",
            )
            .unwrap();
        }

        let db = Db::open(&path).unwrap();
        let session = db.create_session("chat", None).unwrap();
        assert!(db.list_memories(&session.id, 50).unwrap().is_empty());
        db.add_memory(&session.id, "stays in this session").unwrap();
        assert_eq!(
            db.list_memories(&session.id, 50).unwrap()[0].content,
            "stays in this session"
        );
        let _ = std::fs::remove_file(&path);
    }
}
