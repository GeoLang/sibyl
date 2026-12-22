use std::path::Path;
use std::process::Command;

use rusqlite::Connection;

fn start_and_exit(database: &Path) {
    let output = Command::new(env!("CARGO_BIN_EXE_sibyl"))
        .env_remove("PLATFORM_JWT_SECRET")
        .env("SIBYL_ALLOW_UNAUTHENTICATED", "1")
        .env("SIBYL_DB_PATH", database)
        // sibyl exits on this value after it has opened the database
        .env("SIBYL_TOOL_TIMEOUT_SECS", "not-a-number")
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("SIBYL_TOOL_TIMEOUT_SECS"), "{stderr}");
}

#[test]
fn starting_deletes_expired_sessions() {
    let directory = std::env::temp_dir().join(format!("sibyl-retention-{}", uuid::Uuid::new_v4()));
    let database = directory.join("sibyl.db");
    start_and_exit(&database);
    let connection = Connection::open(&database).unwrap();
    connection
        .execute_batch(
            "INSERT INTO sessions (id, name, created_at, active) VALUES
                ('expired', 'a', '2020-01-01T00:00:00Z', 1),
                ('current', 'b', '9999-01-01T00:00:00Z', 0);",
        )
        .unwrap();

    start_and_exit(&database);

    let left: String = connection
        .query_row("SELECT group_concat(id) FROM sessions", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(left, "current");
    std::fs::remove_dir_all(&directory).unwrap();
}
