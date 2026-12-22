use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc};
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;

use crate::AppState;
use crate::daily_limits::UserTokens;
use crate::db::{Db, MAX_LOADED_HISTORY_MESSAGES, NewMessage, StoredMessage};
use crate::llm::{CUT_REPLY_NOTICE, ChatMessage, Client, ToolCall, Turn, estimated_tokens};
use crate::sessions::{ApiError, ensure_message_fits};
use crate::tools::UserToken;

pub const DEFAULT_MAX_MODEL_CALLS: usize = 30;
pub const DEFAULT_RUN_BUDGET_SECS: u64 = 900;
pub const SUMMARIZE_THRESHOLD_TOKENS: usize = 100_000;
pub const KEEP_RECENT_MESSAGES: usize = 20;
pub const MAX_TOOL_OUTPUT_CHARS: usize = 20_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event {
    Text {
        content: String,
    },
    ToolCall {
        name: String,
        /// raw json string of the arguments as the model sent them
        args: String,
    },
    ToolReturn {
        name: String,
        content: String,
    },
    Error {
        message: String,
    },
    Done,
}

#[derive(Clone)]
pub struct EventSink(mpsc::Sender<Result<String, Infallible>>);

impl EventSink {
    pub fn new(tx: mpsc::Sender<Result<String, Infallible>>) -> Self {
        Self(tx)
    }

    pub async fn send(&self, event: Event) {
        let mut line = serde_json::to_string(&event).expect("event serialization");
        line.push('\n');
        let _ = self.0.send(Ok(line)).await;
    }

    /// true once the client stopped reading, which drops the receiving half
    pub fn disconnected(&self) -> bool {
        self.0.is_closed()
    }

    async fn fail(&self, message: impl std::fmt::Display) {
        // alternate display so anyhow prints the whole context chain
        self.send(Event::Error {
            message: format!("{message:#}"),
        })
        .await;
        self.send(Event::Done).await;
    }
}

#[derive(Debug, Deserialize)]
pub struct RunRequest {
    pub system_prompt: String,
    pub message: String,
    /// bearer token of the person asking. it names the session owner and is
    /// forwarded to every tool call of this run. With `PLATFORM_JWT_SECRET` set
    /// a run without it is refused, and without the secret it is optional and
    /// the tools call services anonymously.
    #[serde(default)]
    pub user_token: Option<UserToken>,
    /// AG-UI thread, used as the session id. absent falls back to the caller's
    /// own active session.
    #[serde(default)]
    pub thread_id: Option<String>,
    /// the agora document the asker is looking at, sent as `X-Agora-Document`
    /// on every tool call of this run so a tool can read that map's state.
    #[serde(default)]
    pub document: Option<String>,
    /// the exact model profile id this run uses, as `GET /models` lists them.
    /// absent uses the caller's profile, and a pinned one never changes it.
    #[serde(default)]
    pub profile: Option<String>,
    /// tools this run is not offered: geolang names the ones a viewer action
    /// in the run's catalogue replaces
    #[serde(default)]
    pub without_tools: Vec<String>,
}

/// per-run ceilings, both operator-tunable. the wall clock one exists because a
/// slow local model can burn a long time without ever reaching the call cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunLimits {
    pub max_model_calls: usize,
    pub budget: Duration,
}

impl Default for RunLimits {
    fn default() -> Self {
        Self {
            max_model_calls: DEFAULT_MAX_MODEL_CALLS,
            budget: Duration::from_secs(DEFAULT_RUN_BUDGET_SECS),
        }
    }
}

/// which ceiling a run hit, so the error event can say which one
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Exhausted {
    Calls(usize),
    Time(u64),
}

impl std::fmt::Display for Exhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Exhausted::Calls(calls) => write!(f, "run exceeded {calls} model calls"),
            Exhausted::Time(secs) => write!(f, "run exceeded its {secs}s time budget"),
        }
    }
}

impl RunLimits {
    /// checked between model calls, never mid-call
    pub fn exhausted(&self, calls: usize, elapsed: Duration) -> Option<Exhausted> {
        if calls >= self.max_model_calls {
            Some(Exhausted::Calls(self.max_model_calls))
        } else if elapsed >= self.budget {
            Some(Exhausted::Time(self.budget.as_secs()))
        } else {
            None
        }
    }
}

pub fn truncate_tool_output(output: &str) -> String {
    if output.chars().count() <= MAX_TOOL_OUTPUT_CHARS {
        return output.to_string();
    }
    let mut truncated: String = output.chars().take(MAX_TOOL_OUTPUT_CHARS).collect();
    truncated.push_str("\n[truncated]");
    truncated
}

/// a model that repeats the same failing tool call verbatim has stopped
/// adapting (grok once burned a whole run on 30 identical emit_ui_spec
/// errors) or repeats a call that already did its job, so the run aborts after
/// this many calls in a row with the same arguments and the same result
pub const MAX_IDENTICAL_CALLS: usize = 3;

#[derive(Default)]
pub struct RepeatGuard {
    last: Option<(String, String, String)>,
    repeats: usize,
}

impl RepeatGuard {
    /// records one tool result; true when the same call just returned the same
    /// thing MAX_IDENTICAL_CALLS times in a row
    fn tripped(&mut self, name: &str, args: &str, result: &str) -> bool {
        let same = self
            .last
            .as_ref()
            .is_some_and(|(n, a, r)| n == name && a == args && r == result);
        if same {
            self.repeats += 1;
        } else {
            self.last = Some((name.to_string(), args.to_string(), result.to_string()));
            self.repeats = 1;
        }
        self.repeats >= MAX_IDENTICAL_CALLS
    }
}

const INTERRUPTED_TOOL_RESULT: &str = "ERROR: this call was interrupted before it returned.";

fn answer_every_tool_call(history: Vec<StoredMessage>) -> Vec<StoredMessage> {
    let mut answered = Vec::with_capacity(history.len());
    let mut remaining = history.into_iter().peekable();
    while let Some(message) = remaining.next() {
        // openai refuses a tool result with no assistant message that called it
        if message.role == "tool" {
            continue;
        }
        let calls = stored_tool_calls(&message).unwrap_or_default();
        let assistant_id = message.id;
        answered.push(message);
        if calls.is_empty() {
            continue;
        }
        let mut results = Vec::new();
        let mut notes = Vec::new();
        while let Some(next) = remaining.next_if(|next| next.role != "assistant") {
            if next.role == "tool" {
                results.push(next);
            } else {
                notes.push(next);
            }
        }
        for call in calls {
            let result = results
                .iter()
                .position(|result| result.tool_call_id.as_deref() == Some(call.id.as_str()))
                .map(|position| results.remove(position));
            answered.push(result.unwrap_or_else(|| StoredMessage {
                id: assistant_id,
                role: "tool".into(),
                content: Some(INTERRUPTED_TOOL_RESULT.into()),
                tool_calls: None,
                tool_call_id: Some(call.id),
                name: Some(call.function.name),
            }));
        }
        answered.extend(notes);
    }
    answered
}

fn stored_tool_calls(stored: &StoredMessage) -> Option<Vec<ToolCall>> {
    stored
        .tool_calls
        .as_deref()
        .and_then(|raw| serde_json::from_str::<Vec<ToolCall>>(raw).ok())
        .filter(|calls| !calls.is_empty())
}

fn to_chat_message(stored: &StoredMessage) -> ChatMessage {
    let tool_calls = stored_tool_calls(stored);
    ChatMessage {
        role: stored.role.clone(),
        content: stored.content.clone(),
        tool_calls,
        tool_call_id: stored.tool_call_id.clone(),
        name: stored.name.clone(),
    }
}

fn build_request(
    system_prompt: &str,
    memories: Option<&str>,
    summary: Option<&str>,
    history: &[StoredMessage],
) -> Vec<ChatMessage> {
    // everything rides in ONE system message: qwen's chat template raises
    // "System message must be at the beginning" for any later system message
    let mut system = system_prompt.to_string();
    if let Some(memories) = memories {
        system.push_str("\n\n");
        system.push_str(memories);
    }
    if let Some(summary) = summary.filter(|s| !s.trim().is_empty()) {
        system.push_str(&format!("\n\nPrevious conversation summary: {summary}"));
    }
    let mut messages = vec![ChatMessage::system(system)];
    messages.extend(history.iter().map(to_chat_message));
    messages
}

/// index of the first message to keep verbatim, never leaving a tool result
/// without the assistant message that requested it
fn keep_boundary(history: &[StoredMessage]) -> usize {
    let mut split = history.len().saturating_sub(KEEP_RECENT_MESSAGES);
    while split < history.len() && history[split].role == "tool" {
        split += 1;
    }
    split
}

/// renders older messages as plain text for the summarizer
pub fn flatten_for_summary(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(&msg.role);
        out.push_str(": ");
        if let Some(content) = &msg.content {
            out.push_str(content);
        }
        if let Some(calls) = &msg.tool_calls {
            for call in calls {
                out.push_str(&format!(
                    "\n[tool call] {}({})",
                    call.function.name, call.function.arguments
                ));
            }
        }
        out.push('\n');
    }
    out
}

/// builds the request message list, summarizing older history when it gets too big.
/// the summarizer is injected so the loop and the tests share this code path.
pub async fn assemble<F, Fut>(
    db: &Db,
    session_id: &str,
    system_prompt: &str,
    summarize: F,
) -> Result<Vec<ChatMessage>>
where
    F: FnOnce(Vec<ChatMessage>) -> Fut,
    Fut: Future<Output = Result<String>>,
{
    let session = db
        .session_row(session_id)?
        .context("session disappeared mid run")?;
    let stored = db.messages_after(session_id, session.summary_watermark)?;
    let window_full = stored.len() >= MAX_LOADED_HISTORY_MESSAGES;
    let history = answer_every_tool_call(stored);
    let memories = crate::memory::context_block(db, session_id);
    let memories = memories.as_deref();
    let messages = build_request(
        system_prompt,
        memories,
        session.summary.as_deref(),
        &history,
    );

    if !window_full && estimated_tokens(&messages) <= SUMMARIZE_THRESHOLD_TOKENS {
        return Ok(messages);
    }
    let split = keep_boundary(&history);
    if split == 0 {
        return Ok(messages);
    }
    let (older, keep) = history.split_at(split);
    let older_chat: Vec<ChatMessage> = older.iter().map(to_chat_message).collect();

    match summarize(older_chat).await {
        Ok(fresh) => {
            let merged = match session.summary.as_deref() {
                Some(previous) if !previous.trim().is_empty() => format!("{previous}\n{fresh}"),
                _ => fresh,
            };
            let first_kept = keep.iter().map(|message| message.id).min();
            let last_older = older.iter().map(|message| message.id).max();
            let watermark = first_kept
                .map(|id| id - 1)
                .or(last_older)
                .unwrap_or(session.summary_watermark);
            db.set_summary(session_id, &merged, watermark)?;
            Ok(build_request(system_prompt, memories, Some(&merged), keep))
        }
        Err(err) => {
            // summarizing failed, drop the oldest messages for this request only
            warn!("summarization failed, dropping oldest messages: {err}");
            Ok(build_request(
                system_prompt,
                memories,
                session.summary.as_deref(),
                keep,
            ))
        }
    }
}

/// emits the events for one model response and persists it. the tool executor is
/// injected so the event sequence can be tested without http. returns true when
/// the model asked for tools and the loop should continue.
pub async fn execute_turn<F, Fut>(
    db: &Db,
    session_id: &str,
    turn: &Turn,
    execute: F,
    sink: &EventSink,
    guard: &mut RepeatGuard,
) -> Result<bool>
where
    F: Fn(String, String) -> Fut,
    Fut: Future<Output = String>,
{
    if let Some(text) = &turn.text {
        sink.send(Event::Text {
            content: text.clone(),
        })
        .await;
    }
    let tool_calls_json = if turn.tool_calls.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&turn.tool_calls)?)
    };
    if turn.text.is_some() || tool_calls_json.is_some() {
        db.append_message(
            session_id,
            &NewMessage::assistant(turn.text.clone(), tool_calls_json),
        )?;
    }

    for call in &turn.tool_calls {
        sink.send(Event::ToolCall {
            name: call.function.name.clone(),
            args: call.function.arguments.clone(),
        })
        .await;
        let result = execute(call.function.name.clone(), call.function.arguments.clone()).await;
        sink.send(Event::ToolReturn {
            name: call.function.name.clone(),
            content: result.clone(),
        })
        .await;
        let result = truncate_tool_output(&result);
        db.append_message(
            session_id,
            &NewMessage::tool(call.id.clone(), call.function.name.clone(), result.clone()),
        )?;
        if guard.tripped(&call.function.name, &call.function.arguments, &result) {
            anyhow::bail!(
                "tool '{}' was called {MAX_IDENTICAL_CALLS} times in a row with identical \
                 arguments and the same result; aborting the run instead of burning the \
                 rest of the budget",
                call.function.name
            );
        }
    }
    Ok(!turn.tool_calls.is_empty())
}

/// the manifest less the tools the request leaves out
fn without(tools: Vec<Value>, left_out: &[String]) -> Vec<Value> {
    tools
        .into_iter()
        .filter(|tool| {
            let name = tool["function"]["name"].as_str().unwrap_or_default();
            !left_out.iter().any(|hidden| hidden == name)
        })
        .collect()
}

/// the names the model was actually offered, so salvage can refuse anything else
fn tool_names(tools: &[Value]) -> HashSet<&str> {
    tools
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect()
}

const SUMMARY_INSTRUCTION: &str = "Summarize the conversation below into a compact briefing. \
Preserve dataset names, file paths, key results, and open threads. Keep it factual, no preamble.";

async fn summarize_with_model(
    client: &Client,
    older: Vec<ChatMessage>,
    user_tokens: Option<&UserTokens>,
    run_deadline: tokio::time::Instant,
) -> Result<String> {
    let messages = vec![
        ChatMessage::system(SUMMARY_INSTRUCTION),
        ChatMessage::user(flatten_for_summary(&older)),
    ];
    let turn = client
        .chat(&messages, &[], user_tokens, run_deadline)
        .await?;
    turn.text
        .filter(|text| text != CUT_REPLY_NOTICE)
        .context("summarizer returned no text")
}

/// everything one run needs that is not a call out to the model or a tool
struct Cycle<'a> {
    db: &'a Db,
    session_id: &'a str,
    system_prompt: &'a str,
    limits: RunLimits,
    names: &'a HashSet<&'a str>,
    sink: &'a EventSink,
}

impl Cycle<'_> {
    /// leaves the failure in the session so the next turn reads this request as closed
    async fn abort(&self, err: impl std::fmt::Display) {
        let note = format!("I could not finish: {err:#}");
        if let Err(store) = self
            .db
            .append_message(self.session_id, &NewMessage::assistant(Some(note), None))
        {
            warn!("could not record the failed run: {store:#}");
        }
        self.sink.fail(err).await;
    }

    /// the agent loop, with the model and tool calls injected so tests can count
    /// model calls and cut the client off partway through
    async fn drive<M, MFut, S, SFut, E, EFut>(&self, call_model: M, summarize: S, execute: E)
    where
        M: Fn(Vec<ChatMessage>) -> MFut,
        MFut: Future<Output = Result<Turn>>,
        S: Fn(Vec<ChatMessage>) -> SFut,
        SFut: Future<Output = Result<String>>,
        E: Fn(String, String) -> EFut,
        EFut: Future<Output = String>,
    {
        let started = Instant::now();
        let mut calls = 0;
        let mut guard = RepeatGuard::default();

        loop {
            // nobody is reading, so another model call would only burn tokens
            if self.sink.disconnected() {
                warn!("client left, stopping the run after {calls} model calls");
                return;
            }
            if let Some(exhausted) = self.limits.exhausted(calls, started.elapsed()) {
                return self.abort(exhausted).await;
            }
            calls += 1;
            let messages =
                match assemble(self.db, self.session_id, self.system_prompt, &summarize).await {
                    Ok(messages) => messages,
                    Err(err) => return self.abort(err).await,
                };
            let turn = match call_model(messages).await {
                Ok(turn) => turn,
                Err(err) => return self.abort(err).await,
            };
            let turn = crate::salvage::salvage_turn(turn, self.names);
            match execute_turn(
                self.db,
                self.session_id,
                &turn,
                &execute,
                self.sink,
                &mut guard,
            )
            .await
            {
                Ok(true) => continue,
                Ok(false) => return self.sink.send(Event::Done).await,
                Err(err) => return self.abort(err).await,
            }
        }
    }
}

async fn agent_loop(
    state: &AppState,
    session_id: &str,
    req: &RunRequest,
    profile: &str,
    user_tokens: Option<&UserTokens>,
    sink: &EventSink,
) {
    let mut tools = match state.catalog.tools().await {
        Ok(tools) => without(tools, &req.without_tools),
        Err(err) => return sink.fail(err).await,
    };
    tools.extend(crate::memory::tool_defs());
    let tools = Arc::new(tools);
    let names = tool_names(&tools);
    // captured once so a profile switch mid-run cannot swap the client
    let client = match state.models.client_for_run(profile).await {
        Ok(client) => client,
        Err(message) => return sink.fail(message).await,
    };

    let run_deadline = tokio::time::Instant::now() + state.limits.budget;
    let cycle = Cycle {
        db: &state.db,
        session_id,
        system_prompt: &req.system_prompt,
        limits: state.limits,
        names: &names,
        sink,
    };
    cycle
        .drive(
            |messages| {
                let client = client.clone();
                let tools = tools.clone();
                async move {
                    client
                        .chat(&messages, &tools, user_tokens, run_deadline)
                        .await
                }
            },
            |older| {
                let client = client.clone();
                async move { summarize_with_model(&client, older, user_tokens, run_deadline).await }
            },
            |name, args| {
                let catalog = state.catalog.clone();
                let db = state.db.clone();
                let user_token = req.user_token.clone();
                let document = req.document.clone();
                let session_id = session_id.to_string();
                async move {
                    // memory tools are sibyl-native: they live in sibyl's db,
                    // not the geolang executor
                    if let Some(result) = crate::memory::execute(&db, &session_id, &name, &args) {
                        return result;
                    }
                    catalog
                        .execute(&name, &args, user_token.as_ref(), document.as_deref())
                        .await
                }
            },
        )
        .await;
}

/// kills the run task when the response body is dropped. a client disconnect
/// drops the body, and dropping the task drops the in-flight model request, so
/// the server stops generating instead of finishing an answer nobody wants.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct GuardedStream {
    inner: ReceiverStream<Result<String, Infallible>>,
    _guard: AbortOnDrop,
}

impl Stream for GuardedStream {
    type Item = Result<String, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

async fn lock_for_session(
    locks: &Mutex<HashMap<String, Arc<Mutex<()>>>>,
    session_id: &str,
) -> Arc<Mutex<()>> {
    let mut map = locks.lock().await;
    map.entry(session_id.to_string())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

fn resolve_session(
    db: &Db,
    thread_id: Option<&str>,
    subject: Option<&str>,
) -> Result<crate::db::Session> {
    if let Some(id) = thread_id.filter(|s| !s.is_empty()) {
        return db
            .get_or_create_session(id, "Default", subject)?
            .context("session not found");
    }
    match db.active_session(subject)? {
        Some(session) => Ok(session),
        None => db.create_session("Default", subject),
    }
}

pub async fn post_run(State(state): State<AppState>, Json(req): Json<RunRequest>) -> Response {
    let token = req.user_token.as_ref().map(UserToken::as_str);
    let subject = match state.auth.subject(token) {
        Ok(subject) => subject,
        Err(err) => return err.into_response(),
    };
    if let Err(err) = ensure_message_fits(&req.message) {
        return err.into_response();
    }
    let admin = state.auth.require_admin(token).is_ok();
    let choice = match crate::models::stored_choice(&state.db, subject.as_deref()) {
        Ok(choice) => choice,
        Err(err) => return ApiError::from(err).into_response(),
    };
    let profile = match state
        .models
        .profile_for_run(req.profile.as_deref(), choice.as_deref())
    {
        Ok(profile) => profile,
        Err(message) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "error": message }))).into_response();
        }
    };

    let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(64);
    let sink = EventSink::new(tx);

    let task = tokio::spawn(async move {
        // with the gate off there is no subject to limit
        let daily = state.daily_limits.clone().zip(subject.clone());
        if let Some((limits, subject)) = &daily
            && let Err(err) = limits.count_run(subject, admin)
        {
            return sink.fail(err).await;
        }
        let user_tokens = daily.and_then(|(limits, subject)| limits.tokens_for(&subject, admin));
        let session = match resolve_session(&state.db, req.thread_id.as_deref(), subject.as_deref())
        {
            Ok(session) => Some(session),
            Err(err) => {
                sink.fail(err).await;
                None
            }
        };
        let Some(session) = session else { return };
        let _guard = lock_for_session(&state.session_locks, &session.id)
            .await
            .lock_owned()
            .await;
        if let Err(err) = state
            .db
            .append_message(&session.id, &NewMessage::user(req.message.clone()))
        {
            return sink.fail(err).await;
        }
        agent_loop(
            &state,
            &session.id,
            &req,
            &profile,
            user_tokens.as_ref(),
            &sink,
        )
        .await;
    });

    (
        [(header::CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(GuardedStream {
            inner: ReceiverStream::new(rx),
            _guard: AbortOnDrop(task),
        }),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::testing::TempDb;
    use crate::llm::FunctionCall;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// the viewer sends a token, the eval runner and any other headless caller
    /// send the same body without one
    #[test]
    fn the_user_token_is_optional_on_a_run_request() {
        let headless: RunRequest =
            serde_json::from_str(r#"{"system_prompt":"s","message":"m"}"#).unwrap();
        assert!(headless.user_token.is_none());

        let with_token: RunRequest = serde_json::from_str(
            r#"{"system_prompt":"s","message":"m","user_token":"head.payload.sig"}"#,
        )
        .unwrap();
        assert!(with_token.user_token.is_some());
        assert!(with_token.thread_id.is_none());

        let threaded: RunRequest =
            serde_json::from_str(r#"{"system_prompt":"s","message":"m","thread_id":"sess-1"}"#)
                .unwrap();
        assert_eq!(threaded.thread_id.as_deref(), Some("sess-1"));
    }

    /// geolang sends the agent tools its viewer catalogue supersedes
    #[test]
    fn a_run_request_can_leave_tools_out() {
        let all: RunRequest =
            serde_json::from_str(r#"{"system_prompt":"s","message":"m"}"#).unwrap();
        assert!(all.without_tools.is_empty());

        let fewer: RunRequest = serde_json::from_str(
            r#"{"system_prompt":"s","message":"m","without_tools":["terrain_profile"]}"#,
        )
        .unwrap();
        assert_eq!(fewer.without_tools, vec!["terrain_profile".to_string()]);
    }

    #[test]
    fn a_left_out_tool_is_not_offered() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "terrain_profile"}}),
            json!({"type": "function", "function": {"name": "geocode_place"}}),
        ];

        let offered = without(tools, &["terrain_profile".to_string()]);

        assert_eq!(tool_names(&offered), HashSet::from(["geocode_place"]));
    }

    /// only a caller looking at a map sends one
    #[test]
    fn the_document_is_optional_on_a_run_request() {
        let mapless: RunRequest =
            serde_json::from_str(r#"{"system_prompt":"s","message":"m"}"#).unwrap();
        assert!(mapless.document.is_none());

        let bound: RunRequest = serde_json::from_str(
            r#"{"system_prompt":"s","message":"m","document":"3f2504e0-4f89-11d3-9a0c-0305e82c3301"}"#,
        )
        .unwrap();
        assert_eq!(
            bound.document.as_deref(),
            Some("3f2504e0-4f89-11d3-9a0c-0305e82c3301")
        );
    }

    /// a sweep pins the profile so a mid-sweep switch cannot move it
    #[test]
    fn the_profile_is_optional_on_a_run_request() {
        let unpinned: RunRequest =
            serde_json::from_str(r#"{"system_prompt":"s","message":"m"}"#).unwrap();
        assert!(unpinned.profile.is_none());

        let pinned: RunRequest = serde_json::from_str(
            r#"{"system_prompt":"s","message":"m","profile":"local:Qwen3.5-35B-A3B"}"#,
        )
        .unwrap();
        assert_eq!(pinned.profile.as_deref(), Some("local:Qwen3.5-35B-A3B"));
    }

    /// the 401 gate stays in front of the profile check
    #[tokio::test]
    async fn an_unknown_profile_is_400_and_a_missing_bearer_is_still_401() {
        use crate::auth::testing::{SECRET, token_for};
        use axum::http::Request;
        use tower::ServiceExt;

        let temp = TempDb::new();
        let db = std::sync::Arc::new(temp.reopen());
        let state = crate::testing::state(
            db,
            crate::auth::Auth::new(Some(SECRET.into()), false).unwrap(),
        );
        let app = crate::router(state);
        let post = |token: Option<String>| {
            let body = match &token {
                Some(token) => format!(
                    r#"{{"system_prompt":"s","message":"m","user_token":"{token}","profile":"local:nope"}}"#
                ),
                None => r#"{"system_prompt":"s","message":"m","profile":"local:nope"}"#.to_string(),
            };
            app.clone().oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
        };

        let unauth = post(None).await.unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let authed = post(Some(token_for("alice"))).await.unwrap();
        assert_eq!(authed.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(authed.into_body(), 1 << 20)
            .await
            .unwrap();
        let error = serde_json::from_slice::<Value>(&bytes).unwrap()["error"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(error.contains("local:nope"), "{error}");
        assert!(error.contains(crate::models::PROFILE_LIST_HINT), "{error}");
    }

    async fn post_as_alice(state: AppState, profile: Option<&str>) -> (StatusCode, Vec<u8>) {
        post_with_token(state, crate::auth::testing::token_for("alice"), profile).await
    }

    async fn post_with_token(
        state: AppState,
        token: String,
        profile: Option<&str>,
    ) -> (StatusCode, Vec<u8>) {
        use axum::http::Request;
        use tower::ServiceExt;

        let mut body = json!({
            "system_prompt": "s",
            "message": "m",
            "user_token": token,
        });
        if let Some(profile) = profile {
            body["profile"] = profile.into();
        }
        let response = crate::router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        (status, bytes.to_vec())
    }

    fn gated_state(db: Arc<Db>) -> AppState {
        crate::testing::state(
            db,
            crate::auth::Auth::new(Some(crate::auth::testing::SECRET.into()), false).unwrap(),
        )
    }

    #[tokio::test]
    async fn a_run_past_the_daily_run_limit_ends_with_an_error_and_is_not_counted() {
        use crate::daily_limits::testing::{DAY, limits};

        let temp = TempDb::new();
        let db = Arc::new(temp.reopen());
        let mut state = gated_state(db.clone());
        state.daily_limits = Some(limits(db.clone(), Some(1), None));
        assert!(db.count_run("alice", DAY, 1).unwrap());

        let (status, bytes) = post_as_alice(state, None).await;
        assert_eq!(status, StatusCode::OK);
        let events: Vec<Event> = String::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            events,
            vec![
                Event::Error {
                    message: crate::daily_limits::RUNS_USED_MESSAGE.into()
                },
                Event::Done,
            ]
        );
        assert!(
            db.count_run("alice", DAY, 2).unwrap(),
            "the refused run took a slot"
        );
        assert!(db.active_session(Some("alice")).unwrap().is_none());
    }

    #[tokio::test]
    async fn an_oversized_message_is_refused_before_anything_is_stored() {
        use axum::http::Request;
        use tower::ServiceExt;

        let temp = TempDb::new();
        let db = Arc::new(temp.reopen());
        let body = json!({
            "system_prompt": "s",
            "message": "x".repeat(crate::sessions::MAX_USER_MESSAGE_BYTES + 1),
            "user_token": crate::auth::testing::token_for("alice"),
        });
        let response = crate::router(gated_state(db.clone()))
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        let error = serde_json::from_slice::<Value>(&bytes).unwrap()["error"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            error.contains(&crate::sessions::MAX_USER_MESSAGE_BYTES.to_string()),
            "{error}"
        );
        assert!(db.active_session(Some("alice")).unwrap().is_none());
    }

    #[tokio::test]
    async fn an_admin_run_counts_against_the_admin_allowance() {
        use crate::daily_limits::Allowance;
        use crate::daily_limits::testing::{DAY, tiered_limits};

        let temp = TempDb::new();
        let db = Arc::new(temp.reopen());
        let mut state = gated_state(db.clone());
        let one_run = Allowance {
            runs_per_day: Some(1),
            tokens_per_day: None,
        };
        let two_runs = Allowance {
            runs_per_day: Some(2),
            tokens_per_day: None,
        };
        state.daily_limits = Some(tiered_limits(db.clone(), one_run, two_runs));
        assert!(db.count_run("owner", DAY, 1).unwrap());

        let token = crate::auth::testing::admin_token_for("owner");
        let (_, bytes) = post_with_token(state, token, None).await;
        let body = String::from_utf8(bytes).unwrap();
        assert!(
            !body.contains(crate::daily_limits::RUNS_USED_MESSAGE),
            "{body}"
        );
        assert!(
            !db.count_run("owner", DAY, 2).unwrap(),
            "the admin run was not counted"
        );
    }

    #[tokio::test]
    async fn a_locked_deployment_refuses_a_run_pinned_to_another_profile() {
        let temp = TempDb::new();
        let mut state = gated_state(Arc::new(temp.reopen()));
        let providers = crate::models::providers_from_config(crate::models::Config {
            cloud_key: Some("test-key".into()),
            cloud_models: "grok-4, grok-3".into(),
            ..crate::models::Config::default()
        })
        .unwrap();
        let mut models =
            crate::models::Models::new(&reqwest::Client::new(), providers, None, None, false, None);
        models.lock_to("cloud:grok-4").unwrap();
        state.models = Arc::new(models);

        let (status, bytes) = post_as_alice(state, Some("cloud:grok-3")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error = serde_json::from_slice::<Value>(&bytes).unwrap()["error"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(error.contains("cloud:grok-3"), "{error}");
        assert!(error.contains("cloud:grok-4"), "{error}");
    }

    #[tokio::test]
    async fn the_summary_call_counts_against_the_user() {
        use crate::daily_limits::testing::{DAY, limits};

        let temp = TempDb::new();
        let db = Arc::new(temp.reopen());
        db.add_tokens("alice", DAY, 10).unwrap();
        let tokens = limits(db, None, Some(10))
            .tokens_for("alice", false)
            .unwrap();
        let client = Client::new(
            reqwest::Client::new(),
            "http://127.0.0.1:1/v1".into(),
            None,
            "qwen".into(),
            None,
            false,
            None,
        );
        let run_deadline = tokio::time::Instant::now();
        let older = vec![ChatMessage::user("old")];
        let err = summarize_with_model(&client, older, Some(&tokens), run_deadline)
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), crate::daily_limits::TOKENS_USED_MESSAGE);
    }

    #[test]
    fn resolve_session_uses_thread_id_without_touching_active() {
        let temp = TempDb::new();
        let active = temp.db.create_session("active", None).unwrap();
        let resolved = resolve_session(&temp.db, Some("tab-a"), None).unwrap();
        assert_eq!(resolved.id, "tab-a");
        assert_eq!(temp.db.active_session(None).unwrap().unwrap().id, active.id);
        assert_eq!(resolve_session(&temp.db, None, None).unwrap().id, active.id);
    }

    #[test]
    fn a_run_after_its_session_expired_starts_with_no_history() {
        let temp = TempDb::new();
        let old = temp.db.create_session("old", Some("alice")).unwrap();
        let now = time::OffsetDateTime::now_utc();
        temp.date_session(&old.id, now - time::Duration::days(91));
        crate::sessions::delete_expired(&temp.db, now).unwrap();

        let unnamed = resolve_session(&temp.db, None, Some("alice")).unwrap();
        assert_ne!(unnamed.id, old.id);
        assert!(unnamed.active);

        let named = resolve_session(&temp.db, Some(&old.id), Some("alice")).unwrap();
        assert_eq!(named.id, old.id);
        assert_eq!(named.subject.as_deref(), Some("alice"));
        assert!(temp.db.messages_after(&named.id, 0).unwrap().is_empty());
    }

    #[test]
    fn a_run_cannot_name_another_subjects_thread() {
        let temp = TempDb::new();
        let mine = temp.db.create_session("mine", Some("alice")).unwrap();

        let err = resolve_session(&temp.db, Some(&mine.id), Some("bob")).unwrap_err();
        assert!(err.to_string().contains("not found"), "{err}");

        // bob still gets a session of his own when he names none
        let fresh = resolve_session(&temp.db, None, Some("bob")).unwrap();
        assert_eq!(fresh.subject.as_deref(), Some("bob"));
        assert_eq!(
            temp.db.active_session(Some("alice")).unwrap().unwrap().id,
            mine.id
        );
        assert_eq!(
            resolve_session(&temp.db, None, Some("bob")).unwrap().id,
            fresh.id
        );
    }

    #[tokio::test]
    async fn different_sessions_do_not_share_a_run_lock() {
        let locks = Mutex::new(HashMap::new());
        let a = lock_for_session(&locks, "a").await;
        let b = lock_for_session(&locks, "b").await;
        assert!(!Arc::ptr_eq(&a, &b));
        let _held = a.lock().await;
        assert!(b.try_lock().is_ok());
    }

    #[tokio::test]
    async fn the_same_session_serializes() {
        let locks = Mutex::new(HashMap::new());
        let first = lock_for_session(&locks, "a").await;
        let second = lock_for_session(&locks, "a").await;
        assert!(Arc::ptr_eq(&first, &second));
        let _held = first.lock().await;
        assert!(second.try_lock().is_err());
    }

    #[test]
    fn the_run_request_debug_hides_the_token() {
        let req: RunRequest = serde_json::from_str(
            r#"{"system_prompt":"s","message":"m","user_token":"head.payload.sig"}"#,
        )
        .unwrap();
        let rendered = format!("{req:?}");
        assert!(!rendered.contains("head.payload.sig"), "{rendered}");
    }

    fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: arguments.into(),
            },
        }
    }

    fn sink_and_events() -> (EventSink, mpsc::Receiver<Result<String, Infallible>>) {
        let (tx, rx) = mpsc::channel(64);
        (EventSink::new(tx), rx)
    }

    async fn drain(
        sink: EventSink,
        mut rx: mpsc::Receiver<Result<String, Infallible>>,
    ) -> Vec<Event> {
        drop(sink);
        let mut events = Vec::new();
        while let Some(Ok(line)) = rx.recv().await {
            events.push(serde_json::from_str(line.trim_end()).expect("event json"));
        }
        events
    }

    #[tokio::test]
    async fn the_sink_notices_the_client_leaving() {
        let (sink, rx) = sink_and_events();
        assert!(!sink.disconnected());
        drop(rx);
        assert!(sink.disconnected());
    }

    /// the viewer's abort button drops the ndjson stream. the loop must not keep
    /// calling the model after that, which is what burned minutes of generation.
    #[tokio::test]
    async fn a_client_that_leaves_stops_the_run_before_the_next_model_call() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let (sink, rx) = sink_and_events();
        let names: HashSet<&str> = ["echo"].into_iter().collect();

        let calls = Arc::new(AtomicUsize::new(0));
        let client = Arc::new(std::sync::Mutex::new(Some(rx)));
        let cycle = Cycle {
            db: &temp.db,
            session_id: &session.id,
            system_prompt: "you are a test",
            limits: RunLimits::default(),
            names: &names,
            sink: &sink,
        };

        cycle
            .drive(
                |_messages| {
                    let calls = calls.clone();
                    let client = client.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        // the viewer goes away while the model is answering
                        client.lock().expect("client mutex").take();
                        // a tool call, so the loop would otherwise come round again
                        Ok(Turn {
                            text: None,
                            tool_calls: vec![call("c1", "echo", "{}")],
                        })
                    }
                },
                |_older| async { unreachable!("history is too short to summarize") },
                |_name, _args| async { "echoed".to_string() },
            )
            .await;

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the loop kept calling the model after the client left"
        );
    }

    /// the next prompt then reads this one as closed rather than still pending
    #[tokio::test]
    async fn a_failed_model_call_leaves_a_closing_note_in_the_session() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let (sink, rx) = sink_and_events();
        let names: HashSet<&str> = HashSet::new();
        let cycle = Cycle {
            db: &temp.db,
            session_id: &session.id,
            system_prompt: "you are a test",
            limits: RunLimits::default(),
            names: &names,
            sink: &sink,
        };

        cycle
            .drive(
                |_messages| async { Err(anyhow::anyhow!("Could not reach the model server.")) },
                |_older| async { unreachable!("history is too short to summarize") },
                |_name, _args| async { unreachable!("no tool call to run") },
            )
            .await;

        let stored = temp.db.messages_after(&session.id, 0).unwrap();
        let last = stored.last().expect("the note");
        assert_eq!(last.role, "assistant");
        assert_eq!(
            last.content.as_deref(),
            Some("I could not finish: Could not reach the model server.")
        );
        assert_eq!(
            drain(sink, rx).await,
            vec![
                Event::Error {
                    message: "Could not reach the model server.".into()
                },
                Event::Done,
            ]
        );
    }

    /// the same loop keeps going while the client is still reading
    #[tokio::test]
    async fn a_connected_client_runs_until_the_call_cap() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let (sink, _rx) = sink_and_events();
        let names: HashSet<&str> = ["echo"].into_iter().collect();

        let calls = Arc::new(AtomicUsize::new(0));
        let cycle = Cycle {
            db: &temp.db,
            session_id: &session.id,
            system_prompt: "you are a test",
            limits: RunLimits {
                max_model_calls: 3,
                budget: Duration::from_secs(900),
            },
            names: &names,
            sink: &sink,
        };

        cycle
            .drive(
                |_messages| {
                    let calls = calls.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Ok(Turn {
                            text: None,
                            tool_calls: vec![call("c1", "echo", "{}")],
                        })
                    }
                },
                |_older| async { unreachable!("history is too short to summarize") },
                |_name, _args| async { "echoed".to_string() },
            )
            .await;

        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn the_call_cap_trips_before_the_time_budget() {
        let limits = RunLimits {
            max_model_calls: 3,
            budget: Duration::from_secs(900),
        };
        assert_eq!(limits.exhausted(0, Duration::ZERO), None);
        assert_eq!(limits.exhausted(2, Duration::from_secs(899)), None);
        assert_eq!(
            limits.exhausted(3, Duration::ZERO),
            Some(Exhausted::Calls(3))
        );
    }

    #[test]
    fn the_time_budget_trips_while_calls_are_still_spare() {
        let limits = RunLimits {
            max_model_calls: 30,
            budget: Duration::from_secs(120),
        };
        assert_eq!(limits.exhausted(1, Duration::from_secs(119)), None);
        assert_eq!(
            limits.exhausted(1, Duration::from_secs(120)),
            Some(Exhausted::Time(120))
        );
    }

    #[test]
    fn each_budget_names_itself() {
        assert_eq!(
            Exhausted::Calls(30).to_string(),
            "run exceeded 30 model calls"
        );
        assert_eq!(
            Exhausted::Time(900).to_string(),
            "run exceeded its 900s time budget"
        );
    }

    /// the ui only sees the stream, so a tripped budget must arrive as an error event
    #[tokio::test]
    async fn a_tripped_budget_ends_the_stream_with_an_error_event() {
        let (sink, rx) = sink_and_events();
        sink.fail(Exhausted::Time(120)).await;
        assert_eq!(
            drain(sink, rx).await,
            vec![
                Event::Error {
                    message: "run exceeded its 120s time budget".into()
                },
                Event::Done,
            ]
        );
    }

    #[test]
    fn truncates_long_tool_output_once_past_the_limit() {
        let short = "x".repeat(MAX_TOOL_OUTPUT_CHARS);
        assert_eq!(truncate_tool_output(&short), short);

        let long = "y".repeat(MAX_TOOL_OUTPUT_CHARS + 500);
        let cut = truncate_tool_output(&long);
        assert!(cut.ends_with("\n[truncated]"));
        assert_eq!(cut.chars().count(), MAX_TOOL_OUTPUT_CHARS + 12);
    }

    #[tokio::test]
    async fn content_only_response_emits_one_text_event() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let turn = Turn {
            text: Some("all done".into()),
            tool_calls: Vec::new(),
        };

        let (sink, rx) = sink_and_events();
        let more = execute_turn(
            &temp.db,
            &session.id,
            &turn,
            |_name, _args| async { unreachable!("no tools in this response") },
            &sink,
            &mut RepeatGuard::default(),
        )
        .await
        .unwrap();

        assert!(!more);
        assert_eq!(
            drain(sink, rx).await,
            vec![Event::Text {
                content: "all done".into()
            }]
        );
        let stored = temp.db.messages_after(&session.id, 0).unwrap();
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].role, "assistant");
        assert_eq!(stored[0].content.as_deref(), Some("all done"));
    }

    #[tokio::test]
    async fn tool_calls_emit_call_then_return_in_order() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let turn = Turn {
            text: None,
            tool_calls: vec![
                call("c1", "list_files", r#"{"path":"/data"}"#),
                call("c2", "stat", "{}"),
            ],
        };

        let (sink, rx) = sink_and_events();
        let more = execute_turn(
            &temp.db,
            &session.id,
            &turn,
            |name, args| async move { format!("{name}:{args}") },
            &sink,
            &mut RepeatGuard::default(),
        )
        .await
        .unwrap();

        assert!(more);
        assert_eq!(
            drain(sink, rx).await,
            vec![
                Event::ToolCall {
                    name: "list_files".into(),
                    args: r#"{"path":"/data"}"#.into()
                },
                Event::ToolReturn {
                    name: "list_files".into(),
                    content: r#"list_files:{"path":"/data"}"#.into()
                },
                Event::ToolCall {
                    name: "stat".into(),
                    args: "{}".into()
                },
                Event::ToolReturn {
                    name: "stat".into(),
                    content: "stat:{}".into()
                },
            ]
        );

        let stored = temp.db.messages_after(&session.id, 0).unwrap();
        assert_eq!(
            stored.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
            vec!["assistant", "tool", "tool"]
        );
        assert!(stored[0].content.is_none());
        assert_eq!(stored[1].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(stored[2].tool_call_id.as_deref(), Some("c2"));
        // the stored tool calls must replay as valid request messages
        let replayed = to_chat_message(&stored[0]);
        assert_eq!(replayed.tool_calls.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn a_long_tool_result_is_cut_in_the_history_and_whole_in_the_event() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let turn = Turn {
            text: None,
            tool_calls: vec![call("c1", "plan_workflow", "{}")],
        };
        let steps = "x".repeat(MAX_TOOL_OUTPUT_CHARS);
        let plan = format!("30 steps\n__PLAN__:{{\"steps\":\"{steps}\"}}");

        let (sink, rx) = sink_and_events();
        execute_turn(
            &temp.db,
            &session.id,
            &turn,
            |_name, _args| {
                let plan = plan.clone();
                async move { plan }
            },
            &sink,
            &mut RepeatGuard::default(),
        )
        .await
        .unwrap();

        assert_eq!(
            drain(sink, rx).await[1],
            Event::ToolReturn {
                name: "plan_workflow".into(),
                content: plan.clone()
            }
        );
        let stored = temp.db.messages_after(&session.id, 0).unwrap();
        let content = stored[1].content.as_deref().unwrap();
        assert!(content.ends_with("\n[truncated]"));
        assert_eq!(
            content.chars().count(),
            MAX_TOOL_OUTPUT_CHARS + "\n[truncated]".len()
        );
    }

    #[tokio::test]
    async fn mixed_response_emits_text_before_tool_events() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let turn = Turn {
            text: Some("looking it up".into()),
            tool_calls: vec![call("c1", "search", r#"{"q":"roads"}"#)],
        };

        let (sink, rx) = sink_and_events();
        execute_turn(
            &temp.db,
            &session.id,
            &turn,
            |_name, _args| async { "found nothing".to_string() },
            &sink,
            &mut RepeatGuard::default(),
        )
        .await
        .unwrap();

        let events = drain(sink, rx).await;
        assert_eq!(
            events[0],
            Event::Text {
                content: "looking it up".into()
            }
        );
        assert!(matches!(events[1], Event::ToolCall { .. }));
        assert!(matches!(events[2], Event::ToolReturn { .. }));
        assert_eq!(events.len(), 3);
    }

    #[tokio::test]
    async fn a_thrice_repeated_failing_call_aborts_the_run() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let turn = Turn {
            text: None,
            tool_calls: vec![
                call("c1", "emit_ui_spec", r#"{"ui_type":"map"}"#),
                call("c2", "emit_ui_spec", r#"{"ui_type":"map"}"#),
                call("c3", "emit_ui_spec", r#"{"ui_type":"map"}"#),
            ],
        };

        let (sink, rx) = sink_and_events();
        let err = execute_turn(
            &temp.db,
            &session.id,
            &turn,
            |_name, _args| async { "ERROR: a map spec needs at least one layer".to_string() },
            &sink,
            &mut RepeatGuard::default(),
        )
        .await
        .unwrap_err();
        drop(rx);

        assert!(err.to_string().contains("3 times in a row"), "{err}");
        // the failing returns are still in history so the next run can see them
        let stored = temp.db.messages_after(&session.id, 0).unwrap();
        assert_eq!(stored.iter().filter(|m| m.role == "tool").count(), 3);
    }

    /// the model kept re-issuing a viewer call that had already done its job
    #[tokio::test]
    async fn a_thrice_repeated_call_with_the_same_answer_aborts_the_run() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        let turn = Turn {
            text: None,
            tool_calls: vec![
                call("c1", "viewer_control", r#"{"name":"renderer.set"}"#),
                call("c2", "viewer_control", r#"{"name":"renderer.set"}"#),
                call("c3", "viewer_control", r#"{"name":"renderer.set"}"#),
            ],
        };

        let (sink, rx) = sink_and_events();
        let err = execute_turn(
            &temp.db,
            &session.id,
            &turn,
            |_name, _args| async { "__VIEWER_CMD__:{}".to_string() },
            &sink,
            &mut RepeatGuard::default(),
        )
        .await
        .unwrap_err();
        drop(rx);

        assert!(err.to_string().contains("3 times in a row"), "{err}");
    }

    #[test]
    fn the_guard_resets_on_success_or_different_arguments() {
        let mut guard = RepeatGuard::default();
        // success in between resets the streak
        assert!(!guard.tripped("t", "{}", "ERROR: x"));
        assert!(!guard.tripped("t", "{}", "ok"));
        assert!(!guard.tripped("t", "{}", "ERROR: x"));
        // changing arguments is adapting, not looping
        assert!(!guard.tripped("t", r#"{"a":1}"#, "ERROR: x"));
        assert!(!guard.tripped("t", r#"{"a":2}"#, "ERROR: x"));
        assert!(!guard.tripped("t", r#"{"a":2}"#, "ERROR: x"));
        assert!(guard.tripped("t", r#"{"a":2}"#, "ERROR: x"));
        // emoji-style tool failures count too
        let mut guard = RepeatGuard::default();
        assert!(!guard.tripped("t", "{}", "❌ boom"));
        assert!(!guard.tripped("t", "{}", "❌ boom"));
        assert!(guard.tripped("t", "{}", "❌ boom"));
        // the same call answering the same thing three times is a loop even when it worked
        let mut guard = RepeatGuard::default();
        assert!(!guard.tripped("viewer_control", "{}", "__VIEWER_CMD__:{}"));
        assert!(!guard.tripped("viewer_control", "{}", "__VIEWER_CMD__:{}"));
        assert!(guard.tripped("viewer_control", "{}", "__VIEWER_CMD__:{}"));
        // a repeated query that keeps answering differently is polling, not looping
        let mut guard = RepeatGuard::default();
        assert!(!guard.tripped("q", "{}", "1"));
        assert!(!guard.tripped("q", "{}", "2"));
        assert!(!guard.tripped("q", "{}", "3"));
    }

    fn seed_overflow(db: &Db, session_id: &str, count: usize) {
        let bulk = "z".repeat(10_000);
        for i in 0..count {
            db.append_message(session_id, &NewMessage::user(format!("{i} {bulk}")))
                .unwrap();
        }
    }

    #[tokio::test]
    async fn overflow_summarizes_and_keeps_the_recent_window() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        seed_overflow(&temp.db, &session.id, 60);

        let messages = assemble(&temp.db, &session.id, "be useful", |older| async move {
            assert_eq!(older.len(), 40);
            Ok("canned summary".to_string())
        })
        .await
        .unwrap();

        assert_eq!(
            messages[0].content.as_deref(),
            Some("be useful\n\nPrevious conversation summary: canned summary")
        );
        assert_eq!(messages.len(), 1 + KEEP_RECENT_MESSAGES);
        assert!(messages[1].content.as_deref().unwrap().starts_with("40 "));

        let stored = temp.db.get_session(&session.id, None).unwrap().unwrap();
        assert_eq!(stored.summary.as_deref(), Some("canned summary"));
        let history = temp.db.messages_after(&session.id, 0).unwrap();
        assert_eq!(stored.summary_watermark, history[39].id);

        // the next assembly reads from the watermark and needs no further summarizing
        let again = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            panic!("should not summarize again")
        })
        .await
        .unwrap();
        assert_eq!(again.len(), 1 + KEEP_RECENT_MESSAGES);
    }

    #[tokio::test]
    async fn a_full_history_window_summarizes_below_the_token_threshold() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        for i in 0..MAX_LOADED_HISTORY_MESSAGES + 10 {
            temp.db
                .append_message(&session.id, &NewMessage::user(format!("short {i}")))
                .unwrap();
        }

        let messages = assemble(&temp.db, &session.id, "be useful", |older| async move {
            assert_eq!(
                older.len(),
                MAX_LOADED_HISTORY_MESSAGES - KEEP_RECENT_MESSAGES
            );
            assert_eq!(older[0].content.as_deref(), Some("short 10"));
            Ok("canned summary".to_string())
        })
        .await
        .unwrap();

        assert_eq!(messages.len(), 1 + KEEP_RECENT_MESSAGES);
    }

    #[tokio::test]
    async fn summary_merges_with_the_existing_one() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        temp.db.set_summary(&session.id, "earlier", 0).unwrap();
        seed_overflow(&temp.db, &session.id, 60);

        assemble(&temp.db, &session.id, "be useful", |_older| async move {
            Ok("later".to_string())
        })
        .await
        .unwrap();

        let stored = temp.db.get_session(&session.id, None).unwrap().unwrap();
        assert_eq!(stored.summary.as_deref(), Some("earlier\nlater"));
    }

    #[tokio::test]
    async fn failed_summary_drops_oldest_without_persisting() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        seed_overflow(&temp.db, &session.id, 60);

        let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            Err(anyhow::anyhow!("summarizer down"))
        })
        .await
        .unwrap();

        assert_eq!(messages.len(), 1 + KEEP_RECENT_MESSAGES);
        let stored = temp.db.get_session(&session.id, None).unwrap().unwrap();
        assert!(stored.summary.is_none());
        assert_eq!(stored.summary_watermark, 0);
    }

    #[tokio::test]
    async fn short_history_is_passed_through_untouched() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        temp.db
            .append_message(&session.id, &NewMessage::user("hi"))
            .unwrap();

        let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            panic!("no summarization for a short history")
        })
        .await
        .unwrap();

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role, "user");
    }

    #[tokio::test]
    async fn saved_memories_ride_along_as_a_system_message() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        temp.db
            .add_memory(&session.id, "user's study area is Lisbon")
            .unwrap();
        temp.db
            .append_message(&session.id, &NewMessage::user("hi"))
            .unwrap();

        let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            panic!("no summarization for a short history")
        })
        .await
        .unwrap();

        assert_eq!(messages.len(), 2);
        let system = messages[0].content.as_deref().unwrap();
        assert!(system.starts_with("be useful"));
        assert!(system.contains("Persistent memory"));
        assert!(system.contains("Lisbon"));
        assert_eq!(messages[1].role, "user");
    }

    #[tokio::test]
    async fn assembled_context_does_not_leak_another_session_memory() {
        let temp = TempDb::new();
        let a = temp.db.create_session("a", None).unwrap();
        let b = temp.db.create_session("b", None).unwrap();
        temp.db
            .add_memory(&a.id, "user's study area is Lisbon")
            .unwrap();
        temp.db
            .add_memory(&b.id, "user's study area is Porto")
            .unwrap();

        let messages_b = assemble(&temp.db, &b.id, "be useful", |_older| async move {
            panic!("no summarization for a short history")
        })
        .await
        .unwrap();
        let system_b = messages_b[0].content.as_deref().unwrap();
        assert!(system_b.contains("Porto"));
        assert!(!system_b.contains("Lisbon"));

        let messages_a = assemble(&temp.db, &a.id, "be useful", |_older| async move {
            panic!("no summarization for a short history")
        })
        .await
        .unwrap();
        let system_a = messages_a[0].content.as_deref().unwrap();
        assert!(system_a.contains("Lisbon"));
        assert!(!system_a.contains("Porto"));
    }

    fn append_tool_calls(db: &Db, session_id: &str, ids: &[&str]) {
        let calls: Vec<serde_json::Value> = ids
            .iter()
            .map(|id| serde_json::json!({"id": id, "function": {"name": "search", "arguments": "{}"}}))
            .collect();
        let calls = serde_json::to_string(&calls).unwrap();
        db.append_message(session_id, &NewMessage::assistant(None, Some(calls)))
            .unwrap();
    }

    fn append_tool_result(db: &Db, session_id: &str, id: &str) {
        db.append_message(
            session_id,
            &NewMessage::tool(id.into(), "search".into(), format!("result of {id}")),
        )
        .unwrap();
    }

    fn roles_and_contents(messages: &[ChatMessage]) -> Vec<(&str, &str)> {
        messages[1..]
            .iter()
            .map(|message| {
                (
                    message.role.as_str(),
                    message.content.as_deref().unwrap_or_default(),
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn a_run_stopped_during_a_tool_call_leaves_every_call_answered() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        append_tool_calls(&temp.db, &session.id, &["c1", "c2"]);
        append_tool_result(&temp.db, &session.id, "c1");
        temp.db
            .append_message(&session.id, &NewMessage::user("try again"))
            .unwrap();

        let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            unreachable!("history is too short to summarize")
        })
        .await
        .unwrap();

        assert_eq!(
            roles_and_contents(&messages),
            [
                ("assistant", ""),
                ("tool", "result of c1"),
                ("tool", INTERRUPTED_TOOL_RESULT),
                ("user", "try again"),
            ]
        );
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("c2"));
    }

    #[tokio::test]
    async fn a_note_stored_during_a_tool_call_follows_its_result() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        append_tool_calls(&temp.db, &session.id, &["c1"]);
        temp.db
            .append_message(&session.id, &NewMessage::user("uploaded roads.gpkg"))
            .unwrap();
        append_tool_result(&temp.db, &session.id, "c1");

        let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            unreachable!("history is too short to summarize")
        })
        .await
        .unwrap();

        assert_eq!(
            roles_and_contents(&messages),
            [
                ("assistant", ""),
                ("tool", "result of c1"),
                ("user", "uploaded roads.gpkg"),
            ]
        );
    }

    #[tokio::test]
    async fn a_note_moved_past_its_result_survives_the_summary() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        seed_overflow(&temp.db, &session.id, 40);
        append_tool_calls(&temp.db, &session.id, &["c1"]);
        temp.db
            .append_message(&session.id, &NewMessage::user("uploaded roads.gpkg"))
            .unwrap();
        append_tool_result(&temp.db, &session.id, "c1");
        // the kept window starts at the note, after the call and its result
        seed_overflow(&temp.db, &session.id, KEEP_RECENT_MESSAGES - 1);

        for _ in 0..2 {
            let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
                Ok("canned".to_string())
            })
            .await
            .unwrap();
            assert_eq!(
                roles_and_contents(&messages)[0],
                ("user", "uploaded roads.gpkg")
            );
            assert!(messages[1..].iter().all(|message| message.role != "tool"));
        }
    }

    #[tokio::test]
    async fn the_kept_window_never_starts_with_an_orphan_tool_result() {
        let temp = TempDb::new();
        let session = temp.db.create_session("chat", None).unwrap();
        seed_overflow(&temp.db, &session.id, 39);
        append_tool_calls(&temp.db, &session.id, &["c1"]);
        // the boundary lands on this tool result, whose assistant message gets summarized away
        temp.db
            .append_message(
                &session.id,
                &NewMessage::tool("c1".into(), "search".into(), "result".into()),
            )
            .unwrap();
        seed_overflow(&temp.db, &session.id, 19);

        let messages = assemble(&temp.db, &session.id, "be useful", |_older| async move {
            Ok("canned".to_string())
        })
        .await
        .unwrap();

        assert!(messages[1..].iter().all(|m| m.role != "tool"));
        assert_eq!(messages.len(), 1 + (KEEP_RECENT_MESSAGES - 1));
    }
}
