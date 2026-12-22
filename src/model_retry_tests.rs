use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::AppState;
use crate::auth::Auth;
use crate::auth::testing::{SECRET, token_for};
use crate::daily_limits::testing::{DAY, limits};
use crate::db::Db;
use crate::db::testing::TempDb;
use crate::models::{Config, Models, providers_from_config};
use crate::run::{Event, RunLimits};
use crate::spend::testing::{MODEL, MONTH, cap};
use crate::tools::ToolCatalog;

const PROVIDER_ERROR: &str =
    "The server had an error while processing your request. Sorry about that!";
const PROMPT_TOKENS: i64 = 1200;
const COMPLETION_TOKENS: i64 = 34;
const CLOSE_ENOUGH: f64 = 1e-12;

enum Reply {
    Refusal {
        status: u16,
        retry_after: Option<&'static str>,
    },
    Stream(Vec<Value>),
    CutStream(Vec<Value>),
    Hang,
}

fn refusal(status: u16) -> Reply {
    Reply::Refusal {
        status,
        retry_after: None,
    }
}

fn text(content: &str) -> Value {
    json!({"choices": [{"index": 0, "delta": {"content": content}}]})
}

fn finish(reason: &str) -> Value {
    json!({"choices": [{"index": 0, "finish_reason": reason, "delta": {}}]})
}

fn usage() -> Value {
    json!({"choices": [], "usage": {
        "prompt_tokens": PROMPT_TOKENS, "completion_tokens": COMPLETION_TOKENS
    }})
}

fn provider_error() -> Value {
    json!({"error": {"message": PROVIDER_ERROR, "type": "server_error", "code": null}})
}

fn answer(content: &str) -> Reply {
    Reply::Stream(vec![text(content), finish("stop"), usage()])
}

#[derive(Default)]
struct Script {
    replies: Mutex<VecDeque<Reply>>,
    model_calls: Mutex<Vec<Instant>>,
    tool_calls: Mutex<Vec<String>>,
}

impl Script {
    fn model_call_count(&self) -> usize {
        self.model_calls.lock().unwrap().len()
    }
}

async fn complete(State(script): State<Arc<Script>>) -> Response {
    script.model_calls.lock().unwrap().push(Instant::now());
    let reply = script.replies.lock().unwrap().pop_front();
    let (chunks, cut) = match reply.expect("more model calls than scripted replies") {
        Reply::Refusal {
            status,
            retry_after,
        } => {
            let mut response =
                (StatusCode::from_u16(status).unwrap(), PROVIDER_ERROR).into_response();
            if let Some(value) = retry_after {
                response
                    .headers_mut()
                    .insert("retry-after", value.parse().unwrap());
            }
            return response;
        }
        Reply::Stream(chunks) => (chunks, false),
        Reply::CutStream(chunks) => (chunks, true),
        Reply::Hang => std::future::pending().await,
    };
    let mut frames: Vec<Result<String, std::io::Error>> = chunks
        .iter()
        .map(|chunk| Ok(format!("data: {chunk}\n\n")))
        .collect();
    frames.push(if cut {
        Err(std::io::Error::other("connection lost"))
    } else {
        Ok("data: [DONE]\n\n".to_string())
    });
    Body::from_stream(tokio_stream::iter(frames)).into_response()
}

async fn run_tool(
    State(script): State<Arc<Script>>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Json<Value> {
    script.tool_calls.lock().unwrap().push(name);
    Json(json!({"result": "two files"}))
}

struct Platform {
    script: Arc<Script>,
    db: Arc<Db>,
    state: AppState,
    _temp: TempDb,
}

impl Platform {
    async fn start(replies: Vec<Reply>) -> Self {
        Self::start_dropping_connections(0, replies).await
    }

    async fn start_dropping_connections(dropped: usize, replies: Vec<Reply>) -> Self {
        let script = Arc::new(Script {
            replies: Mutex::new(replies.into()),
            ..Script::default()
        });
        let model = axum::Router::new()
            .route("/chat/completions", post(complete))
            .with_state(script.clone());
        let model_url = serve(model, dropped).await;
        let tools = axum::Router::new()
            .route(
                "/tools",
                get(|| async {
                    Json(json!({"tools": [{
                        "name": "list_outputs", "description": "", "parameters": {}
                    }]}))
                }),
            )
            .route("/tools/{name}", post(run_tool))
            .with_state(script.clone());
        let tools_url = serve(tools, 0).await;

        let temp = TempDb::new();
        let db = Arc::new(temp.reopen());
        let http = reqwest::Client::new();
        let providers = providers_from_config(Config {
            cloud_key: Some("test-key".into()),
            cloud_base: model_url,
            cloud_models: MODEL.into(),
            ..Config::default()
        })
        .unwrap();
        let spend_cap = Some(cap(db.clone(), 50.0));
        let mut state =
            crate::testing::state(db.clone(), Auth::new(Some(SECRET.into()), false).unwrap());
        state.models = Arc::new(Models::new(&http, providers, None, None, false, spend_cap));
        state.daily_limits = Some(limits(db.clone(), None, Some(2_000_000)));
        state.catalog = Arc::new(ToolCatalog::new(http, tools_url, Duration::from_secs(5)));
        Self {
            script,
            db,
            state,
            _temp: temp,
        }
    }

    async fn post_run(&self) -> Response {
        let body = json!({
            "system_prompt": "s", "message": "m", "user_token": token_for("alice")
        });
        crate::router(self.state.clone())
            .oneshot(
                Request::post("/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn run(&self) -> Vec<Event> {
        let response = self.post_run().await;
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn assert_charged(&self, prompt_tokens: i64, completion_tokens: i64) {
        assert_eq!(
            self.db.day_tokens("alice", DAY).unwrap(),
            prompt_tokens + completion_tokens
        );
        let spent = self.db.month_spend(MONTH).unwrap();
        let expected =
            (prompt_tokens as f64 * 0.15 + completion_tokens as f64 * 0.60) / 1_000_000.0;
        assert!((spent - expected).abs() < CLOSE_ENOUGH, "charged {spent}");
    }
}

async fn serve(app: axum::Router, dropped_connections: usize) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for _ in 0..dropped_connections {
            drop(listener.accept().await.unwrap());
        }
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}")
}

fn answered(content: &str) -> Vec<Event> {
    vec![
        Event::Text {
            content: content.into(),
        },
        Event::Done,
    ]
}

fn failed(events: &[Event]) -> &str {
    match events {
        [Event::Error { message }, Event::Done] => message,
        other => panic!("the run did not end on one error: {other:?}"),
    }
}

#[tokio::test]
async fn a_refused_call_is_retried_and_charged_once() {
    let platform = Platform::start(vec![refusal(503), refusal(429), answer("hello")]).await;
    assert_eq!(platform.run().await, answered("hello"));
    assert_eq!(platform.script.model_call_count(), 3);
    platform.assert_charged(PROMPT_TOKENS, COMPLETION_TOKENS);
}

#[tokio::test]
async fn an_error_in_the_middle_of_a_stream_is_retried_and_no_text_is_repeated() {
    let platform = Platform::start(vec![
        Reply::Stream(vec![text("Toronto has "), usage(), provider_error()]),
        answer("Toronto has 158 neighbourhoods."),
    ])
    .await;
    assert_eq!(
        platform.run().await,
        answered("Toronto has 158 neighbourhoods.")
    );
    platform.assert_charged(2 * PROMPT_TOKENS, 2 * COMPLETION_TOKENS);
}

#[tokio::test]
async fn a_dropped_connection_is_retried_before_and_during_the_reply() {
    let platform = Platform::start_dropping_connections(
        1,
        vec![Reply::CutStream(vec![text("hel")]), answer("hello")],
    )
    .await;
    assert_eq!(platform.run().await, answered("hello"));
    assert_eq!(platform.script.model_call_count(), 2);
}

#[tokio::test]
async fn a_retry_after_a_tool_call_does_not_run_the_tool_again() {
    let tool_call = json!({"choices": [{"index": 0, "delta": {"tool_calls": [{
        "index": 0, "id": "c1", "function": {"name": "list_outputs", "arguments": "{}"}
    }]}}]});
    let platform = Platform::start(vec![
        Reply::Stream(vec![tool_call, finish("tool_calls")]),
        refusal(500),
        answer("You have two files."),
    ])
    .await;
    assert_eq!(
        platform.run().await,
        vec![
            Event::ToolCall {
                name: "list_outputs".into(),
                args: "{}".into()
            },
            Event::ToolReturn {
                name: "list_outputs".into(),
                content: "two files".into()
            },
            Event::Text {
                content: "You have two files.".into()
            },
            Event::Done,
        ]
    );
    assert_eq!(
        *platform.script.tool_calls.lock().unwrap(),
        ["list_outputs"]
    );
}

#[tokio::test]
async fn the_provider_error_ends_the_run_when_every_attempt_fails() {
    let platform = Platform::start((0..4).map(|_| refusal(503)).collect()).await;
    let events = platform.run().await;
    assert!(failed(&events).contains(PROVIDER_ERROR), "{events:?}");
    assert_eq!(platform.script.model_call_count(), 4);
}

#[tokio::test]
async fn a_refused_request_is_not_retried() {
    for status in [400, 401, 403] {
        let platform = Platform::start(vec![refusal(status), answer("hello")]).await;
        failed(&platform.run().await);
        assert_eq!(platform.script.model_call_count(), 1, "{status}");
    }
}

#[tokio::test]
async fn a_limit_reached_by_a_failed_attempt_stops_the_retry() {
    let mut platform = Platform::start(vec![
        Reply::Stream(vec![text("hel"), usage(), provider_error()]),
        answer("hello"),
    ])
    .await;
    let day_limit = PROMPT_TOKENS as u64;
    platform.state.daily_limits = Some(limits(platform.db.clone(), None, Some(day_limit)));
    let events = platform.run().await;
    assert_eq!(failed(&events), crate::daily_limits::TOKENS_USED_MESSAGE);
    assert_eq!(platform.script.model_call_count(), 1);
    platform.assert_charged(PROMPT_TOKENS, COMPLETION_TOKENS);
}

#[tokio::test]
async fn retry_after_is_waited_out() {
    let platform = Platform::start(vec![
        Reply::Refusal {
            status: 429,
            retry_after: Some("2"),
        },
        answer("hello"),
    ])
    .await;
    assert_eq!(platform.run().await, answered("hello"));
    let calls = platform.script.model_calls.lock().unwrap();
    assert!(calls[1] - calls[0] >= Duration::from_secs(2));
}

#[tokio::test]
async fn the_run_budget_stops_the_retries() {
    let mut platform = Platform::start(vec![
        Reply::Refusal {
            status: 429,
            retry_after: Some("20"),
        },
        answer("hello"),
    ])
    .await;
    platform.state.limits = RunLimits {
        budget: Duration::from_secs(10),
        ..RunLimits::default()
    };
    let events = platform.run().await;
    assert!(failed(&events).contains("429"), "{events:?}");
    assert_eq!(platform.script.model_call_count(), 1);
}

#[tokio::test]
async fn a_retry_that_hangs_is_cut_off_at_the_run_budget() {
    let mut platform = Platform::start(vec![refusal(503), Reply::Hang]).await;
    let budget = Duration::from_secs(3);
    platform.state.limits = RunLimits {
        budget,
        ..RunLimits::default()
    };
    let started = Instant::now();
    failed(&platform.run().await);
    assert!(started.elapsed() >= budget);
    assert_eq!(platform.script.model_call_count(), 2);
}

#[tokio::test]
async fn a_client_that_leaves_during_a_wait_ends_the_run() {
    let platform = Platform::start(vec![
        Reply::Refusal {
            status: 429,
            retry_after: Some("1"),
        },
        answer("hello"),
    ])
    .await;
    let address = serve(crate::router(platform.state.clone()), 0).await;
    let response = reqwest::Client::new()
        .post(format!("{address}/runs"))
        .json(&json!({
            "system_prompt": "s", "message": "m", "user_token": token_for("alice")
        }))
        .send()
        .await
        .unwrap();
    while platform.script.model_call_count() == 0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(response);
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(platform.script.model_call_count(), 1);
}
