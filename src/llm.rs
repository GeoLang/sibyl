use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::time::Instant;
use tokio_stream::StreamExt;
use tracing::warn;
use uuid::Uuid;

use crate::daily_limits::{TokenCharge, UserTokens};
use crate::model_failure::ModelFailure;
use crate::spend::{Charge, SpendCap};

const ESTIMATED_BYTES_PER_TOKEN: usize = 4;

const LENGTH_FINISH_REASON: &str = "length";
pub const CUT_REPLY_NOTICE: &str = "[This reply was cut off at the model's length limit.]";
pub const UNFINISHED_REPLY_MESSAGE: &str =
    "The connection to the model closed before its reply was complete. Try again.";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// raw json string exactly as the model sent it
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(content.into()),
            ..Default::default()
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            ..Default::default()
        }
    }

    /// rough size estimate, bytes over four
    pub fn estimated_tokens(&self) -> usize {
        let mut bytes = self.role.len();
        bytes += self.content.as_deref().map_or(0, str::len);
        bytes += self.tool_call_id.as_deref().map_or(0, str::len);
        bytes += self.name.as_deref().map_or(0, str::len);
        if let Some(calls) = &self.tool_calls {
            for call in calls {
                bytes += call.id.len() + call.function.name.len() + call.function.arguments.len();
            }
        }
        bytes / ESTIMATED_BYTES_PER_TOKEN
    }
}

pub fn estimated_tokens(messages: &[ChatMessage]) -> usize {
    messages.iter().map(ChatMessage::estimated_tokens).sum()
}

/// what one model response asks us to do next
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Turn {
    pub text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// ceilings on what a streamed response may make us allocate
const MAX_STREAM_TOOL_CALLS: usize = 64;
const MAX_STREAM_LINE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Debug, Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    /// llama-server can report a failure mid-stream, after a 200
    #[serde(default)]
    error: Option<Value>,
    // only on the last chunk, and only when the request asked for it
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Delta,
    #[serde(default)]
    finish_reason: Option<String>,
}

/// one streamed slice of the assistant message. llama-server sends `content` as
/// an explicit null on the opening chunk, splits thinking into
/// `reasoning_content`, and dribbles tool arguments across many chunks.
#[derive(Debug, Default, Deserialize)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Deserialize)]
struct ToolCallDelta {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<FunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct FunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

fn non_blank(value: String) -> Option<String> {
    Some(value).filter(|text| !text.trim().is_empty())
}

/// collects sse chunks into the one turn the loop acts on
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    content: String,
    reasoning: String,
    calls: Vec<PartialCall>,
    usage: Option<Usage>,
    finish_reason: Option<String>,
}

impl StreamAccumulator {
    /// feeds one raw sse line, returning false once the stream says it is done
    pub fn push(&mut self, line: &str) -> Result<bool, ModelFailure> {
        let Some(data) = line.trim_end().strip_prefix("data:") else {
            // blank separators and comment lines carry nothing
            return Ok(true);
        };
        let data = data.trim();
        if data == "[DONE]" {
            return Ok(false);
        }
        let chunk: StreamChunk =
            serde_json::from_str(data).context("decoding a chat completions chunk")?;
        if let Some(error) = chunk.error {
            return Err(ModelFailure::stream_event(&error));
        }
        if chunk.usage.is_some() {
            self.usage = chunk.usage;
        }
        for choice in chunk.choices {
            self.apply(choice.delta)?;
            if choice.finish_reason.is_some() {
                self.finish_reason = choice.finish_reason;
            }
        }
        Ok(true)
    }

    fn apply(&mut self, delta: Delta) -> Result<()> {
        if let Some(content) = delta.content {
            self.content.push_str(&content);
        }
        if let Some(reasoning) = delta.reasoning_content {
            self.reasoning.push_str(&reasoning);
        }
        for call in delta.tool_calls.unwrap_or_default() {
            // a chunk without an index continues the call already in flight
            let index = call
                .index
                .unwrap_or_else(|| self.calls.len().saturating_sub(1));
            if index >= MAX_STREAM_TOOL_CALLS {
                return Err(anyhow!(
                    "model streamed more than {MAX_STREAM_TOOL_CALLS} tool calls"
                ));
            }
            if self.calls.len() <= index {
                self.calls.resize_with(index + 1, PartialCall::default);
            }
            let slot = &mut self.calls[index];
            if let Some(id) = call.id {
                slot.id = id;
            }
            if let Some(function) = call.function {
                if let Some(name) = function.name {
                    slot.name = name;
                }
                if let Some(arguments) = function.arguments {
                    slot.arguments.push_str(&arguments);
                }
            }
        }
        Ok(())
    }

    fn usage_or_estimate(&self, estimated_input_tokens: u64) -> Usage {
        self.usage.unwrap_or_else(|| {
            let call_bytes: usize = self
                .calls
                .iter()
                .map(|call| call.name.len() + call.arguments.len())
                .sum();
            let received_bytes = self.content.len() + self.reasoning.len() + call_bytes;
            Usage {
                prompt_tokens: estimated_input_tokens,
                completion_tokens: (received_bytes / ESTIMATED_BYTES_PER_TOKEN) as u64,
            }
        })
    }

    pub fn finish(self) -> Turn {
        let cut_at_length_limit = self.finish_reason.as_deref() == Some(LENGTH_FINISH_REASON);
        let tool_calls: Vec<ToolCall> = self
            .calls
            .into_iter()
            // a call that never got a name cannot be dispatched anywhere
            .filter(|call| !call.name.is_empty())
            .map(|call| ToolCall {
                id: if call.id.is_empty() {
                    format!("stream_{}", Uuid::new_v4())
                } else {
                    call.id
                },
                kind: "function".to_string(),
                function: FunctionCall {
                    name: call.name,
                    arguments: call.arguments,
                },
            })
            .collect();
        let text = match non_blank(self.content) {
            Some(text) => Some(text),
            // a thinking model that spent its whole budget on thoughts leaves content
            // empty, so fall back to the thoughts rather than reporting nothing at all
            None if tool_calls.is_empty() => non_blank(self.reasoning),
            None => None,
        };
        let text = match text {
            Some(text) if cut_at_length_limit => Some(format!("{text}\n\n{CUT_REPLY_NOTICE}")),
            None if cut_at_length_limit => Some(CUT_REPLY_NOTICE.to_string()),
            text => text,
        };
        Turn { text, tool_calls }
    }
}

struct ChargedCall<'a> {
    client: &'a Client,
    user_tokens: Option<&'a UserTokens>,
    token_charge: Option<TokenCharge>,
    spend_charge: Option<Charge>,
    estimated_input_tokens: u64,
    reply: StreamAccumulator,
}

impl ChargedCall<'_> {
    fn settle(&mut self) -> Result<()> {
        let usage = self.reply.usage_or_estimate(self.estimated_input_tokens);
        if let (Some(tokens), Some(charge)) = (self.user_tokens, self.token_charge.take()) {
            tokens.settle(charge, usage)?;
        }
        if let (Some(cap), Some(charge)) = (&self.client.spend_cap, self.spend_charge.take()) {
            cap.settle(&self.client.model, charge, usage)?;
        }
        Ok(())
    }
}

impl Drop for ChargedCall<'_> {
    fn drop(&mut self) {
        // tokio drops an aborted run at its last await, so nothing after the stream runs
        if let Err(err) = self.settle() {
            warn!("could not settle a model call: {err:#}");
        }
    }
}

/// qwen's own sampling for thinking mode, which differs from the non-thinking
/// defaults llama-server was started with
const THINKING_TEMP: f64 = 0.6;
const THINKING_TOP_P: f64 = 0.95;

fn explain_transport(err: &reqwest::Error, local: bool) -> String {
    if local && (err.is_connect() || err.is_timeout()) {
        crate::models::LOCAL_DOWN_MESSAGE.into()
    } else if err.is_connect() {
        "Could not reach the model server.".into()
    } else {
        format!("calling the model: {err:#}")
    }
}

pub struct Client {
    http: reqwest::Client,
    api_base: String,
    /// none when running against a keyless server, no auth header is sent then
    api_key: Option<String>,
    model: String,
    /// none sends no `max_tokens` at all, leaving the server's own default alone
    max_tokens: Option<u32>,
    /// asks llama-server for thinking per request, overriding its startup
    /// `--reasoning off`. only ever set on a local profile: the cloud api
    /// does not know `chat_template_kwargs`.
    thinking: bool,
    spend_cap: Option<Arc<SpendCap>>,
}

impl Client {
    pub fn new(
        http: reqwest::Client,
        api_base: String,
        api_key: Option<String>,
        model: String,
        max_tokens: Option<u32>,
        thinking: bool,
        spend_cap: Option<Arc<SpendCap>>,
    ) -> Self {
        Self {
            http,
            api_base,
            api_key,
            model,
            max_tokens,
            thinking,
            spend_cap,
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// streams the completion and accumulates it server side. streaming is what
    /// lets a dropped run stop generation at the server instead of paying for the
    /// whole answer nobody is waiting for.
    pub async fn chat(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        user_tokens: Option<&UserTokens>,
        run_deadline: Instant,
    ) -> Result<Turn> {
        let body = self.body(messages, tools, user_tokens);
        let mut retries = 0;
        let mut unanswered: Option<ChargedCall> = None;
        loop {
            let mut request = self
                .http
                .post(format!("{}/chat/completions", self.api_base))
                .json(&body);
            if let Some(key) = &self.api_key {
                request = request.bearer_auth(key);
            }
            if retries > 0 {
                request = request.timeout(run_deadline.saturating_duration_since(Instant::now()));
            }
            // a request the server refused used no tokens, so its charge pays for the retry
            let mut call = match unanswered.take() {
                Some(call) => call,
                None => self.charged_call(&body, user_tokens)?,
            };
            let failure = match self.open_stream(request).await {
                Ok(response) => {
                    let read = read_reply(response, &mut call.reply).await;
                    call.settle()?;
                    match read {
                        Ok(()) => return Ok(std::mem::take(&mut call.reply).finish()),
                        Err(failure) => failure,
                    }
                }
                Err(failure) => {
                    unanswered = Some(call);
                    failure
                }
            };
            let Some(wait) = failure.wait_before_retry(retries, run_deadline) else {
                return Err(failure.error);
            };
            retries += 1;
            warn!(
                "model call failed, retry {retries} in {:.1}s: {:#}",
                wait.as_secs_f64(),
                failure.error
            );
            tokio::time::sleep(wait).await;
        }
    }

    fn charged_call<'a>(
        &'a self,
        body: &Value,
        user_tokens: Option<&'a UserTokens>,
    ) -> Result<ChargedCall<'a>> {
        let estimated_input_tokens = (body.to_string().len() / ESTIMATED_BYTES_PER_TOKEN) as u64;
        // a refused user must not add to the shared spend
        let token_charge = user_tokens
            .map(|tokens| tokens.charge_estimate(estimated_input_tokens))
            .transpose()?;
        let spend_charge = self
            .spend_cap
            .as_ref()
            .map(|cap| cap.charge_estimate(&self.model, estimated_input_tokens))
            .transpose()?;
        Ok(ChargedCall {
            client: self,
            user_tokens,
            token_charge,
            spend_charge,
            estimated_input_tokens,
            reply: StreamAccumulator::default(),
        })
    }

    async fn open_stream(
        &self,
        request: reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, ModelFailure> {
        let response = request.send().await.map_err(|err| {
            ModelFailure::transport(err, |err| {
                anyhow!(explain_transport(&err, self.api_key.is_none()))
            })
        })?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let headers = response.headers().clone();
        let body = response.text().await.unwrap_or_default();
        Err(ModelFailure::refused(status, &headers, &body))
    }

    fn body(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        user_tokens: Option<&UserTokens>,
    ) -> Value {
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "stream": true,
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
        }
        if let Some(max_tokens) = self.max_tokens {
            body["max_tokens"] = max_tokens.into();
        }
        if self.spend_cap.is_some() || user_tokens.is_some() {
            body["stream_options"] = serde_json::json!({ "include_usage": true });
        }
        if self.thinking {
            body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": true });
            body["temperature"] = THINKING_TEMP.into();
            body["top_p"] = THINKING_TOP_P.into();
        }
        body
    }
}

async fn read_reply(
    response: reqwest::Response,
    reply: &mut StreamAccumulator,
) -> Result<(), ModelFailure> {
    let mut stream = std::pin::pin!(response.bytes_stream());
    let mut buffer: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|err| {
            ModelFailure::transport(err, |err| {
                anyhow::Error::from(err).context("reading the model stream")
            })
        })?;
        buffer.extend_from_slice(&chunk);
        if buffer.len() > MAX_STREAM_LINE_BYTES {
            return Err(anyhow!("model streamed an oversized line").into());
        }
        while let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = buffer.drain(..=end).collect();
            // a full line is complete json, so lossy decoding cannot split a char
            if !reply.push(&String::from_utf8_lossy(&line))? {
                return Ok(());
            }
        }
    }
    if reply.finish_reason.is_none() {
        return Err(ModelFailure::temporary(anyhow!(UNFINISHED_REPLY_MESSAGE)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client(thinking: bool) -> Client {
        Client::new(
            reqwest::Client::new(),
            "http://127.0.0.1:1/v1".into(),
            None,
            "qwen".into(),
            None,
            thinking,
            None,
        )
    }

    fn no_retry() -> Instant {
        Instant::now()
    }

    fn capped_client(cap: Arc<SpendCap>) -> Client {
        capped_client_at("http://127.0.0.1:1/v1".into(), cap)
    }

    fn capped_client_at(api_base: String, cap: Arc<SpendCap>) -> Client {
        Client::new(
            reqwest::Client::new(),
            api_base,
            Some("key".into()),
            crate::spend::testing::MODEL.into(),
            None,
            false,
            Some(cap),
        )
    }

    #[test]
    fn a_capped_client_asks_for_usage_and_an_uncapped_one_does_not() {
        let temp = crate::db::testing::TempDb::new();
        let cap = crate::spend::testing::cap(Arc::new(temp.reopen()), 50.0);
        let capped = capped_client(cap).body(&[ChatMessage::user("hi")], &[], None);
        assert_eq!(capped["stream_options"]["include_usage"], true);
        let uncapped = client(false).body(&[ChatMessage::user("hi")], &[], None);
        assert!(uncapped.get("stream_options").is_none());
    }

    #[tokio::test]
    async fn a_spent_month_refuses_before_the_model_is_called() {
        let temp = crate::db::testing::TempDb::new();
        let db = Arc::new(temp.reopen());
        db.add_spend(crate::spend::testing::MONTH, 50.0).unwrap();
        let err = capped_client(crate::spend::testing::cap(db, 50.0))
            .chat(&[ChatMessage::user("hi")], &[], None, no_retry())
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), crate::spend::SPENT_MESSAGE);
    }

    #[tokio::test]
    async fn a_call_that_never_reaches_the_model_still_pays_its_input_estimate() {
        let temp = crate::db::testing::TempDb::new();
        let db = Arc::new(temp.reopen());
        let cap = crate::spend::testing::cap(db.clone(), 50.0);
        let prompt = "x".repeat(4_000_000);
        capped_client(cap)
            .chat(&[ChatMessage::user(prompt)], &[], None, no_retry())
            .await
            .unwrap_err();
        let spent = db.month_spend(crate::spend::testing::MONTH).unwrap();
        assert!(spent >= 0.15, "charged {spent}");
    }

    fn user_tokens(db: Arc<crate::db::Db>) -> UserTokens {
        crate::daily_limits::testing::limits(db, None, Some(2_000_000))
            .tokens_for("alice", false)
            .unwrap()
    }

    #[test]
    fn a_per_user_token_limit_asks_for_usage_without_a_spend_cap() {
        let temp = crate::db::testing::TempDb::new();
        let tokens = user_tokens(Arc::new(temp.reopen()));
        let body = client(false).body(&[ChatMessage::user("hi")], &[], Some(&tokens));
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[tokio::test]
    async fn a_used_up_user_day_refuses_before_the_model_is_called() {
        let temp = crate::db::testing::TempDb::new();
        let db = Arc::new(temp.reopen());
        db.add_tokens("alice", crate::daily_limits::testing::DAY, 2_000_000)
            .unwrap();
        let err = client(false)
            .chat(
                &[ChatMessage::user("hi")],
                &[],
                Some(&user_tokens(db)),
                no_retry(),
            )
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), crate::daily_limits::TOKENS_USED_MESSAGE);
    }

    #[tokio::test]
    async fn a_call_that_never_reaches_the_model_still_counts_against_the_user() {
        let temp = crate::db::testing::TempDb::new();
        let db = Arc::new(temp.reopen());
        let prompt = "x".repeat(4_000);
        client(false)
            .chat(
                &[ChatMessage::user(prompt)],
                &[],
                Some(&user_tokens(db.clone())),
                no_retry(),
            )
            .await
            .unwrap_err();
        let used = db
            .day_tokens("alice", crate::daily_limits::testing::DAY)
            .unwrap();
        assert!(used >= 1_000, "charged {used}");
    }

    const FOUR_HUNDRED_BYTES_AS_TOKENS: u64 = 100;
    const CLOSE_ENOUGH: f64 = 1e-12;

    fn content_line(content: &str) -> String {
        format!(r#"data: {{"choices":[{{"index":0,"delta":{{"content":"{content}"}}}}]}}"#)
    }

    async fn model_streaming(lines: Vec<String>) -> String {
        let body = lines.join("\n") + "\n";
        let app = axum::Router::new().route(
            "/chat/completions",
            axum::routing::post(move || {
                let body = body.clone();
                async move { body }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_reply_that_stops_early_fails_and_pays_for_what_was_streamed() {
        let temp = crate::db::testing::TempDb::new();
        let db = Arc::new(temp.reopen());
        let api_base = model_streaming(vec![content_line(&"x".repeat(400))]).await;
        let client = capped_client_at(api_base, crate::spend::testing::cap(db.clone(), 50.0));
        let tokens = user_tokens(db.clone());
        let messages = [ChatMessage::user("hi")];
        let input_bytes = client.body(&messages, &[], Some(&tokens)).to_string().len();
        let input_tokens = (input_bytes / ESTIMATED_BYTES_PER_TOKEN) as u64;

        let err = client
            .chat(&messages, &[], Some(&tokens), no_retry())
            .await
            .unwrap_err();

        assert_eq!(err.to_string(), UNFINISHED_REPLY_MESSAGE);
        let used = db
            .day_tokens("alice", crate::daily_limits::testing::DAY)
            .unwrap();
        assert_eq!(used as u64, input_tokens + FOUR_HUNDRED_BYTES_AS_TOKENS);
        let spent = db.month_spend(crate::spend::testing::MONTH).unwrap();
        let expected = (input_tokens as f64 * 0.15 + 100.0 * 0.60) / 1_000_000.0;
        assert!((spent - expected).abs() < CLOSE_ENOUGH, "charged {spent}");
    }

    #[test]
    fn a_call_dropped_midway_pays_for_what_was_streamed() {
        let temp = crate::db::testing::TempDb::new();
        let db = Arc::new(temp.reopen());
        let cap = crate::spend::testing::cap(db.clone(), 50.0);
        let client = capped_client(cap.clone());
        let spend_charge = cap
            .charge_estimate(crate::spend::testing::MODEL, 1_000)
            .unwrap();
        let mut call = ChargedCall {
            client: &client,
            user_tokens: None,
            token_charge: None,
            spend_charge: Some(spend_charge),
            estimated_input_tokens: 1_000,
            reply: StreamAccumulator::default(),
        };
        assert!(call.reply.push(&content_line(&"x".repeat(400))).unwrap());

        drop(call);

        let spent = db.month_spend(crate::spend::testing::MONTH).unwrap();
        assert!(
            (spent - 210.0 / 1_000_000.0).abs() < CLOSE_ENOUGH,
            "charged {spent}"
        );
    }

    #[tokio::test]
    async fn a_finish_reason_completes_a_reply_without_a_done_line() {
        let api_base = model_streaming(vec![
            content_line("hi"),
            r#"data: {"choices":[{"index":0,"finish_reason":"stop","delta":{}}]}"#.into(),
        ])
        .await;
        let temp = crate::db::testing::TempDb::new();
        let cap = crate::spend::testing::cap(Arc::new(temp.reopen()), 50.0);

        let turn = capped_client_at(api_base, cap)
            .chat(&[ChatMessage::user("hi")], &[], None, no_retry())
            .await
            .unwrap();

        assert_eq!(turn.text.as_deref(), Some("hi"));
    }

    // bedrock's openai endpoint sends usage in its own chunk after finish_reason
    #[test]
    fn the_usage_chunk_before_done_is_kept() {
        let mut accumulator = StreamAccumulator::default();
        for line in [
            r#"data: {"choices":[{"index":0,"delta":{"content":"hi"}}],"usage":null}"#,
            r#"data: {"choices":[{"index":0,"finish_reason":"stop","delta":{}}],"usage":null}"#,
            r#"data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":34,"total_tokens":1234}}"#,
            "data: [DONE]",
        ] {
            if !accumulator.push(line).unwrap() {
                break;
            }
        }
        assert_eq!(
            accumulator.usage_or_estimate(1),
            Usage {
                prompt_tokens: 1200,
                completion_tokens: 34,
            }
        );
        assert_eq!(accumulator.finish().text.as_deref(), Some("hi"));
    }

    #[test]
    fn thinking_adds_the_template_kwarg_and_qwen_sampling() {
        let body = client(true).body(&[ChatMessage::user("hi")], &[], None);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(body["temperature"], 0.6);
        assert_eq!(body["top_p"], 0.95);
    }

    /// a cloud request must stay byte-identical to before: no template kwargs,
    /// no sampling overrides
    #[test]
    fn without_thinking_the_body_carries_no_extras() {
        let body = client(false).body(&[ChatMessage::user("hi")], &[], None);
        for key in ["chat_template_kwargs", "temperature", "top_p"] {
            assert!(body.get(key).is_none(), "{key} leaked into the body");
        }
    }

    /// feeds a whole sse transcript, stopping at [DONE] like the client does
    fn accumulate(lines: &[&str]) -> Result<Turn> {
        let mut accumulator = StreamAccumulator::default();
        for line in lines {
            if !accumulator.push(line).map_err(|failure| failure.error)? {
                break;
            }
        }
        Ok(accumulator.finish())
    }

    /// llama-server b10052 answering without tools: an opening chunk with a null
    /// content, thinking split into reasoning_content, then the real content
    #[test]
    fn accumulates_a_llama_server_text_response() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}],"object":"chat.completion.chunk"}"#,
            "",
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"reasoning_content":"The user wants"}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"reasoning_content":" one word.\n"}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":"PO"}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":"NG"}}]}"#,
            r#"data: {"choices":[{"finish_reason":"stop","index":0,"delta":{}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert_eq!(turn.text.as_deref(), Some("PONG"));
        assert!(turn.tool_calls.is_empty());
    }

    /// the exact delta sequence llama-server streams for a tool call: id and name
    /// on the first chunk, then the arguments one fragment at a time
    #[test]
    fn assembles_tool_call_arguments_from_fragments() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"reasoning_content":"Call it.\n"}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"id":"WdRbfwqmabBQiIPAe4wSLKYDakX0iL2E","type":"function","function":{"name":"get_weather","arguments":"{"}}]}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"city\":\""}}]}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"Paris"}}]}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\""}}]}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}"#,
            r#"data: {"choices":[{"finish_reason":"tool_calls","index":0,"delta":{}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert_eq!(turn.text, None, "thoughts must not become assistant text");
        assert_eq!(
            turn.tool_calls,
            vec![ToolCall {
                id: "WdRbfwqmabBQiIPAe4wSLKYDakX0iL2E".into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into(),
                },
            }]
        );
    }

    /// hitting SIBYL_MAX_TOKENS mid-answer stops the stream with finish_reason
    /// "length". the half-written answer is still an answer, not a failure, so the
    /// loop carries on with it, and the notice says it is not the whole one.
    #[test]
    fn a_truncated_answer_is_content_not_an_error() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":"The rainfall dataset covers"}}]}"#,
            r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"content":" every county from 19"}}]}"#,
            r#"data: {"choices":[{"finish_reason":"length","index":0,"delta":{}}]}"#,
            "data: [DONE]",
        ])
        .expect("a truncated answer must still parse");
        assert_eq!(
            turn.text.as_deref(),
            Some(
                "The rainfall dataset covers every county from 19\n\n\
                 [This reply was cut off at the model's length limit.]"
            )
        );
        assert!(turn.tool_calls.is_empty());
    }

    /// a tool call cut off by the cap leaves unparseable arguments, which the tool
    /// executor reports back to the model rather than killing the run
    #[test]
    fn a_tool_call_truncated_by_the_cap_still_yields_a_turn() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}"#,
            r#"data: {"choices":[{"finish_reason":"length","index":0,"delta":{}}]}"#,
            "data: [DONE]",
        ])
        .expect("a truncated tool call must still parse");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].function.arguments, r#"{"ci"#);
        assert_eq!(turn.text.as_deref(), Some(CUT_REPLY_NOTICE));
    }

    /// a thinking model can burn its whole budget before writing any content
    #[test]
    fn falls_back_to_reasoning_when_nothing_else_came_back() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"reasoning_content":"Thinking Process:"}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"reasoning_content":" analyze"}}]}"#,
            r#"data: {"choices":[{"finish_reason":"length","index":0,"delta":{}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert_eq!(
            turn.text.as_deref(),
            Some(
                "Thinking Process: analyze\n\n\
                 [This reply was cut off at the model's length limit.]"
            )
        );
    }

    /// the cloud dialect: no reasoning field, whole tool call in one delta
    #[test]
    fn accumulates_a_cloud_shaped_tool_call() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_123","type":"function","function":{"name":"list_datasets","arguments":"{}"}}]}}]}"#,
            r#"data: {"choices":[{"index":0,"finish_reason":"tool_calls","delta":{}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert_eq!(turn.text, None);
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].function.name, "list_datasets");
        assert_eq!(turn.tool_calls[0].function.arguments, "{}");
    }

    #[test]
    fn keeps_two_tool_calls_apart_by_index() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"first","arguments":"{\"x\":"}}]}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"b","type":"function","function":{"name":"second","arguments":"{\"y\":"}}]}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert_eq!(turn.tool_calls.len(), 2);
        assert_eq!(turn.tool_calls[0].function.arguments, r#"{"x":1}"#);
        assert_eq!(turn.tool_calls[1].function.arguments, r#"{"y":2}"#);
    }

    /// llama-server reports a mid-stream failure after already sending a 200
    #[test]
    fn an_error_chunk_fails_the_call() {
        let err = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}"#,
            r#"data: {"error":{"code":500,"message":"Context size has been exceeded.","type":"server_error"}}"#,
        ])
        .unwrap_err();
        assert!(
            err.to_string().contains("Context size has been exceeded"),
            "unhelpful error: {err}"
        );
    }

    #[test]
    fn nothing_after_done_is_read() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"content":"kept"}}]}"#,
            "data: [DONE]",
            r#"data: {"choices":[{"index":0,"delta":{"content":" dropped"}}]}"#,
        ])
        .expect("accumulates");
        assert_eq!(turn.text.as_deref(), Some("kept"));
    }

    #[test]
    fn a_blank_stream_yields_an_empty_turn() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null}}]}"#,
            r#"data: {"choices":[{"index":0,"delta":{"content":"   "}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert_eq!(turn, Turn::default());
    }

    #[test]
    fn a_runaway_tool_call_index_is_refused() {
        let err = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":100000,"id":"x","function":{"name":"boom","arguments":"{}"}}]}}]}"#,
        ])
        .unwrap_err();
        assert!(err.to_string().contains("tool calls"), "wrong error: {err}");
    }

    #[test]
    fn a_nameless_tool_call_is_dropped() {
        let turn = accumulate(&[
            r#"data: {"choices":[{"index":0,"delta":{"content":"hi","tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}"#,
            "data: [DONE]",
        ])
        .expect("accumulates");
        assert!(turn.tool_calls.is_empty());
        assert_eq!(turn.text.as_deref(), Some("hi"));
    }
}
