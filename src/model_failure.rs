use std::time::Duration;

use anyhow::anyhow;
use reqwest::StatusCode;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde_json::Value;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc2822;
use tokio::time::Instant;
use uuid::Uuid;

const MAX_RETRIES: u32 = 3;
const FIRST_WAIT: Duration = Duration::from_secs(1);
const LONGEST_RETRY_AFTER: Duration = Duration::from_secs(30);

// openai answers a spent account with the same 429 as a rate limit
const SPENT_ACCOUNT_CODES: [&str; 6] = [
    "insufficient_quota",
    "credit_balance_exhausted",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
];
const REFUSED_REQUEST_TYPES: [&str; 3] = [
    "invalid_request_error",
    "authentication_error",
    "permission_error",
];

#[derive(Debug)]
pub struct ModelFailure {
    pub error: anyhow::Error,
    temporary: bool,
    retry_after: Option<Duration>,
}

impl From<anyhow::Error> for ModelFailure {
    fn from(error: anyhow::Error) -> Self {
        Self {
            error,
            temporary: false,
            retry_after: None,
        }
    }
}

impl ModelFailure {
    pub fn temporary(error: anyhow::Error) -> Self {
        Self {
            error,
            temporary: true,
            retry_after: None,
        }
    }

    pub fn transport(
        cause: reqwest::Error,
        explain: impl FnOnce(reqwest::Error) -> anyhow::Error,
    ) -> Self {
        Self {
            temporary: cause.is_connect() || !(cause.is_timeout() || cause.is_builder()),
            error: explain(cause),
            retry_after: None,
        }
    }

    pub fn refused(status: StatusCode, headers: &HeaderMap, body: &str) -> Self {
        let spent = serde_json::from_str::<Value>(body)
            .is_ok_and(|body| names_any(&body["error"], &SPENT_ACCOUNT_CODES));
        Self {
            error: anyhow!("model returned {status}: {}", body.trim()),
            temporary: is_temporary(status) && !spent,
            retry_after: retry_after(headers),
        }
    }

    pub fn stream_event(error: &Value) -> Self {
        let detail = error
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| error.to_string(), str::to_string);
        let status = error["code"]
            .as_u64()
            .and_then(|code| u16::try_from(code).ok())
            .and_then(|code| StatusCode::from_u16(code).ok());
        let refused =
            names_any(error, &SPENT_ACCOUNT_CODES) || names_any(error, &REFUSED_REQUEST_TYPES);
        Self {
            error: anyhow!("model stream failed: {detail}"),
            temporary: status.is_none_or(is_temporary) && !refused,
            retry_after: None,
        }
    }

    pub fn wait_before_retry(&self, retries: u32, run_deadline: Instant) -> Option<Duration> {
        let retry_after = self.retry_after.unwrap_or_default();
        if !self.temporary || retries >= MAX_RETRIES || retry_after > LONGEST_RETRY_AFTER {
            return None;
        }
        let longest = FIRST_WAIT * 2u32.pow(retries);
        let wait = retry_after + longest.mul_f64(0.5 + random_fraction() / 2.0);
        (Instant::now() + wait < run_deadline).then_some(wait)
    }
}

fn names_any(error: &Value, names: &[&str]) -> bool {
    ["code", "type"]
        .iter()
        .filter_map(|field| error[field].as_str())
        .any(|name| names.contains(&name))
}

fn is_temporary(status: StatusCode) -> bool {
    status == StatusCode::REQUEST_TIMEOUT
        || status == StatusCode::TOO_MANY_REQUESTS
        || status.is_server_error()
}

fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(seconds) = raw.parse() {
        return Some(Duration::from_secs(seconds));
    }
    // http allows a date here as well as a number of seconds
    let date = OffsetDateTime::parse(raw, &Rfc2822).ok()?;
    Duration::try_from(date - OffsetDateTime::now_utc()).ok()
}

fn random_fraction() -> f64 {
    // the low 32 bits of a v4 uuid are all random
    f64::from(Uuid::new_v4().as_u128() as u32) / f64::from(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn is_retried(failure: &ModelFailure) -> bool {
        let far_away = Instant::now() + Duration::from_secs(900);
        failure.wait_before_retry(0, far_away).is_some()
    }

    fn refused(status: u16, retry_after: Option<&str>, body: &str) -> ModelFailure {
        let mut headers = HeaderMap::new();
        if let Some(value) = retry_after {
            headers.insert(RETRY_AFTER, value.parse().unwrap());
        }
        ModelFailure::refused(StatusCode::from_u16(status).unwrap(), &headers, body)
    }

    #[test]
    fn only_temporary_statuses_are_retried() {
        for status in [408, 429, 500, 502, 503, 504, 529] {
            assert!(is_retried(&refused(status, None, "")), "{status}");
        }
        for status in [400, 401, 403, 404, 413, 422] {
            assert!(!is_retried(&refused(status, None, "")), "{status}");
        }
    }

    #[test]
    fn a_spent_account_is_not_retried_and_a_rate_limit_is() {
        for error in [
            json!({"type": "insufficient_quota", "code": "credit_balance_exhausted"}),
            json!({"type": "billing", "code": "project_spend_limit_exceeded"}),
        ] {
            let body = json!({ "error": error });
            assert!(!is_retried(&refused(429, None, &body.to_string())));
            assert!(!is_retried(&ModelFailure::stream_event(&error)));
        }
        let slow_down = json!({"error": {"type": "rate_limit_error", "code": "slow_down"}});
        assert!(is_retried(&refused(429, None, &slow_down.to_string())));
    }

    #[test]
    fn a_stream_event_follows_its_status_and_type() {
        for error in [
            json!({"message": "Sorry about that!", "type": "server_error", "code": null}),
            json!({"message": "overloaded", "code": 503}),
            json!("the model went away"),
        ] {
            assert!(is_retried(&ModelFailure::stream_event(&error)), "{error}");
        }
        for error in [
            json!({"message": "bad tools", "type": "invalid_request_error"}),
            json!({"message": "no access", "code": 403}),
        ] {
            assert!(!is_retried(&ModelFailure::stream_event(&error)), "{error}");
        }
    }

    #[test]
    fn retry_after_is_waited_out_up_to_the_cap() {
        let far_away = Instant::now() + Duration::from_secs(900);
        let wait = refused(429, Some("30"), "")
            .wait_before_retry(0, far_away)
            .unwrap();
        assert!(wait >= Duration::from_secs(30), "{wait:?}");
        assert!(wait <= Duration::from_secs(31), "{wait:?}");
        assert!(!is_retried(&refused(429, Some("31"), "")));

        let date = |seconds| {
            (OffsetDateTime::now_utc() + time::Duration::seconds(seconds))
                .format(&Rfc2822)
                .unwrap()
                .replace("+0000", "GMT")
        };
        let wait = refused(503, Some(&date(20)), "")
            .wait_before_retry(0, far_away)
            .unwrap();
        assert!(wait >= Duration::from_secs(18), "{wait:?}");
        assert!(!is_retried(&refused(503, Some(&date(3600)), "")));
    }

    #[test]
    fn waits_grow_and_end_after_the_last_retry() {
        let far_away = Instant::now() + Duration::from_secs(900);
        let failure = refused(503, None, "");
        for (retries, longest) in [(0, 1), (1, 2), (2, 4)] {
            let longest = Duration::from_secs(longest);
            let wait = failure.wait_before_retry(retries, far_away).unwrap();
            assert!(
                wait >= longest / 2 && wait <= longest,
                "{retries}: {wait:?}"
            );
        }
        assert!(failure.wait_before_retry(3, far_away).is_none());
    }

    #[test]
    fn a_wait_past_the_run_deadline_is_refused() {
        let soon = Instant::now() + Duration::from_secs(5);
        assert!(
            refused(503, Some("1"), "")
                .wait_before_retry(0, soon)
                .is_some()
        );
        assert!(
            refused(503, Some("6"), "")
                .wait_before_retry(0, soon)
                .is_none()
        );
    }
}
