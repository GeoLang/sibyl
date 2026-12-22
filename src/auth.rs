//! Who a request acts as.
//!
//! Platform JWTs are HS256 over `{sub, exp, ...}`, the shape ptolemy mints and
//! every other service validates, so one `PLATFORM_JWT_SECRET` covers sibyl too.
//!
//! The verified `sub` is the session owner. With no secret there is no owner and
//! every session is reachable by anyone who can reach the port, which takes
//! `SIBYL_ALLOW_UNAUTHENTICATED` to say so in writing.

use anyhow::{Result, bail};
use axum::Json;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use platform_auth::{TokenAuthority, check_signing_secret, verify_token};
use serde_json::json;

pub const SECRET_ENV: &str = "PLATFORM_JWT_SECRET";
pub const UNAUTHENTICATED_ENV: &str = "SIBYL_ALLOW_UNAUTHENTICATED";

const ADMIN_ROLE: &str = "admin";

const TRUTHY: [&str; 4] = ["1", "true", "yes", "on"];

pub fn truthy(value: Option<String>) -> bool {
    value.is_some_and(|value| TRUTHY.contains(&value.trim().to_ascii_lowercase().as_str()))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AuthError {
    Missing,
    Invalid,
    NotAdmin,
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // the reason is not echoed back: separating "expired" from "bad
            // signature" helps an attacker more than a caller
            Self::Missing => f.write_str("missing bearer token"),
            Self::Invalid => f.write_str("invalid or expired token"),
            Self::NotAdmin => f.write_str("this needs the admin role"),
        }
    }
}

impl IntoResponse for AuthError {
    fn into_response(self) -> Response {
        let status = match self {
            Self::Missing | Self::Invalid => StatusCode::UNAUTHORIZED,
            Self::NotAdmin => StatusCode::FORBIDDEN,
        };
        (status, Json(json!({ "error": self.to_string() }))).into_response()
    }
}

pub enum Auth {
    Platform(String),
    Unauthenticated,
}

impl std::fmt::Debug for Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Platform(_) => "Auth::Platform",
            Self::Unauthenticated => "Auth::Unauthenticated",
        })
    }
}

impl Auth {
    pub fn new(secret: Option<String>, allow_unauthenticated: bool) -> Result<Self> {
        match secret {
            Some(secret) => {
                let secret = secret.trim();
                check_signing_secret(SECRET_ENV, secret)?;
                Ok(Self::Platform(secret.to_string()))
            }
            None if allow_unauthenticated => Ok(Self::Unauthenticated),
            None => bail!(
                "{SECRET_ENV} is not set. Set it to the shared platform secret, or set \
                 {UNAUTHENTICATED_ENV}=1 to leave every session readable and writable by \
                 anyone who can reach this port."
            ),
        }
    }

    pub fn unauthenticated(&self) -> bool {
        matches!(self, Self::Unauthenticated)
    }

    /// the subject a request acts as. None is the whole population when the
    /// gate is off, not "some caller with no name"
    pub fn subject(&self, token: Option<&str>) -> Result<Option<String>, AuthError> {
        let secret = match self {
            Self::Unauthenticated => return Ok(None),
            Self::Platform(secret) => secret,
        };
        let (subject, _role) = platform_subject_and_role(secret, token)?;
        Ok(Some(subject))
    }

    pub fn require_admin(&self, token: Option<&str>) -> Result<(), AuthError> {
        let secret = match self {
            Self::Unauthenticated => return Ok(()),
            Self::Platform(secret) => secret,
        };
        let (_subject, role) = platform_subject_and_role(secret, token)?;
        if role.as_deref() != Some(ADMIN_ROLE) {
            return Err(AuthError::NotAdmin);
        }
        Ok(())
    }
}

fn platform_subject_and_role(
    secret: &str,
    token: Option<&str>,
) -> Result<(String, Option<String>), AuthError> {
    let token = token.ok_or(AuthError::Missing)?;
    let verified = verify_token(token, secret).map_err(|_| AuthError::Invalid)?;
    match verified.authority {
        TokenAuthority::Platform { role } => Ok((verified.sub, role)),
        // geolang's executor runs caller-written code with tool tokens
        TokenAuthority::Tool { .. } => Err(AuthError::Invalid),
    }
}

pub fn bearer(headers: &HeaderMap) -> Option<&str> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = value.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    Some(token.trim()).filter(|token| !token.is_empty())
}

#[cfg(test)]
pub mod testing {
    use jsonwebtoken::{EncodingKey, Header, encode};
    use serde_json::json;

    pub const SECRET: &str = "test-platform-secret-at-least-32-chars";

    pub fn token_for(subject: &str) -> String {
        token_expiring(subject, 3_000_000_000)
    }

    pub fn token_expiring(subject: &str, exp: i64) -> String {
        signed(json!({ "sub": subject, "exp": exp, "role": "editor" }))
    }

    pub fn admin_token_for(subject: &str) -> String {
        signed(json!({ "sub": subject, "exp": 3_000_000_000i64, "role": "admin" }))
    }

    pub fn signed(claims: serde_json::Value) -> String {
        encode(
            &Header::default(),
            &claims,
            &EncodingKey::from_secret(SECRET.as_bytes()).unwrap(),
        )
        .expect("signing a test token")
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{SECRET, admin_token_for, signed, token_expiring, token_for};
    use super::*;

    #[test]
    fn only_an_admin_token_passes_the_admin_check() {
        let auth = platform();
        assert_eq!(auth.require_admin(Some(&admin_token_for("owner"))), Ok(()));
        assert_eq!(
            auth.require_admin(Some(&token_for("user-1"))),
            Err(AuthError::NotAdmin)
        );
        assert_eq!(auth.require_admin(None), Err(AuthError::Missing));
        let admin_tool = signed(json!({
            "sub": "owner",
            "exp": 3_000_000_000i64,
            "role": "admin",
            "token_use": "tool",
        }));
        assert_eq!(
            auth.require_admin(Some(&admin_tool)),
            Err(AuthError::Invalid)
        );
        assert_eq!(Auth::new(None, true).unwrap().require_admin(None), Ok(()));
    }

    #[test]
    fn a_non_string_role_is_an_invalid_token() {
        let numeric_role = signed(json!({ "sub": "user-1", "exp": 3_000_000_000i64, "role": 7 }));
        assert_eq!(
            platform().require_admin(Some(&numeric_role)),
            Err(AuthError::Invalid)
        );
    }

    fn platform() -> Auth {
        Auth::new(Some(SECRET.into()), false).unwrap()
    }

    #[test]
    fn a_missing_secret_is_a_startup_error_unless_it_was_waived() {
        let err = Auth::new(None, false).unwrap_err().to_string();
        assert!(err.contains(SECRET_ENV), "{err}");
        assert!(err.contains(UNAUTHENTICATED_ENV), "{err}");
        assert!(Auth::new(None, true).unwrap().unauthenticated());
        assert!(!platform().unauthenticated());
    }

    #[test]
    fn a_blank_or_short_secret_is_a_startup_error_even_when_waived() {
        for allow_unauthenticated in [false, true] {
            let refusal = |secret: &str| {
                Auth::new(Some(secret.into()), allow_unauthenticated)
                    .unwrap_err()
                    .to_string()
            };
            for blank in ["", " ".repeat(32).as_str()] {
                assert_eq!(
                    refusal(blank),
                    "PLATFORM_JWT_SECRET is empty or only whitespace"
                );
            }
            assert_eq!(
                refusal(&"s".repeat(31)),
                "PLATFORM_JWT_SECRET is 31 bytes, need at least 32"
            );
            let accepted = Auth::new(Some("s".repeat(32)), allow_unauthenticated).unwrap();
            assert!(!accepted.unauthenticated());
        }
    }

    #[test]
    fn the_waiver_takes_a_written_yes() {
        for yes in ["1", "true", "YES", " on "] {
            assert!(truthy(Some(yes.into())), "{yes}");
        }
        for no in ["", "0", "false", "  "] {
            assert!(!truthy(Some(no.into())), "{no}");
        }
        assert!(!truthy(None));
    }

    #[test]
    fn a_signed_token_names_the_subject() {
        let auth = platform();
        assert_eq!(
            auth.subject(Some(&token_for("user-1"))).unwrap().as_deref(),
            Some("user-1")
        );
    }

    #[test]
    fn a_bad_token_is_refused_and_a_missing_one_says_so() {
        let auth = platform();
        assert_eq!(auth.subject(None), Err(AuthError::Missing));
        assert_eq!(auth.subject(Some("not-a-jwt")), Err(AuthError::Invalid));

        let forged = jsonwebtoken::encode(
            &jsonwebtoken::Header::default(),
            &serde_json::json!({ "sub": "user-1", "exp": 3_000_000_000i64 }),
            &jsonwebtoken::EncodingKey::from_secret(b"another-secret-entirely-not-ours").unwrap(),
        )
        .unwrap();
        assert_eq!(auth.subject(Some(&forged)), Err(AuthError::Invalid));
    }

    #[test]
    fn an_expired_token_is_refused() {
        let auth = platform();
        let stale = token_expiring("user-1", 1_000_000_000);
        assert_eq!(auth.subject(Some(&stale)), Err(AuthError::Invalid));
    }

    /// a token with no subject owns nothing, so it cannot stand in for a caller
    #[test]
    fn a_subjectless_token_is_refused() {
        let auth = platform();
        let anonymous = jsonwebtoken::encode(
            &jsonwebtoken::Header::default(),
            &serde_json::json!({ "sub": "", "exp": 3_000_000_000i64 }),
            &jsonwebtoken::EncodingKey::from_secret(SECRET.as_bytes()).unwrap(),
        )
        .unwrap();
        assert_eq!(auth.subject(Some(&anonymous)), Err(AuthError::Invalid));
    }

    /// geolang mints these for its own tool boundary and hands them to the
    /// executor, which runs caller-written code
    #[test]
    fn a_scoped_tool_token_is_not_a_session_bearer() {
        let tool = signed(json!({
            "sub": "user-1",
            "exp": 3_000_000_000i64,
            "token_use": "tool",
            "scope": ["ptolemy:write"],
        }));
        assert_eq!(platform().subject(Some(&tool)), Err(AuthError::Invalid));
    }

    /// the marker says the token is for geolang's `/mcp` door, not this one
    #[test]
    fn an_mcp_token_is_not_a_session_bearer() {
        let mcp = signed(json!({
            "sub": "user-1",
            "exp": 3_000_000_000i64,
            "geolang_use": "mcp",
            "source_role": "editor",
        }));
        assert_eq!(platform().subject(Some(&mcp)), Err(AuthError::Invalid));
    }

    /// agora mints these for its sensor ingest socket, signed with the same
    /// platform secret and carrying no role
    #[test]
    fn an_agora_feed_token_is_not_a_session_bearer() {
        let feed = signed(json!({
            "sub": "3f2a6c1e-0b7d-4c3a-9a1f-2d5e8b4c7a90",
            "exp": 3_000_000_000i64,
            "doc": "9c4b1d7e-5a2f-4e8b-b3c6-1f0a7d9e2c48",
            "agora_use": "feed",
        }));
        assert_eq!(platform().subject(Some(&feed)), Err(AuthError::Invalid));
    }

    #[test]
    fn with_the_gate_off_nobody_owns_anything() {
        let auth = Auth::new(None, true).unwrap();
        assert_eq!(auth.subject(None).unwrap(), None);
        assert_eq!(auth.subject(Some(&token_for("user-1"))).unwrap(), None);
    }

    #[test]
    fn the_bearer_scheme_is_read_case_insensitively() {
        let mut headers = HeaderMap::new();
        assert_eq!(bearer(&headers), None);

        headers.insert(header::AUTHORIZATION, "bearer abc".parse().unwrap());
        assert_eq!(bearer(&headers), Some("abc"));
        headers.insert(header::AUTHORIZATION, "Bearer  abc ".parse().unwrap());
        assert_eq!(bearer(&headers), Some("abc"));
        headers.insert(header::AUTHORIZATION, "Basic abc".parse().unwrap());
        assert_eq!(bearer(&headers), None);
        headers.insert(header::AUTHORIZATION, "Bearer ".parse().unwrap());
        assert_eq!(bearer(&headers), None);
    }
}
