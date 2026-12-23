# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.3.0] - 2026-12-22

- 2026-12-22: **sessions are deleted 90 days after their newest message.**
  Chats, tool results and saved facts were kept forever unless someone deleted
  the session. The check runs at startup and once a day, and includes the active
  session. Daily token counts and monthly spend are kept.
- 2026-12-22: **a temporary model failure no longer ends the run.** A model
  call is sent again after a failed connection, a 408, 429 or 5xx answer, an
  error event in the stream or a stream that stops early. There are up to three
  retries, with random waits of up to 1, 2 and 4 seconds on top of a
  `Retry-After` of at most 30 seconds. A 400, 401 or 403, a spent provider
  account and sibyl's own spend and token limits still end the run at once.

## [0.2.0] - 2026-12-22

### Security

- 2026-12-22: sibyl refuses to start when `PLATFORM_JWT_SECRET` is set but blank
  or under 32 bytes, with or without `SIBYL_ALLOW_UNAUTHENTICATED`. A short one
  was accepted, and a blank one counted as unset.
- 2026-12-17: **crates with security advisories are updated**, among them
  rustls, which model calls use, and the bundled SQLite. CI now fails on a new
  advisory. Building needs Rust 1.89.
- 2026-11-04: **token checks moved to `platform-auth`.** Token verification
  now uses the shared crate. These signed tokens used to pass and now answer
  401: one whose `name` is a number, boolean, array or object, one with a
  fractional `exp`, one with a non-string `aud`, and one with a `token_use`,
  `agora_use` or `geolang_use` claim set to null.
- 2026-09-24: **per-user monthly token allowance.** One person with many
  accounts could spend the shared `SIBYL_MONTHLY_SPEND_LIMIT_USD` on daily
  allowances alone and stop chat for everyone until the next month.
  `SIBYL_TOKENS_PER_USER_PER_MONTH` caps one platform user's prompt plus
  completion tokens per UTC calendar month, summed from the daily totals in
  sibyl.db. It applies to users only: an `admin` bearer has no monthly cap.
  Unset means no monthly cap, and with the gate off it does not apply.
- 2026-09-24: **chat messages and history have a size limit.** `POST /runs`
  stored a `message` of up to 2 MB before any token check, and every model
  call read the whole history after the summary. A `message` or a
  `POST /sessions/{id}/messages` content over 32768 bytes is now a 400 and
  nothing is stored. A model call reads at most the newest 200 messages after
  the summary, and a request holding all 200 is summarized like one over
  100000 tokens.
- 2026-09-23: **each user picks their own model.** `PUT /model` took no
  bearer and switched the one active profile for every user, so anyone could
  move the whole deployment onto a slow or costly model. It now needs a
  platform bearer when the gate is on and stores the choice against the
  caller's `sub`. `PUT /model/default`, `admin` only, moves the default.
  `GET /models` takes an optional bearer, reports the caller's profile as
  `active`, and adds `default` and `locked`. A run without `profile` uses the
  caller's choice while it is available, else the default.
- 2026-09-23: **the model can be locked.** With `SIBYL_LOCKED_PROFILE` set,
  every run uses that profile, a run pinning another one is a 400, and
  `PUT /model` and `PUT /model/default` answer 409. Startup fails when the id
  names no available profile.
- 2026-09-23: **per-user daily limits.** `SIBYL_RUNS_PER_USER_PER_DAY` caps the
  runs one platform user starts per UTC day, and a refused run ends its stream
  with an `error` event and is not counted. `SIBYL_TOKENS_PER_USER_PER_DAY`
  caps their prompt plus completion tokens, charged like the spend cap on
  every model call of a run, the summary call included. Both totals are rows
  in sibyl.db, so a restart keeps them. With the gate off neither applies.
  `SIBYL_RUNS_PER_ADMIN_PER_DAY` and `SIBYL_TOKENS_PER_ADMIN_PER_DAY` give an
  `admin` bearer its own, higher limits for eval sweeps, and fall back to the
  user values when unset.
- 2026-09-23: **provider settings need the admin role.** `PUT /model/cloud`,
  `PUT /model/providers` and `DELETE /model/providers/{id}` accepted any
  platform user, so a viewer could point the shared cloud provider at their
  own host and receive the stored key and every user's chat with the next run.
  They now answer 403 to anything but an `admin` bearer, and moving a
  provider to a new base drops its stored key.

### Fixed

- 2026-12-21: **a chat stopped during a tool call can be used again.** The
  stored call had no result, and the OpenAI API answers 400 to such a history.
  Each unanswered call now gets an interrupted result when the history is read,
  and a note stored between a call and its result is placed after the result.
- 2026-12-17: a plan of about 30 steps opened no plan panel, so it could not be
  approved. Tool results over 20000 characters were cut before the viewer got
  them. Only the copy the model reads is cut now.
- 2026-12-17: a reply whose connection closed early was shown as a finished
  answer, with part of the text or none. The run now ends with an error. A reply
  cut off by `SIBYL_MAX_TOKENS` ends with a notice.
- 2026-12-17: a model call that was stopped or failed partway was charged for its
  input only. The output streamed so far now counts in the monthly spend and in
  the user's daily and monthly tokens.

### Changed

- 2026-09-16: two README corrections. The API section said `/models`, `/model`
  and `/health` carry no gate, which reads as the whole `/model` family:
  `PUT /model/cloud`, `PUT /model/providers` and `DELETE /model/providers/{id}`
  all check a platform bearer, and only `GET /models`, `PUT /model` and
  `GET /health` do not. The liquid link pointed at a repository that answers
  404, so it is now plain text.

### Added

- 2026-09-23: **monthly model spend cap.** With `SIBYL_MONTHLY_SPEND_LIMIT_USD`
  and `SIBYL_MODEL_PRICES` set, every model call asks for
  `stream_options.include_usage`, charges its input estimate before the call
  and the reported cost after it, and is refused with "The model budget for
  this month is used up" once the UTC month's total reaches the limit. The
  total is a `model_spend` row in sibyl.db, so a restart keeps it.
- 2026-09-01: **a run can leave named tools out.** `POST /runs` takes
  `without_tools`, a list of tool names the model is not offered on that run.
  geolang sends the agent tools its viewer catalogue supersedes, since a model
  given both `terrain_profile` and `analysis.terrain_profile` took the tool
  every time whatever the prompt said.
- 2026-09-01: **a second local server from env.** `SIBYL_LOCAL2_API_BASE` and
  `SIBYL_LOCAL2_MODELS` seed a `local2` provider alongside `local`, with the
  same paired-or-neither check, trailing slash trim, missing `Authorization`
  header and reachability probe. Its profiles read `local2:<model>`, and
  startup logs one unauthenticated line per local server.
- 2026-08-28: **any number of cloud APIs and local servers.** Each is a named
  provider with its own base, optional key and model list. Env still seeds the
  `cloud` and `local` providers. `PUT /model/providers` adds or updates one,
  `DELETE /model/providers/{id}` removes one, and `PUT /model/cloud` still
  rewrites the `cloud` provider. `GET /models` includes a `providers` array
  (base and `has_key`, never the key).
- 2026-08-28: **cloud credentials can be rewritten at runtime.** `PUT /model/cloud`
  takes optional `base`, `key` and `models`, stores them in sqlite (overriding
  env on the next start), rebuilds the cloud profiles and switches to the first
  new one. The route needs a platform bearer when the gate is on. `GET /models`
  now includes `cloud.base`, `cloud.models`, `cloud.has_key` and
  `local_reachable`, never the key, and marks a local profile unreachable when
  a short `GET {base}/models` probe fails, so a turned-off host is a 409 rather
  than a hung chat. `SIBYL_CLOUD_API_KEY` is no longer required to start: with
  neither a key nor a local server the cloud profiles are listed unavailable
  and a run tells you to pick a model in Settings.

### Changed

- 2026-08-29: **a call repeated with the same result stops the run.** The
  repeat guard used to count only identical failures. A tool called three
  times in a row with the same arguments and the same result now aborts the
  run too, so a model that keeps re-issuing a call that already did its job
  cannot burn the budget.
- 2026-08-29: **a failed run leaves a closing note in the session.** When the
  model call or a tool fails partway, sibyl appends an assistant message
  "I could not finish: <error>" before ending the stream, so the next prompt
  reads the earlier request as closed instead of finishing it unasked.
- 2026-08-29: **a down local host fails the run instead of switching to cloud.**
  `client_for_run` used to activate the first cloud profile and persist it when
  the active local host did not answer, so a prompt meant for a local model
  went to the cloud API. Now the run fails with the same message the chat shows
  and the active profile stays put.
- 2026-08-26: **one switchable profile per model, on a cloud server and a local
  one**. `XAI_API_KEY`, `SIBYL_API_BASE` and `SIBYL_MODEL` are gone, replaced by
  `SIBYL_CLOUD_API_KEY`, `SIBYL_CLOUD_API_BASE` (default `https://api.x.ai/v1`),
  `SIBYL_CLOUD_MODELS` (default `grok-4-1-fast-reasoning`),
  `SIBYL_LOCAL_API_BASE` and `SIBYL_LOCAL_MODELS`. The two model lists are comma
  separated and give one profile per entry, so the cloud server is no longer
  pinned to x.ai and a local llama-server in router mode can serve several
  models at once. A profile id is now `<server>:<model>` and its label is
  `<model> (<server>)`, and `GET /models` carries a new `server` field of
  `cloud` or `local`, listing local profiles first. A stored `active_model` of
  `cloud` or `local` from an older build no longer names anything and falls back
  to the default profile, the first local one or else the first cloud one.
  Cloud profiles are listed even with no key, marked unavailable, so a viewer
  can grey them out. Setting `SIBYL_LOCAL_API_BASE` without `SIBYL_LOCAL_MODELS`
  or the other way round fails startup naming both, and so does having neither
  a key nor a local base. `SIBYL_THINKING` still reaches local profiles only and
  the cloud key still never goes to the local server.

- 2026-08-25: **an agora feed token is refused as a session bearer**. `subject`
  already rejected `token_use` and `geolang_use`, and now rejects `agora_use`
  with any value. agora mints a long lived feed token signed with the same
  `PLATFORM_JWT_SECRET` and carrying no `role`, so before this it opened
  sessions owned by the feed's uuid.

- 2026-08-25: **jsonwebtoken 9 to 11 on the `aws_lc_rs` backend**, the same
  crypto crate reqwest's rustls already pulls in. Only HS256 `encode`,
  `decode`, `from_secret` and `Validation::default()` are used, and 11 keeps
  `validate_aud` on by default, so a token carrying `aud` is still refused.

### Added

- 2026-08-25: **a run can name the map the asker is looking at**. `POST /runs`
  takes an optional `document`, and every tool call of that run carries it as
  `X-Agora-Document` beside the bearer, so a tool that reads a live map answers
  about the one on screen. Absent or empty sends no header.

- 2026-08-25: **sessions have an owner**. sibyl reads `PLATFORM_JWT_SECRET`, the
  same HS256 platform secret every other service validates with, and refuses to
  start without it unless `SIBYL_ALLOW_UNAUTHENTICATED` is set to `1`, `true`,
  `yes` or `on`, which logs one line saying sessions are unowned. The verified
  `sub` of the bearer owns every session that caller creates: it is stored in a
  new nullable `subject` column, added by an idempotent `ALTER TABLE` on open.
  `GET /sessions` lists only the caller's own, and the active session is per
  subject, so creating or activating one no longer switches the session someone
  else is reading. `activate`, `rename`, `delete` and `POST
  /sessions/{id}/messages` answer 404 for a session belonging to another
  subject, the same answer a missing id gets, so ids cannot be probed. `POST
  /runs` takes the subject from `user_token`: a run with no `thread_id` uses the
  caller's own active session, and a `thread_id` naming someone else's session
  fails as not found. Every `/sessions` route and `/runs` answer 401 with
  `{"error": ...}` when the token is missing or invalid. Sessions written before
  the column keep a NULL subject and are reachable only with the gate off.
  A token carrying `token_use` or `geolang_use` is refused: those are geolang's
  scoped tool credential and its `/mcp` token, and the executor that runs
  caller-written code holds the tool ones.
