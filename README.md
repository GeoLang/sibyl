# sibyl

Sibyl runs an LLM agent loop as a service. It calls OpenAI-compatible models,
dispatches tools over HTTP, stores session history in SQLite and streams
events as NDJSON. [GeoLang](https://github.com/GeoLang/geolang) supplies the
tool catalogue and executes calls in the platform.

## Run

The GeoLang standalone Compose stack starts Sibyl alongside the tool service.
For a standalone Sibyl process, set `PLATFORM_JWT_SECRET`,
`GEOLANG_URL` to the reachable tool service, and `SIBYL_DB_PATH` to a writable
database path. Configure a [model provider](docs/reference.md#model-profiles),
then run `cargo run` from this checkout.

In another terminal, list the model profiles the service can use:

```sh
curl -fsS http://127.0.0.1:8090/models | jq '.profiles[] | {id, available}'
```

## API

See the [HTTP endpoints and event format](docs/reference.md#api).

## Documentation

- [Environment variables and authentication](docs/reference.md#env)
- [Docker setup](docs/reference.md#run) and [local model setup](docs/reference.md#local-model)
- [How long sessions are kept](docs/reference.md#how-long-sessions-are-kept)
- [Session memory](docs/reference.md#session-memory)
