# Atlas API (Java / Spring Boot)

The public REST API of Atlas and its security boundary. It owns accounts, password hashing,
JWTs, request validation and uploads. It passes queries, ingestion and conversation listings
to the Python pipeline ([`../app`](../app/README.md)) over gRPC, and turns the pipeline's
errors into HTTP responses. The Java service itself has no RAG logic.

```text
web frontend ──REST──▶ this API (:8080) ──gRPC + service token──▶ Python pipeline (127.0.0.1:50051)
                            │
                            └── PostgreSQL: user_table (Flyway)
```

[← Project README](../../README.md) · [Backend reference: settings, REST API, security](../BACKEND.md) ·
[Web frontend](../../frontend/web_frontend/README.md) · [Python pipeline](../app/README.md)

## Stack

Java 21, Spring Boot 4 (Web MVC, Security with an OAuth2 resource server for JWTs, JDBC,
Validation, Actuator), Flyway, PostgreSQL, grpc-java with protobuf (bindings generated from
[`../proto`](../proto/atlas/v1/atlas_service.proto) at build time), BouncyCastle Argon2id,
and Bucket4j with Caffeine for rate limits.
Tests use JUnit 5, Testcontainers PostgreSQL and an in-process fake gRPC pipeline.

## Endpoints

| Method and path | Auth | Purpose |
|---|---|---|
| `POST /register` | public | Create an account |
| `POST /login` | public | Exchange email and password for a Bearer JWT |
| `POST /query` | Bearer | Ask a question in a new or existing conversation |
| `POST /ingest` | Bearer | Upload documents (multipart `files`), private to the uploader |
| `GET /conversations` | Bearer | The caller's conversations, most recently active first, paged |
| `GET /conversations/{id}/exchanges` | Bearer | One conversation's questions and answers, oldest first, paged |
| `/coding/**` (37 routes) | Bearer | The Coding section: settings and model switching, write-only API keys, the local model download, granted folders, workspaces, files and search, coding conversations, async turns and their events, and changeset Apply/Discard/Undo. Each route relays one `CodingService` RPC |
| `GET /actuator/health` | public | Whether the Java service is up |

[`../BACKEND.md`](../BACKEND.md#rest-api) has the request and response bodies, every status
code and the error format. [`../BACKEND.md#coding`](../BACKEND.md#coding) has the Coding routes, the
RPC each one maps to, and its error codes. Java never calls a model provider: it validates each
body against a per-route allowlist (identity fields such as `userId` are refused, because the
caller is always the token's subject), and relays the request to Python.

## Running

Prerequisites: JDK 21, the PostgreSQL database set up for the pipeline (see the
[project README](../../README.md#1-database)), and the Python pipeline running
(`main.py serve`).

```bash
source ~/.config/atlas/secrets.env     # ATLAS_JWT_SECRET and ATLAS_GRPC_SERVICE_TOKEN, shared with Python
./mvnw spring-boot:run                 # or: ./mvnw package && java -jar target/atlas-*.jar
```

- **Required:** both `ATLAS_JWT_SECRET` and `ATLAS_GRPC_SERVICE_TOKEN`. The service refuses
  to start without them.
- **Same token:** the token must be the same value the Python server was started with, or
  every pipeline call fails with `BACKEND_UNAVAILABLE`.
- **Database settings:** read from the `DB_*` keys in `../app/.env`. Override them with
  `ATLAS_DB_URL`, `ATLAS_DB_USER` and `ATLAS_DB_PASSWORD`, or point `ATLAS_ENV_FILE`
  elsewhere.
- **Port:** the default is `8080`. Set `ATLAS_HTTP_PORT=8081` if something else holds 8080.
- **CORS:** allows `http://localhost:5173` and `http://localhost:3000` by default. Change it
  with `ATLAS_ALLOWED_ORIGINS`.
- **Other settings** (deadlines, TLS or mTLS to the pipeline, the Argon2 work factor, upload
  and rate limits) are listed in [`../BACKEND.md`](../BACKEND.md#configuration).

The default values are in
[`src/main/resources/application.properties`](src/main/resources/application.properties).

On first start Flyway creates `user_table` (see
[`V1__create_user_table.sql`](src/main/resources/db/migration/V1__create_user_table.sql)).
It records its history in `atlas_flyway_history` and never runs `clean`.

## Code layout (`src/main/java/com/fyp/atlas`)

| Package | Contents |
|---|---|
| `controller/` | `AuthController` (register, login), `PipelineController` (query, ingest), `ConversationController` (listings), `CodingController` (`/coding/**`) |
| `service/` | Business logic: `AuthService`, `QueryService`, `IngestService`, `ConversationService`, `UploadValidator` (type, size and content checks), and `QResponseHandler` (checks the pipeline's answer and builds the REST body) |
| `grpc/` | `AtlasGrpcClient` (deadlines, service token), `CodingGrpcClient` (the `CodingService` stub on the same channel), `GrpcChannelConfig` (plaintext, TLS or mTLS), `GrpcErrorTranslator` (gRPC status and `atlas-error-code` → `ApiException`), `CodingErrorTranslator` (keeps the coding layer's specific code and safe message; a rejected provider key is never a 401) |
| `coding/` | `ProtoMaps` (coding responses as lowerCamel JSON, every field present), `CodingBody` (per-route body allowlists) |
| `security/` | `SecurityConfig`, `JwtTokenService` (HS256), `PasswordConfig` (Argon2id), `RateLimiter`, and the JSON 401/403 handlers |
| `exception/` | `ErrorCode`, `ApiException`, `CodingApiException` (a coding code with its own HTTP status), and `GlobalExceptionHandler`, which gives every error one JSON shape |
| `web/` | `RequestCorrelationFilter`: accepts or creates `X-Request-Id` and passes it on to Python; `CodingNoStoreFilter`: `Cache-Control: no-store` on every `/coding` response |
| `dto/`, `entity/`, `repository/` | Request and response records, `UserAccount`, and `UserRepository` |
| `config/` | `AtlasProperties` (typed, validated `atlas.*` settings) and the clock |

## Tests

```bash
./mvnw test
```

- **Docker required:** Testcontainers starts a throwaway PostgreSQL, so the tests never touch
  the database in `../app/.env`.
- **Fake pipeline:** an in-process fake gRPC pipeline (`support/FakePipeline`) stands in for
  Python, and `support/FakeCodingService` stands in for its coding layer on the same in-process server.
- **Coverage:** authentication, the query, ingest and conversation endpoints, the gRPC
  boundary (deadlines, error translation, the service token), JWTs, password hashing, rate
  limits, upload rules and the migration. For Coding (`CodingIntegrationTest`,
  `CodingErrorTranslatorTest`):
  - 401 without a token, and the caller taken from the JWT;
  - identity and unknown fields refused before Python;
  - field mapping, a malformed id answered like an unknown one, and write-only keys (absent from
    responses and logs);
  - error codes, messages and `Retry-After`, and internal failures kept generic;
  - `no-store`, CORS for PUT and DELETE, the zip export, and 64-bit numbers.

To test against the real pipeline, start both services and run the end-to-end driver:

```bash
cd ../app && uv run --no-sync python scripts/backend_e2e.py --base-url http://localhost:8080
```

It creates throwaway `e2e_*` users and one small private document. The Coding section has its
own driver, which needs no running services: it starts a throwaway PostgreSQL container, a
coding-only Python server and this jar, and removes them afterwards.

```bash
./mvnw -o package -DskipTests && cd ../app && uv run --no-sync python scripts/coding_e2e.py --launch
```
