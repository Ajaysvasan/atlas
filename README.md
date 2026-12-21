# Atlas

**A local, project-aware memory and retrieval assistant.**

Chat assistants forget earlier discussion once a conversation outgrows the context window,
and most retrieval-augmented (RAG) systems only look up documents. They don't remember the
conversations themselves. Many also depend on cloud vector databases and hosted models.

Atlas answers questions from your own documents and from a long-term memory of your
conversations, and everything runs on your machine:

- **Hierarchical memory.** Conversations are organised as Topic → Project → Conversation →
  Snapshot. Each query is routed to the right project, and older turns are summarised rather
  than dropped.
- **Retrieval.** Documents are chunked, embedded and stored in PostgreSQL (pgvector) and a
  DiskANN index (exact nearest-neighbour search on platforms DiskANN has no build for). Passages are re-ranked and checked for sufficiency, and missing knowledge
  can be fetched from a list of trusted sources.
- **Reasoning.** A thinking layer (plan, jobs, critique) runs before generation, all on one
  local model, Qwen2.5-3B-Instruct (GGUF, run by llama.cpp).
- **Multi-user web app.** Accounts, private uploads and per-user conversation history are
  served through a REST API and a React frontend.
- **Coding.** A repository-aware coding assistant: it reads and searches a workspace and proposes
  edits as diffs, and you apply, discard or undo each one. It runs on a local Qwen2.5-Coder 3B
  model (downloaded only when you ask) or on your own Anthropic, OpenAI or Gemini key. It never
  runs code or shell commands.

## Architecture

```text
Browser ──REST/JSON──▶ Java Spring Boot API ──gRPC──▶ Python pipeline ──▶ PostgreSQL + pgvector,
(React, :5173)         (backend/atlas, :8080)         (backend/app, :50051)   SQLite, DiskANN, model
```

| Part | Role |
|---|---|
| **Web frontend** | Sign up, sign in, ask questions, browse conversation history, upload documents, and the Coding section. It talks only to the Java API. |
| **Java API** | The public REST API and the security boundary: accounts, Argon2id passwords, JWTs, request validation, uploads, and HTTP error mapping. |
| **Python pipeline** | All the intelligence: decomposition, memory, retrieval, thinking, generation and ingestion, plus the coding layer (`backend/app/coding_layer/`), which is the only part that talks to model providers. It is also usable on its own through a CLI. |
| **Contract** | [`backend/proto/atlas/v1/atlas_service.proto`](backend/proto/atlas/v1/atlas_service.proto). The two backends share a service token, so Python only trusts calls from the Java API. |

## Documentation

| Read this | For |
|---|---|
| [`frontend/web_frontend/README.md`](frontend/web_frontend/README.md) | The React + Tailwind web app: setup, scripts, structure, design |
| [`backend/atlas/README.md`](backend/atlas/README.md) | The Java Spring Boot API: setup, packages, tests |
| [`backend/app/README.md`](backend/app/README.md) | The Python pipeline. Each module directory has its own README. |
| [`backend/BACKEND.md`](backend/BACKEND.md) | The two-service backend in depth: every setting, the full REST API, the security model |

## Repository layout

```text
frontend/
  web_frontend/        React 19 + Tailwind CSS 4 single-page app (Vite)
backend/
  atlas/               Java 21 / Spring Boot 4 REST API
  app/                 Python 3.11 pipeline, CLI and gRPC server
  proto/               gRPC contract shared by both backends
  BACKEND.md           backend reference
```

## Supported platforms

| Platform | Status |
|---|---|
| Linux x86_64, any distribution with glibc 2.28 or newer (Fedora, Ubuntu 20.04+, Debian 10+, RHEL/Rocky 8+, Arch, openSUSE, …) | Supported. Vector index: DiskANN. GPU: NVIDIA (CUDA) or AMD (ROCm) |
| Linux aarch64 (glibc 2.28+) | Supported. Vector index: exact search |
| Windows 10/11 x64 | Supported. Vector index: DiskANN. GPU: NVIDIA (CUDA) |
| macOS 14+ on Apple Silicon | Supported. Vector index: exact search. GPU: Metal, for the model |
| macOS on Intel, Alpine and other musl distributions, Windows on ARM | Not supported: PyTorch publishes no wheels for them |

`diskannpy` only has wheels for Linux x86_64 and Windows x64. Everywhere else Atlas searches
vectors exactly with numpy instead. It finds the true nearest neighbours, in about 0.2 ms over
10k vectors and 20 ms over 1M. `ATLAS_VECTOR_BACKEND` (`auto`, `diskann` or `exact`) overrides
the choice.

The commands below are written for bash (Linux and macOS). On Windows, run them in
PowerShell, with `.\mvnw.cmd` in place of `./mvnw` and `Copy-Item` in place of `cp`. The `uv`,
`npm` and `docker` commands are the same everywhere.

## Setting up

### Prerequisites

| Tool | Version | Used by |
|---|---|---|
| PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension | any version pgvector supports | both backends |
| [uv](https://docs.astral.sh/uv/) | recent | Python pipeline. It installs Python 3.11 itself. **3.11 is required**, because `diskannpy` has no wheels for newer versions. |
| Java JDK | 21 | Java API (Maven comes with the `./mvnw` wrapper) |
| Node.js | 20.19+ or 22.12+ | web frontend |
| A C++ compiler | Linux: `gcc-c++`, `build-essential` or `base-devel`; macOS: `xcode-select --install`; Windows: [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with "Desktop development with C++" | compiling llama-cpp-python |
| Docker | any | the Java tests (Testcontainers), and optionally PostgreSQL |

The model takes about 2 GB of disk. On the CPU a query takes minutes; on an NVIDIA GPU it
takes seconds. See [Using an NVIDIA GPU](#using-an-nvidia-gpu-optional).

### 1. Database

Either install PostgreSQL and pgvector yourself:

```bash
createdb Vectors
psql -d Vectors -c 'CREATE EXTENSION IF NOT EXISTS vector;'
```

| Platform | PostgreSQL + pgvector |
|---|---|
| Fedora / RHEL | `sudo dnf install postgresql-server pgvector` (RHEL: from the PGDG repository) |
| Debian / Ubuntu | `sudo apt install postgresql postgresql-NN-pgvector` (NN = the server's major version) |
| Arch | `sudo pacman -S postgresql`, then `pgvector` from the AUR |
| macOS | `brew install postgresql@17 pgvector` |
| Windows | the [EDB installer](https://www.postgresql.org/download/windows/), then [pgvector's Windows steps](https://github.com/pgvector/pgvector#windows) |

Or run it in a container, on any platform with Docker. It takes the database name, user,
password and port from `backend/app/.env`, so create that first (step 2):

```bash
docker compose -f docker/postgres.compose.yaml --env-file backend/app/.env up -d
```

Both backends use this one database. The Python pipeline creates its own tables, and the
Java API creates `user_table` with Flyway on first start.

### 2. Python pipeline

```bash
cd backend/app
cp .env.example .env                       # then set DB_NAME, DB_USER, DB_PASSWORD, DB_HOST, DB_PORT
uv sync --all-extras                       # builds .venv from uv.lock
uv run --no-sync python download_models/install_llama_cpp.py   # llama-cpp-python for this machine's GPU or CPU
uv run --no-sync python download_models/download_draft_model.py   # Qwen2.5-3B-Instruct, Q4_K_M
uv run --no-sync python scripts/smoke.py   # optional: one real round trip through PostgreSQL
```

`.env` holds your database password and is ignored by git. Never commit it.

After the first install, always use `uv run --no-sync`. A plain `uv sync` or `uv run`
re-syncs the environment and **removes `llama-cpp-python`**, which isn't in the lock file.

Optional: `uv run --no-sync python scripts/build_corpus.py` ingests a starter corpus of
documentation pages from postgresql.org, sqlite.org and cassandra.apache.org.

#### Using an NVIDIA GPU (optional)

The language model (llama.cpp), the embedder and the reranker run on the GPU when one is
usable. Everything else (the vector index, the databases, parsing and chunking) stays on the
CPU. Nothing needs configuring, but the GPU has to be usable first:

1. **The NVIDIA driver must be loaded.** `nvidia-smi` should list the card. On Linux with
   Secure Boot, a locally built driver module is signed with a key the firmware doesn't trust
   yet, so it's rejected at boot and `nvidia-smi` fails. Enroll the key once, then reboot and
   choose *Enroll MOK* on the blue screen. The installer in step 3 prints the command for your
   distribution:
   ```bash
   sudo mokutil --import /etc/pki/akmods/certs/public_key.der   # Fedora / RHEL (akmods)
   sudo mokutil --import /var/lib/shim-signed/mok/MOK.der       # Ubuntu / Debian (DKMS)
   ```
2. **The CUDA toolkit (`nvcc`)** must be on `PATH` to compile llama.cpp for the GPU. RTX 50xx
   (Blackwell) cards need CUDA 12.8 or later. On Windows, install it after Visual Studio Build
   Tools so that it registers with them.
3. **Rebuild llama-cpp-python for CUDA.** The installer detects the GPU and its architecture,
   and keeps the installed version:
   ```bash
   uv run --no-sync python download_models/install_llama_cpp.py
   ```

Then `main.py status` shows, for example, `resident on the GPU (every layer)` for the model
and `on the GPU (NVIDIA GeForce RTX ...)` for the embedder and reranker. If a GPU load fails
(for example, out of GPU memory), that model falls back to the CPU and `status` says why.

| Setting | Default | Meaning |
|---|---|---|
| `ATLAS_GPU_LAYERS` | `-1` | Model layers on the GPU: `-1` all of them, `0` none (CPU only), or a number for a GPU with little memory |
| `ATLAS_TORCH_DEVICE` | `auto` | Embedder and reranker: `auto` (GPU when present), `cuda` or `cpu` |

With the defaults, Atlas uses about 4 to 4.5 GB of GPU memory at its 32k-token context.

Other GPUs:

- **Apple Silicon.** The installer builds llama.cpp for Metal, so the model runs on the GPU
  with nothing to set up.
- **Windows.** `uv sync` installs PyTorch's CUDA build for the embedder and reranker
  (PyPI's Windows build is CPU-only). It needs NVIDIA driver 580 or later and falls back to
  the CPU otherwise.
- **AMD on Linux.** The installer builds llama.cpp for ROCm.

### 3. Java API

Nothing to install beyond JDK 21. The first build downloads Maven and the dependencies:

```bash
cd backend/atlas
./mvnw -q -DskipTests package          # Windows: .\mvnw.cmd -q -DskipTests package
```

By default it reads the database settings from `backend/app/.env`.

### 4. Web frontend

```bash
cd frontend/web_frontend
npm install
cp .env.example .env                       # VITE_API_BASE_URL: where the Java API listens
```

### 5. Shared secrets (once)

Both backends need the **same** `ATLAS_GRPC_SERVICE_TOKEN`, and the Java API needs a JWT
signing secret. Generate them **once**:

```bash
cd backend/app
uv run --no-sync python scripts/make_secrets.py
```

This writes `~/.config/atlas/secrets.env` (`%USERPROFILE%\.config\atlas\secrets.env` on
Windows), readable only by you. Both backends read that file themselves, so there is nothing
to `source` or export on any platform:

- Running the script again keeps the existing values. `--rotate` replaces them, which signs
  every user out.
- `ATLAS_SECRETS_FILE` points both backends at a different file.
- A variable that is already set in the environment wins over the file.

An older file in the `export KEY="value"` form still works when it is `source`d. The script
rewrites it in the plain form, keeping the values.

## Running

Start the services in this order, each in its own terminal:

```bash
# 1. Python pipeline: wait until it is listening on 127.0.0.1:50051 (loading the model takes a while)
cd backend/app && uv run --no-sync python main.py serve

# 2. Java API (Windows: .\mvnw.cmd spring-boot:run)
cd backend/atlas && ./mvnw spring-boot:run

# 3. Web frontend
cd frontend/web_frontend && npm run dev
```

Stop the pipeline with Ctrl+C. On Windows, Ctrl+Break also works.

Open <http://localhost:5173>, create an account, upload documents on the Documents page, and
ask questions in the Workspace.

For **Coding**, open the Coding page and choose a model in its settings:
- **Local** downloads the 2.1 GB model after you confirm it, and verifies it.
- **API key** stores your key encrypted, on the server only.

To work on folders already on your machine, grant a projects folder once from a terminal. The
user id is shown in Coding settings:

```bash
cd backend/app && uv run --no-sync python scripts/coding_grant_root.py --user <user id> /path/to/projects
```

Standalone workspaces need no grant. See [`backend/BACKEND.md`](backend/BACKEND.md#coding).

The Python pipeline also works without the web stack, through its CLI:

```bash
cd backend/app
uv run --no-sync python main.py start            # interactive
uv run --no-sync python main.py -q "question"    # one question, then exit
uv run --no-sync python main.py status           # from another terminal: what the running Atlas is doing
```

Only one of `start`, `serve` and `-q` can run at a time per data directory.

## Tests

```bash
cd backend/app && uv run --no-sync pytest test/ -m "not real_model and not live"   # fast, needs no database or model
cd backend/atlas && ./mvnw test                                                     # needs Docker; never touches your database
cd frontend/web_frontend && npm test && npm run typecheck
```

There are also opt-in suites:

- `backend/app/test/live_testing`: real PostgreSQL.
- `-m real_model`: the real model.
- `backend/app/scripts/backend_e2e.py`: drives the full running stack.
- `backend/app/scripts/coding_e2e.py --launch`: the Coding section end to end through Java and
  Python, in a throwaway stack (Docker or Podman). It is offline and needs no keys. Add
  `--live local gemini` to check the real local model (a 2.1 GB download) and a real provider
  (one short billed turn with your key).

These suites write throwaway data. See each component's README for details.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The frontend shows the API as unreachable | The Java API isn't running, or `VITE_API_BASE_URL` points to the wrong port. Restart `npm run dev` after editing `.env`. |
| Queries fail with `BACKEND_UNAVAILABLE` | The pipeline isn't running yet, or the two backends have different `ATLAS_GRPC_SERVICE_TOKEN` values. A token exported in one terminal wins over the secrets file: unset it, or export the same value in both, and restart both. |
| The Java API can't start: port 8080 in use | Another service holds port 8080. Run it with `ATLAS_HTTP_PORT=8081 ./mvnw spring-boot:run` and set `VITE_API_BASE_URL=http://localhost:8081`. |
| Coding says `CODING_UNAVAILABLE` | The coding layer failed to start inside `main.py serve`; the pipeline log says why, after "Coding is unavailable". Thinking keeps working. |
| Browser CORS errors | The frontend isn't on `http://localhost:5173` or `:3000`. Add its address to `ATLAS_ALLOWED_ORIGINS`. |
| `No module named 'llama_cpp'` | `uv sync` removed it. Reinstall it with `uv run --no-sync python download_models/install_llama_cpp.py`, and use `uv run --no-sync` from then on. |
| `status` says `no GPU offload` | llama-cpp-python is a CPU build, or the GPU isn't visible. Check `nvidia-smi`, then rerun the installer. See [Using an NVIDIA GPU](#using-an-nvidia-gpu-optional). |
| Another Atlas is running | `start`, `serve` and `-q` lock the data directory. Stop the other one (`main.py status` shows it). |
| The llama.cpp installer stops and asks for a C++ compiler | Install the compiler for your platform (see [Prerequisites](#prerequisites)), then run the installer again. |
| `uv sync` fails on an Intel Mac, Alpine or Windows on ARM | These platforms aren't supported, because PyTorch has no wheels for them. See [Supported platforms](#supported-platforms). |
| The log says a generation "was built by DiskANN, which is not installed on this platform" | The data directory came from a Linux x86_64 or Windows machine. The recent index serves searches until the next index build replaces that generation. |
