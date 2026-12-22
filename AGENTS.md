# AGENTS.md

## Project Overview

`ollama-docker` is a local RAG (Retrieval-Augmented Generation) pipeline and multi-service Docker Compose stack combining Python/LlamaIndex, Ollama (LLM and embeddings), Qdrant (vector store), Redis (document store), Open WebUI with Pipelines, Promptfoo, and Traefik (local HTTPS reverse proxy).

- **Language & Runtime:** Python `>= 3.12` (`pyproject.toml`, `requirements.txt`) and Bash helper scripts (`*.sh`)
- **Containerization:** Modular Docker Compose (`docker-compose.yaml` including 7 service files under `docker/*/compose.yaml`)
- **Tooling:** `Makefile` wrapping `pip3` and `ruff`; `ruff` (`line-length = 120`, `target-version = "py312"`), `black` (`line-length = 120`), and `isort` (`profile = "black"`) configured in `pyproject.toml`
- **CI/CD & Maintenance:** GitHub Actions (`.github/workflows/ci.yml` for Ruff linting and Compose validation), Dependabot (`.github/dependabot.yml` for `github-actions`, `docker-compose`, and `pip`), `.github/CODEOWNERS`, and `.github/stale.yml`

## Repository Structure

- `src/rag/` — Python RAG pipeline (`config.py`, `ingest.py`, `retrieve_queryengine.py`, `retrieve_chatengine.py`, `embeddings.py`, `llm.py`, `ollama_llamaindex_pipeline.py`, `util.py`) and `.env`
- `assets/` — Local source documents ingested by `src/rag/ingest.py` (`DOCS_PATH=assets`)
- `docker-compose.yaml` — Root Compose file using `include:` for all services under `docker/`
- `docker/{traefik,ollama,open-webui,pipelines,promptfoo,qdrant,redis}/` — Per-service `compose.yaml`, `config/`, `data/`, and Traefik TLS helper (`docker/traefik/certificate.sh`)
- `ingest.sh`, `queryengine.sh`, `chatengine.sh` — Bash wrappers to run ingestion, single queries, and interactive RAG chat
- `ollama.sh` — Runs a local macOS Ollama server (`ollama serve`) with Metal GPU support backed by `./docker/ollama/data/models`
- `Makefile` — Wraps dependency installation (`req`), linting (`lint`), and cache cleanup (`clean`)
- `pyproject.toml`, `requirements.txt` — Package metadata (`version = "0.7.0"`), formatter settings, and pinned Python dependencies
- `.github/` — `workflows/ci.yml` (Ruff lint and `docker compose config --quiet`), `dependabot.yml` (weekly `github-actions`, `docker-compose`, and `pip` updates with 7-day cooldown), `CODEOWNERS`, `stale.yml`
- `.gitignore`, `.vscode/launch.json` — Ignores `.ruff_cache`, `.venv/`, `src/rag/__pycache__`

## Build, Run & Verification Commands

### Python & Make

```sh
python3 -m venv .venv && source .venv/bin/activate # Create and activate virtual environment
make req                                           # Install dependencies from requirements.txt (pip3)
ruff check src/rag/.                               # Run linter without mutating files
make lint                                          # Run ruff check src/rag/. --fix
make clean                                         # Remove src/rag/__pycache__
```

### Docker Compose

```sh
docker network create backend && docker network create frontend # One-time external network setup
docker compose config                                           # Validate merged Compose configuration
docker compose up -d                                            # Start all services
docker compose up -d <service>                                  # Start one service (ollama, open-webui, pipelines, promptfoo, qdrant, redis, traefik)
```

### RAG Pipeline & Local Ollama

```sh
./ollama.sh               # Start local macOS Ollama server (Metal GPU) on :11434
./ingest.sh               # Ingest documents from DOCS_PATH into Qdrant/Redis
./queryengine.sh "<query>" # Run a one-shot RAG query
./chatengine.sh           # Start interactive RAG chat session
```

## Conventions & Important Details

- **External Docker networks & Traefik dependency:** All service Compose files attach to external `frontend` and/or `backend` networks, and most services declare `depends_on: traefik (service_healthy)`.
- **Environment config & secrets (`src/rag/.env`):** `src/rag/.env` is Git-tracked and loaded by `src/rag/config.py` via `python-dotenv`. Never commit real API keys (e.g. `OPEN_API_KEY`), generated TLS private keys (`docker/traefik/config/certs/*.key`), or runtime data under `docker/*/data/`.
- **Local vs. containerized Ollama:** `src/rag/.env` defaults to `OLLAMA_BASE_URL=http://localhost:11434` (local Ollama via `./ollama.sh`); containerized Ollama uses port `7869` (ports are commented out by default in `docker/ollama/compose.yaml`).
- **Pinned dependencies & Dependabot:** `requirements.txt` pins exact versions (`==`). `.github/dependabot.yml` checks `github-actions` (`/`), `docker-compose` (`/docker/*`), and `pip` (`/`) weekly with a 7-day cooldown, PR limit 3, and minor/patch grouping.
- **GitHub Actions hardening:** All third-party actions in `.github/workflows/` are pinned to 40-character commit SHAs with explicit minimal `permissions:` and `persist-credentials: false` on read-only jobs. Maintain SHA pinning when adding or updating workflow actions.
- **Code style:** Follow `ruff` checks (`make lint`) and `line-length = 120` from `pyproject.toml`.
- **Commit style:** Recent history uses single-line English Conventional Commits (`feat(setup): ...`, `feat(RAG): ...`, `build(deps): ...`, `chore(dependabot): ...`).

## Agent Guidelines

- Keep changes minimal, idiomatic, and scoped to the requested service or RAG component.
- After Python changes, run `ruff check src/rag/.` (when `ruff` is available); after Compose changes, validate with `docker compose config` (when Docker is available).
- Never commit secrets, local TLS private keys, `.venv/`, or `docker/*/data/` runtime state.
- Update this `AGENTS.md` whenever services, scripts, tooling, or CI workflows change.
