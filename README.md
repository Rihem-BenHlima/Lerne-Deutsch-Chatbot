# Lerne Deutsch: local German tutor

A German tutor for CEFR A1 to B1 that runs on your own machine. It answers questions about grammar and vocabulary from its course material, using a local model (Ollama), and spells German words letter by letter.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-000000?style=for-the-badge&logo=modelcontextprotocol&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-6A1B9A?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FC521F?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS](https://img.shields.io/badge/CSS-663399?style=for-the-badge&logo=css&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

## Architecture

![Architecture](assets/architecture.svg)

## Demo

[▶ Watch the project demo](assets/demo.mp4)

## How it works

| Section | What it does | Code |
|---|---|---|
| 1. Web UI | Chat, reference cards and the spelling panel | `frontend/` |
| 2. API | Receives requests and streams answers back | `backend/app/api/` |
| 3. Tutor engine | Works out the answer | `backend/app/{tutor,rag,mcp,llm}/` |
| 4. Knowledge build | Turns the PDFs into a searchable index, ahead of time | `scripts/` |
| 5. CI/CD | Checks, tests and packages the code on GitHub | `.github/workflows/` |

### A question, step by step

1. You type a question, and the web page sends it to the server.
2. The **chat endpoint** saves the question. If memory is on, it adds up to 3 snippets from earlier chats.
3. The **tutor pipeline** takes the cheapest route that can answer:
   - **Safety check:** refuses empty or overlong questions and attempts to override its rules.
   - **Cache:** reuses a recent answer to the same question.
   - **Topic check:** turns away questions that aren't about learning German.
   - **MCP tools or direct lookup:** word meanings, verb forms, cases and telling the time.
   - **RAG:** everything else.
4. The answer streams back to the browser and the endpoint saves it.

Short follow-ups such as "another example" skip the cache, topic check and quick routes, and go to RAG with the previous question.

### RAG (retrieval-augmented generation)

1. **Retrieval**: keyword search (BM25) and vector search over the course passages. The two rankings are merged, and at most 3 passages are kept.
2. **Augmented**: the instructions, passages and question become one prompt.
3. **Generation**: the local model writes the answer. If Ollama is unavailable, you get the most relevant passage instead.

### The tutor engine's parts

| Part | Job |
|---|---|
| Chat endpoint | One question and answer, from saving to saving |
| Chat history | Saves chats in a local SQLite database |
| Tutor pipeline | Chooses the route |
| Direct lookup | Instant facts from tables and `index.db`, no model |
| MCP tools | Local tools: `lookup_german_word`, `conjugate_verb`, `search_german_materials`, `search_a1_materials` |
| Retriever | Finds course passages |
| LLM client | Talks to Ollama, with shorter answers on slow machines |

### Vector store

By default, live questions are searched with a small in-memory index (LSA) built from `index.db`, so the embedding model doesn't push the chat model out of graphics memory. ChromaDB (`storage/vectors/`) is used if you set `QUERY_WITH_LOCAL_VECTORS=false`.

### Spelling

`POST /api/spell` with `{"text": "Straße"}` returns each letter and its German name. It spells text made of letters and spaces, up to 28 characters; anything else returns an empty list. No model is involved.

## Models used

| Model | Used for | Needed? |
|---|---|---|
| `qwen3:4b-instruct` (Ollama) | Writing answers | Default chat model |
| `bge-m3` (Ollama) | Text embeddings for ChromaDB | Optional |
| Local LSA index (scikit-learn) | Default vector search, built from `index.db` | Built in, no download |
| `de_DE-thorsten-medium` (Piper) | German text-to-speech | Optional voice download |

You can change the chat model with `LLM_MODEL` in `backend/.env`, for example `qwen3:1.7b` on a slow CPU or `qwen3:8b` with a fast GPU.

## Technologies

- **Local models with Ollama:** answers are written on your own machine by `qwen3:4b-instruct`, with `bge-m3` as an optional embedding model.
- **RAG (Retrieval-Augmented Generation):** combines keyword (BM25) and vector search over the course material, then a local model writes the answer from the passages found.
- **MCP (Model Context Protocol):** local tools for word lookup, verb conjugation and searching the course material.
- **CI/CD (Continuous Integration, Continuous Delivery):** GitHub Actions checks, tests, builds the Docker image and publishes it to GitHub Container Registry.
- **Also used:** Python, FastAPI, SQLite, ChromaDB, scikit-learn, Piper, HTML/CSS/JavaScript and Docker.

## Quick start

You need Python 3.11 or newer and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
ollama pull qwen3:4b-instruct
python scripts/build_index.py --backend local
uvicorn backend.app.main:app --port 8000
```

For pronunciation audio, download the German voice once:

```bash
python -m piper.download_voices de_DE-thorsten-medium --download-dir models/piper
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). For a terminal version, run `python scripts/ask.py`.

To use ChromaDB with real embeddings: `ollama pull bge-m3`, set `QUERY_WITH_LOCAL_VECTORS=false`, then run `python scripts/build_index.py --full`.

After adding PDFs to `knowledge_base/`, run `python scripts/ingest.py` and then `python scripts/build_index.py --full --backend local`.

## Docker

```bash
python scripts/build_index.py --backend local   # after the Quick start setup
docker compose up --build
```

Build the index first: the app needs it to start. `docker-compose.yml` mounts your local `storage/` folder, so the index and chats live there. Ollama runs on the host. On Linux, Ollama must listen on an address the container can reach (see `OLLAMA_HOST` in Ollama's documentation). Audio doesn't work in Docker yet, because the voice files in `models/` aren't copied or mounted.

## CI/CD

| Step | Runs |
|---|---|
| Checks (Python syntax, JavaScript syntax, diagram XML) | pushes to `main`, `v*` tags, pull requests and manual runs |
| Tests on Python 3.12 | same |
| Docker build and smoke test | same |
| Publish image to GitHub Container Registry | all of the above except pull requests |

It publishes an image but doesn't deploy it to a server.

## Tests

```bash
pip install -r backend/requirements.txt
python scripts/build_index.py --backend local
EMBED_BACKEND=local pytest backend/tests   # PowerShell: set $env:EMBED_BACKEND="local" first
```

## Data sources

Example sentences in `Sentence_*.pdf` are from [Tatoeba](https://tatoeba.org), licensed under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/), and reformatted as PDFs.

## Limits

- **No login.** The tutor is designed for one person on their own computer. Anyone who can reach the server can read and delete every chat, so don't expose it to a network or the internet. For that reason, `docker-compose.yml` publishes port 8000 on localhost only (`127.0.0.1:8000:8000`).
- **Depends on your hardware.** The model runs locally, so speed depends on your CPU, GPU and memory. On slower machines, answers are shortened. The default small model (`qwen3:4b-instruct`) can make mistakes, so check important grammar points against a trusted source.
- **One server process.** The cache, rate limit and queue are held in memory.

## License

This project is licensed under the [MIT License](LICENSE.txt).
