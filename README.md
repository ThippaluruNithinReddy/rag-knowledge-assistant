# Knowledge Assistant

Upload a PDF or TXT document and ask questions about it. Answers are generated **only from the document's content**; when the answer isn't there, the API says so explicitly instead of guessing.

Built with **FastAPI, LangChain, FAISS and Google Gemini**, with an automatic **fallback to Groq** when the primary LLM is rate-limited or unavailable.

**Live demo:** https://rag-knowledge-assistant-50i8.onrender.com/
(Free hosting: the first request can be slow, and uploaded data is cleared when the service restarts. See [Limitations](#limitations).)

![Architecture diagram](frontend/architecture.svg)

*The same diagram is available as an image in [docs/architecture.png](docs/architecture.png), and inside the app under **How it works**.*

## Features

- **Document Q&A (RAG):** upload a PDF or TXT, ask questions, get an answer with its source filename
- **Grounded answers:** the prompt restricts the model to the retrieved context, and an `answerable` flag tells the client whether the document contained the answer
- **LLM fallback:** Gemini first, then Groq; every response reports the `provider` used and whether `fallback_used`
- **Private per visitor:** each browser gets its own index through an `X-Session-Id` header, so one person's upload never replaces another's
- **Bring your own keys (optional):** the UI accepts a Gemini key and a Groq key; each key is only ever sent to its own provider
- **Safe errors:** provider failures are mapped to clear messages (`400` rejected key, `429` rate limit) and raw provider errors are never returned
- **Tunable per request:** chunk size and overlap (upload), `top_k`, `temperature`, provider and keys (question)
- **Web UI served by the API:** open `/` for the interface and `/docs` for interactive API docs

## How it works

### A. Indexing (`POST /upload`)

1. The UI sends the file, the chunk settings and the session ID.
2. `document_loader.py` reads the PDF or TXT and tags every page with its filename.
3. `chunker.py` splits the text into overlapping chunks (default 1000 characters, 200 overlap).
4. `llm_factory.py` creates the Gemini embeddings, and `vector_store.py` builds a FAISS index.
5. The index is saved to `faiss_index/<session-id>/`, with a small `document.json` describing the file.

### B. Question answering (`POST /rag/ask`)

1. The UI sends the question, provider, `top_k`, `temperature` and any optional keys.
2. The question is embedded and FAISS returns the `top_k` closest chunks.
3. `rag_chain.py` builds one prompt: *answer only from this context, otherwise say you cannot find it*.
4. The primary provider (Gemini) is tried first. If it fails or is rate-limited, the fallback (Groq) is tried.
5. The response contains `answer`, `sources`, `answerable`, `provider` and `fallback_used`.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| API | FastAPI, Uvicorn, Pydantic |
| RAG framework | LangChain |
| Chat LLM (primary) | Google Gemini (`langchain-google-genai`), default `gemini-2.5-flash` |
| Chat LLM (fallback) | Groq (`langchain-groq`) |
| Embeddings | Google Gemini embeddings, default `models/gemini-embedding-001` |
| Vector store | FAISS (local, saved to disk) |
| Document parsing | `pypdf` through LangChain loaders |
| Configuration | `pydantic-settings` (`.env`) |
| Frontend | Single-page HTML and JavaScript, served by FastAPI |
| Hosting | Render (one web service, see `render.yaml`) |

## Project structure

```text
app/
├── main.py                  FastAPI app, CORS, serves the frontend
├── config.py                Settings loaded from environment variables
├── models/schemas.py        Request and response models
├── routes/
│   ├── rag.py               POST /upload, POST /rag/ask, GET /rag/status
│   └── chat.py              POST /chat (direct LLM chat, same fallback logic)
└── services/
    ├── document_loader.py   PDF and TXT loading
    ├── chunker.py           Overlapping chunking
    ├── vector_store.py      Create, save, load and search FAISS
    ├── llm_factory.py       Chat models, provider order, embeddings, key handling
    ├── rag_chain.py         Retrieval + prompt + generation + fallback
    └── errors.py            Maps provider errors to safe API errors
frontend/
├── index.html               Web UI
└── architecture.svg         Architecture diagram
docs/architecture.png        Same diagram as an image, for slides
render.yaml                  Render deployment blueprint
tests/                       Manual loader/chunker test and a sample PDF
```

## Quick start

**Requirements:** Python 3.11, a [Gemini API key](https://aistudio.google.com/apikey), and optionally a [Groq API key](https://console.groq.com/keys) for the fallback.

```bash
git clone https://github.com/ThippaluruNithinReddy/rag-knowledge-assistant.git
cd rag-knowledge-assistant

python -m venv .venv
# Windows:     .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# edit .env and add your API keys

uvicorn app.main:app --reload
```

Open **http://localhost:8000/** for the UI or **http://localhost:8000/docs** for the API docs.

## Configuration

Set in `.env` (see `.env.example`) or in your hosting provider's environment. Never commit `.env`; it is listed in `.gitignore`.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes | | Gemini key for embeddings and Gemini answers |
| `GEMINI_LLM_MODEL` | Yes | | Gemini chat model |
| `GEMINI_EMBEDDING_MODEL` | Yes | | Gemini embedding model |
| `GROQ_API_KEY` | For fallback | none | Groq key |
| `GROQ_LLM_MODEL` | Yes | | Groq chat model |
| `PRIMARY_CHAT_PROVIDER` | No | `gemini` | First provider tried in `auto` mode |
| `FALLBACK_CHAT_PROVIDER` | No | `groq` | Provider tried if the first fails |
| `DEFAULT_CHAT_PROVIDER` | No | `auto` | Default provider mode |
| `EMBEDDING_PROVIDER` | No | `gemini` | Only `gemini` is supported in this version |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | No | `1000` / `200` | Default chunking, overridable per upload |

Model names are retired by their providers over time. If requests start failing with "model not found", pick a current model from the provider's documentation and update the variable. Changing the **embedding** model makes existing indexes unusable, so documents must be uploaded again.

**Keys from the UI.** A Gemini key entered in the UI is used for indexing and for Gemini answers; a Groq key is used only for Groq. When a field is empty, the server's key is used. A rejected Gemini key stops the request with a clear message, because embeddings have no fallback provider; a rejected key in chat falls back to the next provider.

## API

Send an `X-Session-Id` header (8 to 64 characters: letters, digits, `-`, `_`) to get a private index. The web UI does this automatically. Without the header, requests share one default index, which is convenient for `curl` and `/docs`.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Health check, returns `{"status": "ok"}` |
| POST | `/upload` | Upload and index a PDF or TXT file (max 10 MB) |
| POST | `/rag/ask` | Ask a question about the indexed document |
| GET | `/rag/status` | Which document is indexed for this session |
| POST | `/chat` | Direct chat with the LLM (no document), with the same fallback |

### Upload a document

```bash
curl -X POST http://localhost:8000/upload \
  -H "X-Session-Id: my-demo-session-1" \
  -F "file=@tests/sample_docs/techcorp_handbook.pdf" \
  -F "chunk_size=1000" -F "chunk_overlap=200"
```

```json
{
  "filename": "techcorp_handbook.pdf",
  "chunks_created": 42,
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "message": "Document uploaded and indexed successfully"
}
```
The numbers are an example; they depend on the document. `chunk_size` must be 200 to 4000, and `chunk_overlap` must be smaller than `chunk_size`.

### Ask a question

```bash
curl -X POST http://localhost:8000/rag/ask \
  -H "X-Session-Id: my-demo-session-1" \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days do employees get?", "provider": "auto", "top_k": 4, "temperature": 0.2}'
```

```json
{
  "answer": "...",
  "sources": ["techcorp_handbook.pdf"],
  "answerable": true,
  "provider": "gemini",
  "fallback_used": false
}
```

| Request field | Default | Notes |
|---|---|---|
| `question` | required | |
| `provider` | `auto` | `auto`, `gemini` or `groq` |
| `top_k` | `4` | Chunks used as context (1 to 20) |
| `temperature` | `0.7` | 0.0 to 1.0, lower is more deterministic |
| `gemini_api_key` | none | Optional; used only for Gemini |
| `groq_api_key` | none | Optional; used only for Groq |
| `api_key` | none | Older single key; honoured only when `provider` is `gemini` or `groq` |

| Status | Meaning |
|---|---|
| `400` | No document uploaded yet, unsupported file type, invalid chunk settings or session ID, or a provider rejected the API key |
| `413` | File larger than 10 MB |
| `422` | Request field out of range |
| `429` | The AI provider is rate-limited; try again shortly |
| `500` | Unexpected failure (details are in the server logs) |

## Design decisions

- **Prompt-level grounding.** The model must answer only from the retrieved context and reply with one exact sentence when the answer is missing. The API checks for that sentence to set `answerable`, so a frontend can treat "not found" as a normal result.
- **Overlapping chunks.** A 200-character overlap keeps conditions and sentences that straddle a chunk boundary retrievable.
- **Provider factory with ordered fallback.** `llm_factory.py` is the only place that knows how Gemini and Groq are created, so routes and the RAG chain stay provider-agnostic.
- **Keys never cross providers.** Each client key is bound to its own provider; a Gemini key is never sent to Groq.
- **Session-scoped indexes.** The session ID is validated against a strict pattern before it is used in a file path, so it cannot contain `..` or path separators.
- **Normalised model output.** Gemini can return its reply as a list of content blocks while Groq returns a string; one helper turns both into plain text.
- **Safe errors.** Provider failures are classified into clear client messages; full details stay in the logs.
- **Safe file handling.** Uploaded names are reduced to their base name, only `.pdf` and `.txt` are accepted, and the size is capped.

## Deployment (Render)

This repository includes a `render.yaml` blueprint for a single web service that serves both the API and the UI.

1. In Render, create a **Blueprint** (or a Web Service) from this repository and the branch you want to deploy.
2. Set the secrets `GEMINI_API_KEY` and `GROQ_API_KEY` in the dashboard. They are not stored in the repository.
3. Check that the other variables match `render.yaml` (models, `EMBEDDING_PROVIDER=gemini`).
4. After the deploy, open `/health`, then upload a document and ask a question.

The free tier has an ephemeral disk, so uploaded documents and indexes are lost on restart. The older `Render-branch` was built for local HuggingFace embeddings and a separate static site; it is not needed with this setup.

## Testing

A manual script checks the loader and chunker against a sample PDF:

```bash
python tests/test_loader_chunker.py
```

There is no automated test suite yet (see [Roadmap](#roadmap)).

## Limitations

- **Ephemeral storage on free hosting.** Uploaded files and indexes are lost when the instance restarts. The UI detects this and resets its "indexed document" state.
- **One document per session.** A new upload replaces that session's previous index.
- **No cleanup of old sessions.** Session folders are not deleted automatically.
- **No authentication or rate limiting.** Anyone can use the demo and spend the server's API quota unless they enter their own keys.
- **No conversation memory.** Each question is answered independently.
- **Basic chunking.** Fixed-size splitting handles tables and forms poorly.
- **API keys in the browser.** Keys entered in the UI are stored in the browser's `localStorage` and sent with each request; use only on a device you trust.
- **Local pickle index.** FAISS metadata is loaded with `allow_dangerous_deserialization=True`. This is safe only because the server writes the index itself; never load an index from an untrusted source.
- **Tests are manual.** Only the loader and chunker have a test script.

## Roadmap

- Persistent, per-user storage (for example pgvector, Chroma or Pinecone) and cleanup of old sessions
- Multiple documents per session, with source citations per chunk
- Conversation memory for follow-up questions
- Re-ranking retrieved chunks and semantic chunking
- Automated tests with a mocked LLM and embeddings
- Authentication and rate limiting
