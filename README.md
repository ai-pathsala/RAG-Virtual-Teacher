# 🎓 RAG Virtual Teacher

A document-grounded AI teacher. Upload study material, name your teacher's
persona, and it teaches you step by step, tests you, and reacts (scolds or
compliments) based on your quiz scores — all grounded in *your* document via
RAG, with Groq as the free-tier LLM backend.

## How it works

- **engine.py** — loads your PDF/TXT, splits it into chunks, embeds them
  locally with `sentence-transformers` (free, no API needed for embeddings),
  stores vectors in FAISS (in-memory).
- **teacher.py** — the persona + memory + Groq LLM layer. Keeps a rolling
  chat memory, teaches one step at a time, generates quizzes from retrieved
  context, grades answers, and tracks scores to decide when to scold vs
  compliment.
- **app.py** — the Streamlit UI: sidebar setup, Learn / Test Me / Progress tabs.

## 1. Run locally

```bash
git clone <your-repo-url>
cd virtual-teacher
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Get a free Groq API key at https://console.groq.com/keys, then:

```bash
cp .env.example .env
# edit .env and paste your key
```

For local Streamlit runs, Streamlit doesn't read `.env` automatically — either
`export GROQ_API_KEY=...` in your shell before running, or create
`.streamlit/secrets.toml` with:

```toml
GROQ_API_KEY = "your_key_here"
```

Then:

```bash
streamlit run app.py
```

Open http://localhost:8501.

## 2. Run with Docker

```bash
docker build -t virtual-teacher .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key_here virtual-teacher
```

Open http://localhost:8501.

## 3. Deploy on Render

1. Push this project to a GitHub repo.
2. On Render: **New → Web Service** → connect your repo.
3. Environment: **Docker** (Render auto-detects the `Dockerfile`).
4. Region: pick one close to you — note Render has no India region, so
   Singapore is usually the fastest option.
5. Add environment variable: `GROQ_API_KEY` = your key (Settings → Environment).
6. Deploy. Render will build the Docker image and expose port 8501 automatically.

## 4. Deploy on Streamlit Community Cloud (alternative, no Docker needed)

1. Push to GitHub.
2. On https://share.streamlit.io, create a new app pointing at `app.py`.
3. In app **Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_key_here"
   ```
4. Deploy.

## Notes / things to tune later

- Quiz generation and grading rely on the LLM returning valid JSON — if you
  see "Couldn't generate a quiz," it's usually a one-off formatting miss;
  regenerating fixes it. You can swap `temperature` lower in `teacher.py`
  if it happens often.
- `all-MiniLM-L6-v2` is a small, fast embedding model — good enough for most
  study documents. For larger/denser PDFs, consider a bigger model at the
  cost of speed.
- Memory is per-session (resets when the app restarts) — nothing is
  persisted to disk between runs. If you want progress to survive restarts,
  the next step would be swapping `st.session_state` for a small SQLite file.
