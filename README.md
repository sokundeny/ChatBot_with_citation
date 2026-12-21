# ChatCite

ChatCite answers questions about quantum physics papers and cites the passages it
used. This project prepares a collection of quantum physics paper titles and abstracts
for information retrieval. Data comes from
[konsman/physics-corpus](https://huggingface.co/datasets/konsman/physics-corpus),
using its `quantum-physics` configuration and `train` split.

## Quick start (run it on a new computer)

You need [Python](https://www.python.org) 3.10+, [Node.js](https://nodejs.org) 22.12+, Git,
internet access, and a free LLM key (see [Chatbot](#chatbot)). Run every command in PowerShell
from the project folder.

**1. Get the code and install the Python packages** (about 5–10 minutes; PyTorch is large):

```powershell
git clone https://github.com/sokundeny/ChatBot_with_citation.git
cd ChatBot_with_citation
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Run `.venv\Scripts\activate` again in every new terminal before using `python`.

**2. Add your API key.** Copy the example file, then open `.env` and fill in at least one key:

```powershell
copy .env.example .env
notepad .env
```

**3. Build the data and indexes.** The `data` folder is not in Git, so each computer builds it
once:

```powershell
python scripts/ingest.py --limit 1000      # download papers (a few minutes)
python scripts/preprocess.py               # papers -> chunks
python scripts/index_bm25.py --build       # BM25 index (about 1 minute)
python scripts/index_dense.py --build      # vectors (about 45 minutes on a laptop CPU)
```

To skip this step, copy a finished `data` folder from someone who already built it into the
project folder.

**4. Build the page and start the server:**

```powershell
cd frontend
npm install
npm run build
cd ..
python -m uvicorn app.main:app --app-dir backend
```

Open <http://localhost:8000> when the terminal shows `Application startup complete`. Use the
**Chat | Search** switch at the top right: **Chat** gives cited answers from the LLM (choose
Gemini or Groq next to the input bar), **Search** lists the best passages without using the LLM.
Press `Ctrl+C` in the terminal to stop the server.

**Next time**, only start the server:

```powershell
.venv\Scripts\activate
python -m uvicorn app.main:app --app-dir backend
```

| Problem | Fix |
| --- | --- |
| `No API key for gemini` | Add the key to `.env`, then restart the server |
| `FileNotFoundError` for `data/...` | Run step 3 |
| `The page is not built yet` | Run step 4's `npm` commands |
| `error 503` / `high demand` | Google's servers are busy; wait, or switch to Groq |
| `error 429` / `free limit reached` | Free-tier limit; wait a minute, or switch provider |

## Project structure

```text
scripts/
  ingest.py                           # Download, filter, clean and save papers
  preprocess.py                       # Split papers into chunks and tokenize them
  index_tfidf.py                      # TF-IDF index and search
  index_bm25.py                       # BM25 index and search
  index_dense.py                      # Dense (embedding) index and search
  index_qdrant.py                     # BM25 and dense index in Qdrant
  evaluate.py                         # Measure how well each search finds the right passage
backend/app/
  main.py                             # Web server (FastAPI)
  config.py                           # File locations, LLM providers, API keys
  schemas.py                          # What the page may send to the API
  api/routes.py                       # /api/chat, /api/search and /api/providers
  services/hybrid_search.py           # BM25 and dense search combined
  services/qdrant_search.py           # The same hybrid search, with the indexes in Qdrant
  services/chatbot.py                 # Prompt, chat history and citation check
  services/llm.py                     # Gemini and Groq through LangChain
frontend/                             # Chatbot page (Vue)
tests/                                # Automatic tests
eval/questions.jsonl                  # Test questions, each with the chunk that answers it
eval/results/                         # One JSON file per evaluation run
data/
  physics-quant-ph.jsonl               # Saved papers: one JSON object per line
  physics-quant-ph.progress.json       # Resume progress and processing counts
  physics-quant-ph.chunks.jsonl        # Chunks made by preprocess.py
  bm25_index.json                      # BM25 index and citation metadata
  dense_index.npz                      # Chunk vectors and citation metadata
  qdrant/                              # Qdrant local mode, only when QDRANT_URL is empty
requirements.txt                      # Python dependencies
docker-compose.yml                    # Qdrant server
```

The `data` directory is created automatically and excluded from Git.

## Setup and ingestion

Use Python 3.10 or newer. Run these commands from the project folder:

```powershell
python -m pip install -r requirements.txt
python scripts/ingest.py --category quant-ph --limit 1000
```

`quant-ph` is the default category. `--limit 1000` scans the next 1,000 source
records; it does **not** guarantee 1,000 saved papers, because category filtering,
missing abstracts and duplicates can reduce the saved count.

Run the command again to continue from the saved progress. To process all
remaining source records:

```powershell
python scripts/ingest.py --category quant-ph --limit 0
```

Internet access to Hugging Face is required. Default output paths are relative to
the project folder, regardless of where the script is launched. A custom
`--output` path is relative to your current terminal directory.

## Dense search

TF-IDF and BM25 match words; dense search matches meaning. Each chunk is turned into
a vector by an embedding model, and a query returns the chunks whose vectors are
closest to its own (cosine similarity).

```powershell
python scripts/preprocess.py                # papers -> chunks
python scripts/index_dense.py --build       # chunks -> vectors (slow without a GPU)
python scripts/index_dense.py --query "how does noise destroy quantum states?"
```

The default model is
[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), downloaded on
first use. Choose another sentence-transformers model with `--build --model NAME`; the
index remembers it. Rebuild the index whenever the chunks file changes. If a build is
stopped, run the same command again to continue where it left off.

From Python, results have the same keys as the TF-IDF and BM25 searches:

```python
from index_dense import DenseIndex

index = DenseIndex()
index.load("data/dense_index.npz")
hits = index.search("how does noise destroy quantum states?", top_k=5)
```

Pass the raw question, not stemmed tokens. Every chunk gets a score, so dense search
returns `top_k` results even for an off-topic question. Dense, BM25 and TF-IDF scores
are on different scales and cannot be compared or added directly.

Run the tests with `python -m pytest tests` (install `pytest` first). They need no model download.

## Hybrid search

BM25 is good at exact terms ("Kraus operators"); dense search is good at questions worded
differently from the papers. Hybrid search runs both and combines them with Reciprocal Rank
Fusion: each chunk scores `1 / (60 + rank)` in each result list, and the scores are added.
Only ranks are used, so the different score scales do not matter.

```powershell
python scripts/index_bm25.py --build
python scripts/index_dense.py --build
cd backend
python -m app.services.hybrid_search --query "how does noise destroy entanglement?"
```

Build both indexes from the same chunks file. `--bm25-weight` and `--dense-weight` make one
search count more than the other; 0 turns it off.

## Qdrant (search store)

The indexes can live in [Qdrant](https://qdrant.tech) instead of the two index files. Each chunk is stored
once, with its embedding, its BM25 word weights and its citation details. Search results are the same as
with the files: the comparison on 20 questions gave the same chunks in the same order for BM25, dense and
hybrid search.

Our own BM25 method stays: `index_qdrant.py` computes each word's weight in each chunk with `k1`, `b` and the
average chunk length, and the question's word counts with the same `tokenize`. Qdrant computes IDF with the
same formula and adds up the scores. Dense search uses the same embedding model.

Start the Qdrant server with [Docker](https://www.docker.com/products/docker-desktop/), then copy the
indexes into it (about 2 minutes; the vectors of `data/dense_index.npz` are reused, not embedded again):

```powershell
docker compose up -d
python scripts/index_qdrant.py --build
python scripts/index_qdrant.py --query "how does noise destroy entanglement?"
```

Then set these lines in `.env` and restart the server:

```text
SEARCH_BACKEND=qdrant
QDRANT_URL=http://127.0.0.1:6333
```

Use `127.0.0.1`, not `localhost`: on Windows every request to `localhost` waits about 2 seconds first. The
program changes `localhost` itself. Without `QDRANT_URL`, Qdrant runs inside Python and keeps its data in
`data/qdrant`, which is fine for trying it out but not for a real deployment. The Qdrant dashboard is at
<http://127.0.0.1:6333/dashboard>. Data stays in a Docker volume after `docker compose down`;
`docker compose down -v` deletes it.

To add new papers without rebuilding, make their chunks with `preprocess.py` into a new file and run
`python scripts/index_qdrant.py --add data/new.chunks.jsonl`. A chunk with the same `chunk_id` is replaced.
The average chunk length saved at `--build` is kept, so run `--build` again after adding many papers.

`QDRANT_EXACT=true` (default) compares the question with every vector, like `index_dense.py`. Set it to
`false` for large collections: Qdrant then uses its faster approximate index (HNSW), which can miss a close
chunk now and then. The port is only open to this computer; set `QDRANT_API_KEY` before opening it to a
network (see `docker-compose.yml`).

## Evaluation

`eval/questions.jsonl` holds 56 test questions. Each was written for one chunk of a different paper, so that
chunk is the right answer. 32 are **keyword** questions that use the paper's own terms; 24 are **paraphrase**
questions that say the same thing in other words. `scripts/evaluate.py` searches every question and reports:

| Metric | Meaning |
| --- | --- |
| Hit@k | Share of questions whose chunk is in the top k results; the chatbot reads the top 6 |
| MRR@10 | Average of 1 / rank of the chunk (0 when it is not in the top 10) |
| nDCG@10 | Like MRR, but a lower rank loses less: 1 / log2(rank + 1) |
| Paper@k | Share of questions with any chunk of the right paper in the top k |

```powershell
python scripts/index_tfidf.py --build         # once: TF-IDF is compared too, but the chatbot does not use it
python scripts/evaluate.py                    # indexes from the files
python scripts/evaluate.py --backend qdrant   # indexes in Qdrant: the same numbers
```

Every run is saved to `eval/results/`, named by date, time and backend, e.g.
`eval/results/2026-12-22_153012_files.json`. It holds the metrics of each method for all, keyword and
paraphrase questions, the time per question, the Git commit used (`+changes` when files were edited since),
and the rank of the right chunk and paper for every question, so runs can be compared after a change.
`--output FILE` saves elsewhere; `--no-save` only prints.

Results on 13,991 chunks (355 papers), the same for the files and Qdrant:

| Method | Hit@1 | Hit@6 | Hit@10 | MRR@10 | Paper@6 | Hit@6 keyword | Hit@6 paraphrase |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF | 0.286 | 0.500 | 0.536 | 0.359 | 0.946 | 0.594 | 0.375 |
| BM25 | 0.286 | 0.571 | 0.607 | 0.394 | 0.946 | 0.719 | 0.375 |
| Dense | 0.393 | 0.643 | 0.786 | 0.508 | 0.964 | 0.781 | 0.458 |
| Hybrid | 0.393 | 0.643 | 0.750 | 0.494 | 0.982 | 0.781 | 0.458 |

What this shows:

- BM25 beats TF-IDF, mainly on keyword questions (Hit@6 0.719 against 0.594), probably because its
  term saturation and length normalization suit chunks of different lengths better than cosine similarity. Both are equal on paraphrase
  questions, because neither can match different words.
- Dense search beats both, most of all for paraphrase questions, where the words differ from the paper.
- Hybrid search is about as good as dense search alone: it ranked the right chunk higher on 13 questions and
  lower on 14. It finds the right paper most often (Paper@6 0.982).
- The right paper is almost always found, but the exact chunk only about 2 times in 3. Another chunk of the
  same paper may also answer the question, so Hit@k is a strict measure.
- 56 questions is a small set: one question is 1.8 percentage points, so small differences are not reliable.
  The questions were written after reading the chunks, so they may share more words with them than real
  users' questions would. Add more questions, ideally from real users, before tuning the search.

## Chatbot

The chatbot gives the best passages from hybrid search to an LLM, which answers using only
those passages and cites them as `[1]`, `[2]`. The LLM is an online service with a free tier:

| Provider | Create a key | Line in `.env` |
| --- | --- | --- |
| Google Gemini (default) | <https://aistudio.google.com/apikey> | `GEMINI_API_KEY=your-key` |
| Groq | <https://console.groq.com/keys> | `GROQ_API_KEY=your-key` |

Copy `.env.example` to `.env` and put your key in `.env`. Git ignores `.env`; never commit or
share a key (`copy .env.example .env`, then edit `.env`). Then start the web page (below).

The LLM is called through [LangChain](https://python.langchain.com)'s `ChatOpenAI`: both
providers accept OpenAI-style requests, so only the address, key and model differ
(see `PROVIDERS` in `backend/app/config.py`).

Your questions and the passages are sent to the provider. Google uses free-tier content to
improve its products, so do not type private information. Free tiers limit how many questions
you can ask per minute and per day. Models change over time; change the model in `config.py`.

The program checks that every cited number is a passage the LLM was given, and warns if not.
It cannot check that the passage really supports the statement, so read the source before
relying on an answer.

## Web page

The page is built with Vue and needs [Node.js](https://nodejs.org) 22.12 or newer. Add the API
key to `.env` first (see above).

```powershell
cd frontend
npm install
npm run build
cd ..
python -m uvicorn app.main:app --app-dir backend
```

Open <http://localhost:8000>. Click a number in an answer to read the passage behind it. The
**Chat | Search** switch at the top right changes mode: Search shows the best passages from
hybrid search, with each one's BM25 and dense rank, without calling the LLM. The chat remembers
the last 3 questions and answers, so follow-ups like "how is it measured?" work; reloading the
page or **New chat** clears it. Only your own computer can open the page. To change the page, keep the server running, run
`npm run dev` in `frontend`, and open the address it prints; edits show up at once.

## Category filtering

`primary_category` is a paper's main subject. `arxiv_categories` contains its
subject tags, including cross-listed categories.

The processor keeps a paper if `quant-ph` appears in `arxiv_categories`, or its
`primary_category` is `quant-ph`. For example, a paper with primary category
`hep-th` and tags `["hep-th", "quant-ph"]` is included.

This filter selects quantum physics broadly, including topics such as quantum
computing and entanglement. It does not classify papers into individual topics.
Category definitions are available in the
[arXiv taxonomy](https://arxiv.org/category_taxonomy).

To select another category, use `--category hep-th` or `--category gr-qc`.
Use `--category all` to disable filtering. Each category uses a separate default
output filename; `all` uses `data/physics.jsonl`.

## Processing steps

1. Stream only the needed source columns instead of downloading the full corpus.
2. Select papers matching the requested category.
3. Normalize Unicode to NFC and collapse repeated whitespace in titles and abstracts.
4. Skip papers with empty or missing abstracts.
5. Remove duplicates using paper IDs or SHA-256 hashes of cleaned title-plus-abstract text.
6. Append accepted papers to UTF-8 JSONL and save progress every 100 scanned records.

Cleaning preserves case, punctuation, equations and scientific symbols. It does
not check factual quality or detect near-duplicate papers. Chunking and tokenization
happen later in `preprocess.py`, and embeddings in `index_dense.py`.

`preprocess.py` also drops chunks that hold only references or acknowledgements, because
they match many queries without answering them. A chunk that also has a real passage of 40
or more words is kept whole. The remaining chunks keep their numbers, so there can be gaps.

## Saved fields

| Field | Meaning |
| --- | --- |
| `paper_id` | Source paper ID; falls back to arXiv ID or text hash if missing |
| `title` | Cleaned title |
| `abstract` | Cleaned abstract |
| `text` | Title and abstract joined by a blank line, ready for retrieval |
| `text_hash` | SHA-256 hash of `text`, used for deduplication |
| `primary_category` | Main arXiv subject category |
| `arxiv_categories` | All available arXiv category tags |
| `submission_date` | Submission date provided by the source |

JSONL stores one complete JSON object per line, rather than a single JSON array.
You can open it in a text editor or read one record at a time:

```python
import json

with open("data/physics-quant-ph.jsonl", encoding="utf-8") as papers:
    for line in papers:
        paper = json.loads(line)
        print(paper["title"])
```

## Resume progress and processing counts

The progress file stores the source identity, source offset, committed output size,
document count and processing counts. It is updated every 100 scanned records
and when a run finishes. On restart, the script discards any incomplete batch after
the saved progress, reloads saved IDs and hashes, and resumes processing. There is no
SQLite dependency. ID and hash sets grow in memory as the corpus grows; paper
text is processed one record at a time. Resuming replays earlier source records,
so restarting later in the corpus can take longer.

The source identity includes the exact Hugging Face commit and category. If the
upstream `main` revision changes, use `--revision COMMIT` with the commit from
your progress file's `source` value, or select a new output path. Do not edit the
JSONL or progress file manually, or run two ingestion processes against the same
output at once.

The same progress file contains scanned, inserted and skipped counts for the
current or most recent run, alongside the cumulative source offset and saved
document count. Its `status` is `in_progress` during ingestion and `completed`
when a run finishes successfully. There is no separate checkpoint or report file.

For a local JSONL source with the same input fields:

```powershell
python scripts/ingest.py --input-jsonl input/papers.jsonl --output data/local-quant-ph.jsonl --limit 1000
```

Keep the local input unchanged when resuming. Keep source attribution when
sharing processed data; consult the dataset card for licensing details.
