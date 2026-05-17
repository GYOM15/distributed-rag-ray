# Distributed RAG with Ray

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Ray-2.55-028CF0?logo=ray&logoColor=white" alt="Ray" />
  <img src="https://img.shields.io/badge/FAISS-1.7+-009999" alt="FAISS" />
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="HuggingFace" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License" />
</p>

A pedagogical exploration of distributing a **Retrieval-Augmented Generation
(RAG)** pipeline with [Ray](https://www.ray.io/). The notebook builds a small
RAG system on top of Wikipedia, then parallelizes the two most expensive
stages — **document chunking** and **embedding computation** — using Ray's
`@ray.remote` task model.

The project intentionally measures performance on a **single-machine,
CPU-only** environment (think Google Colab free tier) and reports the result
honestly. **Spoiler: Ray does not speed things up here.** That's not a bug —
it's the most interesting takeaway, and the README's
[Findings](#-key-findings) section explains why.

---

## 🧱 Architecture

```
┌──────────────┐    ┌─────────────────┐    ┌──────────────────────┐
│ Wikipedia    │    │ Ray task:       │    │ Ray task:            │
│ (HF dataset) │───▶│ chunk_text      │───▶│ encode_batch         │
│ 100 articles │    │ (paragraph +    │    │ (SentenceTransformer)│
└──────────────┘    │  length-based)  │    │  all-MiniLM-L6-v2    │
                    └─────────────────┘    └──────────────────────┘
                                                     │
                                                     ▼
                    ┌──────────────────┐    ┌─────────────────────┐
                    │ flan-t5-base     │    │ FAISS               │
                    │ (answer          │◀───│ IndexFlatL2         │
                    │  generation)     │    │ (similarity search) │
                    └──────────────────┘    └─────────────────────┘
                             ▲                       ▲
                             │                       │
                             └───────┬───────────────┘
                                     │
                                User query
```

**Pipeline stages:**

1. **Load** 100 Wikipedia articles via `datasets`.
2. **Chunk** each article into 500-char passages (distributed with Ray).
3. **Embed** all chunks with `all-MiniLM-L6-v2` in batches of 50 (distributed with Ray).
4. **Index** the 384-dim vectors with FAISS (`IndexFlatL2`).
5. **Search** the index with an embedded user query, retrieve top-k chunks.
6. **Generate** an answer with `google/flan-t5-base` from an augmented prompt.

---

## 🧪 Key findings

Running on a single-machine CPU environment, with the configuration above:

| Stage      | Sequential | Ray   | Speedup |
|------------|-----------:|------:|--------:|
| Chunking   | 0.04 s     | 0.18 s | **×0.25** (Ray slower) |
| Embeddings | 68.1 s     | 80.4 s | **×0.85** (Ray slower) |

**Ray adds overhead instead of saving time.** This is the expected outcome
for this setup, and understanding *why* is more valuable than chasing a fake
speedup:

- **Chunking is too cheap.** Each task runs in microseconds; Ray's
  serialization, scheduling, and inter-process communication cost more than
  the work itself.
- **Sentence-Transformers already batches in optimized C++/PyTorch.** Even
  with 38 parallel Ray tasks, all tasks compete for the same CPU cores and
  the same model weights — no real parallelism is gained.
- **No GPU, no cluster.** Ray's value is in scaling across many machines or
  GPUs. On one CPU laptop, you pay the orchestration tax with nothing to
  amortize it against.

**When Ray *would* pay off here:**

- Multi-node cluster with the dataset partitioned across workers.
- Heavier per-task workloads (e.g. encoding with a larger model, or LLM
  inference per chunk).
- I/O-bound stages (fetching documents from the web, parsing PDFs) where
  parallelism hides latency.

The lesson — *distribution is not free* — generalizes far beyond this
notebook.

---

## 🛠️ Stack

| Component | Library / Model | Role |
|-----------|-----------------|------|
| Orchestration | `ray` 2.55 | Parallelize chunking + embedding |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | 384-dim dense vectors |
| Vector store | `faiss-cpu` (`IndexFlatL2`) | Exact L2 similarity search |
| LLM | `transformers` (`google/flan-t5-base`) | Answer generation |
| Data | `datasets` (`wikimedia/wikipedia`, 20231101.simple) | Source corpus |

---

## 🚀 Quickstart

```bash
git clone https://github.com/GYOM15/distributed-rag-ray.git
cd distributed-rag-ray

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

jupyter notebook notebooks/rag_with_ray.ipynb
```

> The notebook runs end-to-end on a CPU. First-run downloads (~1 GB) include
> the Wikipedia subset, `all-MiniLM-L6-v2`, and `flan-t5-base`.

---

## 📂 Repository layout

```
distributed-rag-ray/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── rag_with_ray.ipynb   # End-to-end pipeline + benchmarks
```

---

## 📝 Acknowledgments

Originally developed as a team project in a graduate course on distributed
data processing at [UQAM](https://uqam.ca/) (2026). The implementation,
benchmarks, and documentation in this repository are my own.

---

## 📄 License

[MIT](LICENSE)
