# Hybrid RAG Benchmark

This repository contains the code and data for the paper "Hybrid Retrieval Augmented Generation: Reliable and Accurate Question Answering".

## Structure

- `src/`: Source code for the RAG pipeline.
  - `core/`: Configuration and environment setup.
  - `domain/`: Retrieval and reranking logic.
  - `pipeline/`: LangGraph orchestration.
  - `evaluation/`: Metrics and benchmarking tools.
- `run_benchmark.py`: Main script to run the benchmark.
- `adversarial_data.py`: Data injection for stress testing.

## Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   (Note: You might need to install `torch` manually depending on your CUDA version).

2. Run benchmark:
   ```bash
   python run_benchmark.py --num_samples 50
   ```

## Results

See `benchmark_results.png` and `benchmark_report.md` for the latest run statistics.

## Detailed Architecture and Benchmark (A–Z)

This section provides a comprehensive, self-contained walkthrough of the system so a model can understand and reason about the codebase without direct access.

### Quick Summary
- Purpose: Hybrid Retrieval-Augmented Generation (RAG) combining dense semantic search (FAISS + Sentence-Transformers) with lexical search (BM25), optional Cross-Encoder reranking, and grounded answer generation.
- Orchestration: LangGraph state machine manages nodes for Retrieval → Merge → (optional) Rerank → Generate.
- Benchmarking: Two-phase benchmark on HotpotQA with adversarial injections; phase 1 focuses on retrieval metrics (nDCG, MRR, mAP), phase 2 evaluates hallucination rate for generation.
- Dependencies: langchain, langgraph, sentence-transformers, rank_bm25, faiss-cpu, datasets, matplotlib, scipy, pandas; optional GPU via torch.
- Key entry point: `run_benchmark.py` builds indices, runs pipeline configurations, computes metrics, and writes reports.

### Configuration
- Location: [config.py](file:///c:/Users/session/Desktop/projet-module/research-paper/src/core/config.py)
- Key settings:
  - Models: `EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"`, `CROSS_ENCODER_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"`
  - Paths: `CACHE_DIR="cache"`, `FAISS_INDEX_PATH="cache/faiss_index"`, `BM25_PATH="cache/bm25.pkl"`
  - RAG defaults: `SEMANTIC_WEIGHT=0.7`, `LEXICAL_WEIGHT=0.3`, `CONFIDENCE_THRESHOLD=0.5`, `TOP_K=3`
  - Environment: optional `HF_TOKEN` via `.env`
- Behavior: On import, `Config.validate()` warns if `HF_TOKEN` is missing and sets env vars when present.

### Data Ingestion
- HotpotQA loading: [run_benchmark.py:load_hotpot_data](file:///c:/Users/session/Desktop/projet-module/research-paper/run_benchmark.py#L46-L79)
  - Streams the distractor validation split via `datasets`.
  - Produces:
    - `queries`: question text + `gold_titles` (supporting titles per sample)
    - `documents`: `Document(page_content, metadata={"id": title})` for each article title
- Adversarial injection: [adversarial_data.py](file:///c:/Users/session/Desktop/projet-module/research-paper/adversarial_data.py)
  - Adds keyword-heavy, ID/code-like samples emphasizing BM25 strengths (error codes, protocol IDs, SKUs, statutes, etc.).

### Retrieval
- Class: `HybridRetriever` — [retriever.py](file:///c:/Users/session/Desktop/projet-module/research-paper/src/domain/retrieval/retriever.py)
  - Initializes `HuggingFaceEmbeddings` with `normalize_embeddings=True` and chooses device (CUDA if available else CPU).
  - Builds FAISS vector store in batches; persists to local cache.
  - Builds BM25 lexical index over regex-tokenized corpus; persists via pickle.
  - Loads from cache when available; rebuilds on failure or when requested.
- Semantic search: converts FAISS distance to similarity (`1/(1+distance)`), retrieves `k*5` candidates for rerank headroom.
- Lexical search: BM25 scores across corpus; sorts descending; returns top `k*5`.

### Orchestration
- State definition: `AgentState` in [graph.py](file:///c:/Users/session/Desktop/projet-module/research-paper/src/pipeline/graph.py)
- Nodes:
  - Retrieval: [retrieve_parallel](file:///c:/Users/session/Desktop/projet-module/research-paper/src/pipeline/graph.py#L38-L60) supports `vector_only`, `lexical_only`, `hybrid` (parallel via `ThreadPoolExecutor`).
  - Merge: [merge_results](file:///c:/Users/session/Desktop/projet-module/research-paper/src/pipeline/graph.py#L62-L114) normalizes per-channel scores, applies weighted fusion, writes `semantic_score`/`merged_score` metadata, retains `TOP_K*5`.
  - Rerank: [rerank_node](file:///c:/Users/session/Desktop/projet-module/research-paper/src/pipeline/graph.py#L125-L146) uses singleton Cross-Encoder when available; otherwise falls back to first `TOP_K`.
  - Generate: [generate_answer](file:///c:/Users/session/Desktop/projet-module/research-paper/src/pipeline/graph.py#L160-L199) concatenates source-tagged context, uses `OllamaLLM("qwen2.5:3b")`, can be skipped via `skip_generation`.
- Control flow: [build_rag_pipeline](file:///c:/Users/session/Desktop/projet-module/research-paper/src/pipeline/graph.py#L203-L226) sets edges `retrieve → merge → (conditional) rerank|generate → END`. Current condition routes to rerank when `enable_rerank` is true.

### Reranking
- Class: `Reranker` — [cross_encoder.py](file:///c:/Users/session/Desktop/projet-module/research-paper/src/domain/reranking/cross_encoder.py)
  - Singleton that loads `ms-marco MiniLM-L-6-v2` Cross-Encoder on CUDA/CPU.
  - Predicts pair scores for `[query, doc_text]`, sorts, and returns top `k`.
  - Graceful failure: if model load fails, returns fallback ordering.

### Generation
- LLM: `OllamaLLM(model="qwen2.5:3b")` — initialized lazily with temperature `0.0`.
- Prompt instructs answering strictly from given context; context is joined as `[Source {id}] {content}` blocks.
- Hallucination evaluation: [metrics.py:evaluate_hallucination](file:///c:/Users/session/Desktop/projet-module/research-paper/src/evaluation/metrics.py#L57-L99) uses an evaluator LLM (also `qwen2.5:3b`) to judge support; outputs binary YES/NO mapped to scores.

### Metrics
- Retrieval metrics: [metrics.py](file:///c:/Users/session/Desktop/projet-module/research-paper/src/evaluation/metrics.py)
  - nDCG@k: discounted gain vs. ideal DCG using membership in `gold_titles`.
  - MRR@k: reciprocal rank of first relevant hit.
  - mAP@k: average precision over ranks with relevant hits.
- Confidence intervals and significance:
  - CI 95% via t-distribution: [calculate_confidence_interval](file:///c:/Users/session/Desktop/projet-module/research-paper/src/evaluation/metrics.py#L100-L107)
  - Paired t-test comparing configurations: [perform_ttest](file:///c:/Users/session/Desktop/projet-module/research-paper/src/evaluation/metrics.py#L109-L113)

### Benchmarking Flow
- Entry point: [run_benchmark.py](file:///c:/Users/session/Desktop/projet-module/research-paper/run_benchmark.py)
- Phase 1 (Retrieval; default N=2000, overridable via `--num_samples`):
  - Load HotpotQA; inject adversarial; init `HybridRetriever`.
  - Build pipeline once; for each query and configuration:
    - Set `skip_generation=True`; invoke pipeline; collect retrieved doc IDs.
    - Compute nDCG/MRR/mAP and append metrics per configuration.
  - Save intermediate metrics to `retrieval_results_2k.json` for reuse.
- Configurations:
  - Vector Only: semantic only, no rerank.
  - Hybrid: semantic + lexical merge, no rerank.
  - Hybrid + Rerank: hybrid merge + Cross-Encoder rerank.
- Phase 2 (Generation; N=50, reduced to 5 for interactive speed):
  - Check Ollama; subset queries (first 3 + last 2, adversarials at end).
  - Enable generation; invoke pipeline; compute hallucination scores via evaluator LLM.
- Reporting:
  - Prints summary table (means and CIs).
  - Paired t-test on nDCG (Vector Only vs Hybrid + Rerank).
  - Writes `benchmark_report.md` and saves `benchmark_results.png`.

### Running Locally
```bash
pip install -r requirements.txt
# If needed:
pip install torch --index-url https://download.pytorch.org/whl/cu118  # adjust CUDA/CPU as appropriate

python run_benchmark.py --num_samples 50
# optionally force index rebuild:
python run_benchmark.py --num_samples 50 --rebuild_cache
```
- Outputs:
  - `cache/faiss_index`, `cache/bm25.pkl`
  - `retrieval_results_2k.json`
  - `benchmark_report.md`
  - `benchmark_results.png`

### Data Flow (End-to-End)
- Input: query string.
- Retrieval:
  - Vector: FAISS distance → similarity; return `k*5` candidates.
  - Lexical: BM25 scores; return `k*5` candidates.
- Merge: normalize per channel; `final = sem_w*sem + lex_w*lex`; sort; keep `TOP_K*5`.
- Rerank (optional): Cross-Encoder scores; keep `TOP_K`.
- Generation: build context with source tags; answer strictly from context; skippable via config.
- Evaluation: retrieval metrics vs `gold_titles`; hallucination via evaluator LLM.

### Design Choices and Rationale
- Hybrid retrieval: dense semantics + exact identifiers via BM25; normalization stabilizes scales across channels.
- Cross-Encoder rerank: precise query–doc scoring applied only on merged candidates.
- LangGraph orchestration: deterministic nodes/edges; easy toggles for benchmarking and debug.
- Caching: FAISS + BM25 caches enable fast re-runs; cached docs preserve BM25 alignment.

### Extensibility
- Retrieval: swap embedding models; improve tokenization or add TF-IDF channel.
- Merge: tune `SEMANTIC_WEIGHT`/`LEXICAL_WEIGHT`; consider learned fusion.
- Rerank: change Cross-Encoder or custom ranker.
- Generation: swap Ollama model; adjust prompts; add citation extraction from metadata.
- Metrics: add recall@k, precision@k, QA metrics (EM/F1) when gold answers are available.
- Benchmark: expand datasets; adjust subset policy and sample size for tighter CIs.

### Reliability and Performance
- LLM init checks: evaluator hard-exits if Ollama unavailable; generator falls back gracefully.
- Dataset loading: retry with exponential backoff for streaming.
- Cache loading: catches exceptions and rebuilds if loading fails.
- FAISS ingestion uses batching; semantic retrieval returns `k*5` for reranking headroom; generation subset limited for speed.

### Security and Limitations
- Cache deserialization assumes trusted local files; avoid untrusted caches.
- Confidence threshold not currently gating rerank; `enable_rerank` toggles rerank unconditionally.
- Adversarial examples emphasize lexical identifiers; may overrepresent hybrid gains for purely semantic tasks.
- Hallucination evaluation is binary; consider more nuanced scoring or multi-LLM consensus.
