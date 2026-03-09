# RAG Benchmark Report

## Overview

Comparison of Vector Only, Hybrid, and Hybrid + Rerank strategies.

## Detailed Statistics

### Configuration: Vector Only

| Metric        | Mean   | 95% CI            | Std Dev | Min    | Max    |
| ------------- | ------ | ----------------- | ------- | ------ | ------ |
| ndcg          | 0.6518 | [0.6393, 0.6643]  | 0.2914  | 0.0000 | 1.0000 |
| mrr           | 0.8400 | [0.8261, 0.8539]  | 0.3237  | 0.0000 | 1.0000 |
| map           | 0.5769 | [0.5636, 0.5902]  | 0.3107  | 0.0000 | 1.0000 |
| hallucination | 0.2000 | [-0.3553, 0.7553] | 0.4000  | 0.0000 | 1.0000 |

### Configuration: Hybrid

| Metric        | Mean   | 95% CI            | Std Dev | Min    | Max    |
| ------------- | ------ | ----------------- | ------- | ------ | ------ |
| ndcg          | 0.6879 | [0.6756, 0.7002]  | 0.2878  | 0.0000 | 1.0000 |
| mrr           | 0.8584 | [0.8455, 0.8713]  | 0.3019  | 0.0000 | 1.0000 |
| map           | 0.6167 | [0.6033, 0.6302]  | 0.3139  | 0.0000 | 1.0000 |
| hallucination | 0.4000 | [-0.2801, 1.0801] | 0.4899  | 0.0000 | 1.0000 |

### Configuration: Hybrid + Rerank

| Metric        | Mean   | 95% CI            | Std Dev | Min    | Max    |
| ------------- | ------ | ----------------- | ------- | ------ | ------ |
| ndcg          | 0.7903 | [0.7804, 0.8003]  | 0.2325  | 0.0000 | 1.0000 |
| mrr           | 0.9449 | [0.9368, 0.9531]  | 0.1901  | 0.0000 | 1.0000 |
| map           | 0.7304 | [0.7186, 0.7422]  | 0.2762  | 0.0000 | 1.0000 |
| hallucination | 0.4000 | [-0.2801, 1.0801] | 0.4899  | 0.0000 | 1.0000 |

## Statistical Significance (T-Test)

**Comparison**: Vector Only vs. Hybrid + Rerank (nDCG)

- **T-Statistic**: -24.2949
- **P-Value**: 4.2169e-115

**Result**: Statistically Significant (p < 0.05)


### LOGS:

```
(TraeAI-3) C:\Users\UltraPc\Desktop\New folder (2) [1:1] $ python run_benchmark.py --num_samples 2000
--- Phase 1: Large Scale Retrieval Benchmark (N=2000) ---
Loading HotpotQA (distractor) dataset (taking first 2000)...
Injecting adversarial (keyword-heavy) data...
Loaded 2100 queries and 19409 unique documents.
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2...
Using device: cpu
Loading weights: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 7501.79it/s]
BertModel LOAD REPORT from: sentence-transformers/all-MiniLM-L6-v2
Key                     | Status     |  |
------------------------+------------+--+-
embeddings.position_ids | UNEXPECTED |  |

Notes:
- UNEXPECTED    :can be ignored when loading from different task/architecture; not ok if you expect identical arch.
Loading cached FAISS index...
Loading cached BM25 index...
Loaded index from local cache.
Loaded cached retrieval results from retrieval_results_2k.json

--- Phase 2: Generation Quality Benchmark (N=50) ---
Checking Ollama status (qwen2.5:3b)...
Ollama is running and model is ready.
Running generation on 5 samples (reduced for speed)...
  0%|                                                                                                                                          | 0/5 [00:00<?, ?it/s]Initializing Evaluator LLM (qwen2.5:3b)...
Evaluator LLM connected successfully.
Checking Ollama status (qwen2.5:3b)...
Ollama is running and model is ready.
Running generation on 5 samples (reduced for speed)...
  0%|                                                                                                                                          | 0/5 [00:00<?, ?it/s]Initializing Evaluator LLM (qwen2.5:3b)...
Evaluator LLM connected successfully.
Ollama is running and model is ready.
Running generation on 5 samples (reduced for speed)...
  0%|                                                                                                                                          | 0/5 [00:00<?, ?it/s]Initializing Evaluator LLM (qwen2.5:3b)...
Evaluator LLM connected successfully.
Running generation on 5 samples (reduced for speed)...
  0%|                                                                                                                                          | 0/5 [00:00<?, ?it/s]Initializing Evaluator LLM (qwen2.5:3b)...
Evaluator LLM connected successfully.
  0%|                                                                                                                                          | 0/5 [00:00<?, ?it/s]Initializing Evaluator LLM (qwen2.5:3b)...
Evaluator LLM connected successfully.
nitializing Evaluator LLM (qwen2.5:3b)...
Evaluator LLM connected successfully.
Loading Cross-Encoder model: cross-encoder/ms-marco-MiniLM-L-6-v2...
Evaluator LLM connected successfully.
Loading Cross-Encoder model: cross-encoder/ms-marco-MiniLM-L-6-v2...
Loading Cross-Encoder model: cross-encoder/ms-marco-MiniLM-L-6-v2...
Loading weights: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 105/105 [00:00<00:00, 7137.33it/s] 
BertForSequenceClassification LOAD REPORT from: cross-encoder/ms-marco-MiniLM-L-6-v2                                                         | 0/105 [00:00<?, ?it/s] 
Loading weights: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████| 105/105 [00:00<00:00, 7137.33it/s] 
BertForSequenceClassification LOAD REPORT from: cross-encoder/ms-marco-MiniLM-L-6-v2                                                         | 0/105 [00:00<?, ?it/s] 
Key                          | Status     |  |
BertForSequenceClassification LOAD REPORT from: cross-encoder/ms-marco-MiniLM-L-6-v2                                                         | 0/105 [00:00<?, ?it/s] 
Key                          | Status     |  |
Key                          | Status     |  |
-----------------------------+------------+--+-
bert.embeddings.position_ids | UNEXPECTED |  |

Notes:
- UNEXPECTED    :can be ignored when loading from different task/architecture; not ok if you expect identical arch.
100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5/5 [09:05<00:00, 109.06s/it] 

==================================================
BENCHMARK RESULTS REPORT
==================================================
  Configuration  ndcg (Mean)    ndcg (CI 95%)  mrr (Mean)     mrr (CI 95%)  map (Mean)     map (CI 95%)  hallucination (Mean) hallucination (CI 95%)
    Vector Only       0.6518 [0.6393, 0.6643]      0.8400 [0.8261, 0.8539]      0.5769 [0.5636, 0.5902]                   0.2      [-0.3553, 0.7553]
         Hybrid       0.6879 [0.6756, 0.7002]      0.8584 [0.8455, 0.8713]      0.6167 [0.6033, 0.6302]                   0.4      [-0.2801, 1.0801]
Hybrid + Rerank       0.7903 [0.7804, 0.8003]      0.9449 [0.9368, 0.9531]      0.7304 [0.7186, 0.7422]                   0.4      [-0.2801, 1.0801]
Detailed report saved to benchmark_report.md
```
