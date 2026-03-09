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
