# Setup and run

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

## Reproducibility note

`run_benchmark.py --num_samples 2000` rebuilds the cached 2,000-question run; `retrieval_results_2k.json` is the cache it reads.
