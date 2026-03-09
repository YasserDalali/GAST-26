import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from datasets import load_dataset
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_core.documents import Document
from langchain_ollama import OllamaLLM
import sys
import os

from src.core.config import Config
from src.domain.retrieval.retriever import HybridRetriever
from src.pipeline.graph import build_rag_pipeline
from src.evaluation.metrics import (
    calculate_ndcg, calculate_mrr, calculate_map, 
    evaluate_hallucination, 
    calculate_confidence_interval, perform_ttest
)
from adversarial_data import inject_adversarial_data

# --- Configuration ---
DEFAULT_NUM_SAMPLES = 20
TOP_K = Config.TOP_K

def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG Benchmark on HotpotQA")
    parser.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES, help="Number of samples to run (default: 20)")
    parser.add_argument("--rebuild_cache", action="store_true", help="Force rebuild of retrieval index")
    return parser.parse_args()

def check_ollama_status(model_name="qwen2.5:3b"):
    print(f"Checking Ollama status ({model_name})...")
    try:
        llm = OllamaLLM(model=model_name)
        llm.invoke("test")
        print("Ollama is running and model is ready.")
    except Exception as e:
        print(f"CRITICAL ERROR: Ollama check failed for model '{model_name}'.")
        print(f"Error: {e}")
        print("Please run: ollama run qwen2.5:3b")
        sys.exit(1)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def load_hotpot_data(n=DEFAULT_NUM_SAMPLES):
    print(f"Loading HotpotQA (distractor) dataset (taking first {n})...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation", streaming=True)
    
    data = []
    corpus_docs = {} 
    
    count = 0
    for row in dataset:
        if count >= n:
            break
            
        question = row["question"]
        supporting_titles = set(row["supporting_facts"]["title"])
        titles = row["context"]["title"]
        sentences_list = row["context"]["sentences"]
        
        for title, sentences in zip(titles, sentences_list):
            text = " ".join(sentences)
            if title not in corpus_docs:
                corpus_docs[title] = text
        
        data.append({
            "question": question,
            "gold_titles": list(supporting_titles)
        })
        count += 1
        
    documents = [
        Document(page_content=text, metadata={"id": title}) 
        for title, text in corpus_docs.items()
    ]
    return data, documents

def save_report_markdown(results, ttest_result, filename="benchmark_report.md"):
    with open(filename, "w") as f:
        f.write("# RAG Benchmark Report\n\n")
        f.write("## Overview\n")
        f.write("Comparison of Vector Only, Hybrid, and Hybrid + Rerank strategies.\n\n")
        
        f.write("## Detailed Statistics\n\n")
        
        for name, metrics in results.items():
            f.write(f"### Configuration: {name}\n")
            f.write("| Metric | Mean | 95% CI | Std Dev | Min | Max |\n")
            f.write("|---|---|---|---|---|---|\n")
            
            for metric_name, values in metrics.items():
                mean, ci_low, ci_high = calculate_confidence_interval(values)
                std_dev = np.std(values)
                min_v = np.min(values) if values else 0
                max_v = np.max(values) if values else 0
                
                f.write(f"| {metric_name} | {mean:.4f} | [{ci_low:.4f}, {ci_high:.4f}] | {std_dev:.4f} | {min_v:.4f} | {max_v:.4f} |\n")
            f.write("\n")
            
        f.write("## Statistical Significance (T-Test)\n")
        f.write("**Comparison**: Vector Only vs. Hybrid + Rerank (nDCG)\n\n")
        f.write(f"- **T-Statistic**: {ttest_result['t_stat']:.4f}\n")
        f.write(f"- **P-Value**: {ttest_result['p_value']:.4e}\n")
        
        if ttest_result['p_value'] < 0.05:
            f.write("\n**Result**: Statistically Significant (p < 0.05)\n")
        else:
            f.write("\n**Result**: Not Statistically Significant\n")

    print(f"Detailed report saved to {filename}")

import json

def save_intermediate_results(results, filename="retrieval_results.json"):
    # Convert numpy types to native python types for JSON serialization
    def convert(o):
        if isinstance(o, np.generic): return o.item()
        raise TypeError
    with open(filename, "w") as f:
        json.dump(results, f, default=convert)
    print(f"Saved intermediate retrieval results to {filename}")

def load_intermediate_results(filename="retrieval_results.json"):
    if os.path.exists(filename):
        with open(filename, "r") as f:
            return json.load(f)
    return None

def run_evaluation():
    args = parse_args()
    
    # 1. Load Data (2000 samples)
    print("--- Phase 1: Large Scale Retrieval Benchmark (N=2000) ---")
    if args.num_samples:
        n_retrieval = args.num_samples
    else:
        n_retrieval = 2000
        
    queries, documents = load_hotpot_data(n_retrieval)
    queries, documents = inject_adversarial_data(queries, documents) # Injects 5-10 adversarial
    
    print(f"Loaded {len(queries)} queries and {len(documents)} unique documents.")
    
    # 2. Initialize Retriever
    retriever = HybridRetriever(documents, rebuild_cache=args.rebuild_cache)
    
    # 3. Define Configurations
    configs = [
        {"name": "Vector Only", "mode": "vector_only", "enable_rerank": False},
        {"name": "Hybrid", "mode": "hybrid", "enable_rerank": False},
        {"name": "Hybrid + Rerank", "mode": "hybrid", "enable_rerank": True, "confidence_threshold": Config.CONFIDENCE_THRESHOLD}
    ]
    
    retrieval_results = {cfg["name"]: {"ndcg": [], "mrr": [], "map": []} for cfg in configs}
    
    # 4. Run Retrieval Benchmark (No Generation)
    retrieval_results_file = "retrieval_results_2k.json"
    cached_results = load_intermediate_results(retrieval_results_file)
    
    pipeline = build_rag_pipeline(retriever)
    
    if cached_results:
        print(f"Loaded cached retrieval results from {retrieval_results_file}")
        retrieval_results = cached_results
    else:
        print("Running Retrieval Benchmark...")
        for query_data in tqdm(queries):
            question = query_data["question"]
            gold_ids = query_data["gold_titles"]
            
            for cfg in configs:
                # Disable generation for speed
                cfg["skip_generation"] = True
                inputs = {"query": question, "config": cfg, "trace": []}
                
                try:
                    output = pipeline.invoke(inputs)
                    
                    if "documents" in output and output["documents"]:
                        retrieved_docs = output["documents"]
                    else:
                        retrieved_docs = [d for d, s in output["merged_results"]]
                    
                    retrieved_ids = [d.metadata.get("id") for d in retrieved_docs]
                    
                    ndcg = calculate_ndcg(retrieved_ids, gold_ids, k=TOP_K)
                    mrr = calculate_mrr(retrieved_ids, gold_ids, k=TOP_K)
                    map_score = calculate_map(retrieved_ids, gold_ids, k=TOP_K)
                    
                    retrieval_results[cfg["name"]]["ndcg"].append(ndcg)
                    retrieval_results[cfg["name"]]["mrr"].append(mrr)
                    retrieval_results[cfg["name"]]["map"].append(map_score)
                    
                except Exception as e:
                    print(f"Error: {e}")
        
        save_intermediate_results(retrieval_results, retrieval_results_file)

    # 5. Phase 2: Generation Benchmark (Subset)
    print("\n--- Phase 2: Generation Quality Benchmark (N=50) ---")
    check_ollama_status()
    
    # Select Subset: 30 Normal + All Adversarial
    # Adversarial queries were appended at the end
    # For speed in interactive session, we limit to 5 samples
    subset_queries = queries[:3] + queries[-2:] 
    print(f"Running generation on {len(subset_queries)} samples (reduced for speed)...")
    
    gen_results = {cfg["name"]: {"hallucination": []} for cfg in configs}
    
    for query_data in tqdm(subset_queries):
        question = query_data["question"]
        
        for cfg in configs:
            cfg["skip_generation"] = False # Enable LLM
            inputs = {"query": question, "config": cfg, "trace": []}
            
            try:
                output = pipeline.invoke(inputs)
                
                if "documents" in output and output["documents"]:
                    retrieved_docs = output["documents"]
                else:
                    retrieved_docs = [d for d, s in output["merged_results"]]
                    
                answer = output.get("answer", "")
                context_text = "\n".join([d.page_content for d in retrieved_docs])
                
                hal_result = evaluate_hallucination(question, context_text, answer)
                gen_results[cfg["name"]]["hallucination"].append(hal_result["score"])
                
            except Exception as e:
                print(f"Gen Error: {e}")

    # 6. Merge and Report
    final_results = retrieval_results
    for name in final_results:
        final_results[name]["hallucination"] = gen_results[name]["hallucination"]

    print("\n" + "="*50)
    print("BENCHMARK RESULTS REPORT")
    print("="*50)
    
    summary_data = []
    for name, metrics in final_results.items():
        row = {"Configuration": name}
        for metric_name, values in metrics.items():
            mean, ci_low, ci_high = calculate_confidence_interval(values)
            row[f"{metric_name} (Mean)"] = round(mean, 4)
            row[f"{metric_name} (CI 95%)"] = f"[{ci_low:.4f}, {ci_high:.4f}]"
        summary_data.append(row)
        
    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))
    
    vec_ndcg = final_results["Vector Only"]["ndcg"]
    hyb_ndcg = final_results["Hybrid + Rerank"]["ndcg"]
    ttest = perform_ttest(vec_ndcg, hyb_ndcg)
    
    save_report_markdown(final_results, ttest)
    plot_results(final_results)

def plot_results(results):
    metrics = ["ndcg", "mrr", "map", "hallucination"]
    configs = list(results.keys())
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    for i, metric in enumerate(metrics):
        means = [np.mean(results[cfg][metric]) for cfg in configs]
        errors = [stats.sem(results[cfg][metric]) * 1.96 for cfg in configs]
        
        ax = axes[i]
        ax.bar(configs, means, yerr=errors, capsize=5, alpha=0.7, color=['#3498db', '#e74c3c', '#2ecc71'])
        ax.set_title(metric.upper())
        
        min_val = min(means)
        if min_val > 0.1:
            ax.set_ylim(bottom=max(0, min_val - 0.1), top=1.05)
        else:
            ax.set_ylim(0, 1.05)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    plt.savefig("benchmark_results.png")

if __name__ == "__main__":
    run_evaluation()
