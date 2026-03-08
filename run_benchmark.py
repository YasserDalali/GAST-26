import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from datasets import load_dataset
from tqdm import tqdm
from langchain_core.documents import Document

from rag_module import HybridRetriever, build_rag_pipeline
from benchmark_utils import (
    calculate_ndcg, calculate_mrr, calculate_map, 
    evaluate_hallucination, 
    calculate_confidence_interval, perform_ttest
)

import argparse

# --- Configuration ---
DEFAULT_NUM_SAMPLES = 20
TOP_K = 5

def parse_args():
    parser = argparse.ArgumentParser(description="Run RAG Benchmark on HotpotQA")
    parser.add_argument("--num_samples", type=int, default=DEFAULT_NUM_SAMPLES, help="Number of samples to run (default: 20)")
    return parser.parse_args()

def load_hotpot_data(n=DEFAULT_NUM_SAMPLES):
    print(f"Loading HotpotQA (distractor) dataset (taking first {n})...")
    # Using 'distractor' split which provides context paragraphs
    dataset = load_dataset("hotpot_qa", "distractor", split="validation", streaming=True)
    
    data = []
    corpus_docs = {} # Map title -> text (to avoid duplicates)
    
    count = 0
    for row in dataset:
        if count >= n:
            break
            
        question = row["question"]
        supporting_titles = set(row["supporting_facts"]["title"])
        
        # Process Context
        # Context is {title: [], sentences: []}
        titles = row["context"]["title"]
        sentences_list = row["context"]["sentences"]
        
        # Add to global corpus
        for title, sentences in zip(titles, sentences_list):
            text = " ".join(sentences)
            if title not in corpus_docs:
                corpus_docs[title] = text
        
        data.append({
            "question": question,
            "gold_titles": list(supporting_titles)
        })
        count += 1
        
    # Create Document objects for the retriever
    documents = [
        Document(page_content=text, metadata={"id": title}) 
        for title, text in corpus_docs.items()
    ]
    
    return data, documents

def run_evaluation():
    args = parse_args()
    num_samples = args.num_samples
    
    # 1. Load Data
    if args.num_samples:
        queries, documents = load_hotpot_data(args.num_samples)
    else:
        queries, documents = load_hotpot_data(DEFAULT_NUM_SAMPLES)
    print(f"Loaded {len(queries)} queries and {len(documents)} unique documents.")
    
    # 2. Initialize Retriever
    retriever = HybridRetriever(documents)
    
    # 3. Define Configurations
    configs = [
        {"name": "Vector Only", "mode": "vector_only", "enable_rerank": False},
        {"name": "Hybrid", "mode": "hybrid", "enable_rerank": False},
        {"name": "Hybrid + Rerank", "mode": "hybrid", "enable_rerank": True, "confidence_threshold": 0.6}
    ]
    
    results = {cfg["name"]: {"ndcg": [], "mrr": [], "map": [], "hallucination": []} for cfg in configs}
    
    # 4. Run Benchmark
    print("Starting Benchmark...")
    
    for query_data in tqdm(queries):
        question = query_data["question"]
        gold_ids = query_data["gold_titles"]
        
        for cfg in configs:
            # Build pipeline for this config
            # (In a real app, we might just reconfigure the state, but here we rebuild/re-run logic)
            # Actually, our rag_module allows passing config in state.
            pipeline = build_rag_pipeline(retriever)
            
            # Run Pipeline
            inputs = {
                "query": question, 
                "config": cfg,
                "trace": []
            }
            
            try:
                output = pipeline.invoke(inputs)
                
                # Extract Retrieved Docs
                # The output key depends on the last node. 
                # If rerank ran, it's in 'documents' or passed to generate.
                # Let's look at the 'merged_results' or 'documents' in state.
                # Our 'generate' node puts final docs in context string but doesn't explicitly return list in state['documents'] 
                # unless rerank set it.
                # However, 'merged_results' is always populated.
                # If rerank happened, 'documents' is populated.
                
                if "documents" in output and output["documents"]:
                    retrieved_docs = output["documents"]
                else:
                    retrieved_docs = [d for d, s in output["merged_results"]]
                
                retrieved_ids = [d.metadata.get("id") for d in retrieved_docs]
                
                # Compute Retrieval Metrics
                ndcg = calculate_ndcg(retrieved_ids, gold_ids, k=TOP_K)
                mrr = calculate_mrr(retrieved_ids, gold_ids, k=TOP_K)
                map_score = calculate_map(retrieved_ids, gold_ids, k=TOP_K)
                
                # Compute Hallucination Score (Mock/LLM)
                # We need context and answer
                answer = output.get("answer", "")
                context_text = "\n".join([d.page_content for d in retrieved_docs])
                
                # Only run hallucination check for "Hybrid + Rerank" to save time/tokens? 
                # Or run for all. Let's run for all.
                hal_result = evaluate_hallucination(question, context_text, answer)
                hal_score = hal_result["score"]
                
                results[cfg["name"]]["ndcg"].append(ndcg)
                results[cfg["name"]]["mrr"].append(mrr)
                results[cfg["name"]]["map"].append(map_score)
                results[cfg["name"]]["hallucination"].append(hal_score)
                
            except Exception as e:
                print(f"Error processing query '{question}' with config {cfg['name']}: {e}")

    # 5. Statistical Analysis & Reporting
    print("\n" + "="*50)
    print("BENCHMARK RESULTS REPORT")
    print("="*50)
    
    summary_data = []
    
    for name, metrics in results.items():
        row = {"Configuration": name}
        for metric_name, values in metrics.items():
            mean, ci_low, ci_high = calculate_confidence_interval(values)
            row[f"{metric_name} (Mean)"] = round(mean, 4)
            row[f"{metric_name} (CI 95%)"] = f"[{ci_low:.4f}, {ci_high:.4f}]"
        summary_data.append(row)
        
    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))
    
    # Statistical Tests (Vector vs Hybrid+Rerank)
    print("\n--- Statistical Significance (Vector Only vs Hybrid + Rerank) ---")
    vec_ndcg = results["Vector Only"]["ndcg"]
    hyb_ndcg = results["Hybrid + Rerank"]["ndcg"]
    ttest = perform_ttest(vec_ndcg, hyb_ndcg)
    print(f"nDCG T-Test: t={ttest['t_stat']:.4f}, p={ttest['p_value']:.4f}")
    if ttest['p_value'] < 0.05:
        print("Result: Statistically Significant Difference (p < 0.05)")
    else:
        print("Result: No Statistically Significant Difference")

    # 6. Visualization
    plot_results(results)

def plot_results(results):
    metrics = ["ndcg", "mrr", "map", "hallucination"]
    configs = list(results.keys())
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    for i, metric in enumerate(metrics):
        means = [np.mean(results[cfg][metric]) for cfg in configs]
        errors = [stats.sem(results[cfg][metric]) * 1.96 for cfg in configs] # 95% CI approx
        
        ax = axes[i]
        ax.bar(configs, means, yerr=errors, capsize=5, alpha=0.7, color=['#3498db', '#e74c3c', '#2ecc71'])
        ax.set_title(metric.upper())
        
        # Dynamic Y-Axis Scaling: Start from (min - 0.1)
        min_val = min(means)
        if min_val > 0.1:
            ax.set_ylim(bottom=max(0, min_val - 0.1), top=1.05) # Cap at 1.05
        else:
            ax.set_ylim(0, 1.05)
            
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    plt.savefig("benchmark_results.png")
    print("\nPlot saved to benchmark_results.png")

if __name__ == "__main__":
    run_evaluation()
