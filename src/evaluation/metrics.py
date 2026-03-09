import numpy as np
import math
import re
import sys
from typing import List, Dict, Any, Tuple
from scipy import stats
from langchain_ollama import OllamaLLM

def calculate_ndcg(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    retrieved_ids = retrieved_ids[:k]
    dcg = 0.0
    idcg = 0.0
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(i + 2)
    num_relevant = len(relevant_ids)
    for i in range(min(num_relevant, k)):
        idcg += 1.0 / math.log2(i + 2)
    return dcg / idcg if idcg > 0.0 else 0.0

def calculate_mrr(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    retrieved_ids = retrieved_ids[:k]
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0

def calculate_map(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    retrieved_ids = retrieved_ids[:k]
    relevant_count = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            relevant_count += 1
            precision_sum += relevant_count / (i + 1)
    return precision_sum / len(relevant_ids) if relevant_ids else 0.0

# Global LLM instance to avoid recreation
_evaluator_llm = None

def get_evaluator_llm(model_name="qwen2.5:3b"):
    global _evaluator_llm
    if _evaluator_llm is None:
        try:
            print(f"Initializing Evaluator LLM ({model_name})...")
            _evaluator_llm = OllamaLLM(model=model_name, temperature=0.0)
            # Test connection
            _evaluator_llm.invoke("test")
            print("Evaluator LLM connected successfully.")
        except Exception as e:
            print(f"CRITICAL ERROR: Could not connect to Ollama ({model_name}).")
            print(f"Details: {e}")
            print("Please ensure Ollama is running and the model is pulled.")
            sys.exit(1) # Fail hard
    return _evaluator_llm

def evaluate_hallucination(question: str, context: str, answer: str) -> Dict[str, Any]:
    """
    Uses an LLM to evaluate if the answer is supported by the context.
    """
    llm = get_evaluator_llm()
    
    prompt = f"""
    [Instruction]
    You are an impartial judge evaluating whether an answer is fully supported by the provided context.
    
    [Context]
    {context}
    
    [Question]
    {question}
    
    [Answer]
    {answer}
    
    [Task]
    Does the Answer contain any information that is NOT supported by the Context? 
    - If the answer is fully supported, output: YES
    - If the answer contains hallucinated or unsupported info, output: NO
    
    Output ONLY "YES" or "NO".
    """
    
    try:
        result = llm.invoke(prompt).strip().upper()
        
        # Parse result
        if "YES" in result:
            return {"score": 1.0, "reason": "Supported by context"}
        elif "NO" in result:
            return {"score": 0.0, "reason": "Detected unsupported information"}
        else:
            # Fallback for ambiguous output, treat as fail or partial
            return {"score": 0.0, "reason": f"Ambiguous evaluator output: {result}"}
            
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return {"score": 0.0, "reason": f"Error: {str(e)}"}

def calculate_confidence_interval(data: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    if not data:
        return 0.0, 0.0, 0.0
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return m, m-h, m+h

def perform_ttest(data_a: List[float], data_b: List[float]) -> Dict[str, float]:
    if not data_a or not data_b:
        return {"t_stat": 0.0, "p_value": 1.0}
    t_stat, p_val = stats.ttest_rel(data_a, data_b)
    return {"t_stat": t_stat, "p_value": p_val}
