import os
import numpy as np
import time
from typing import List, Dict, Any, TypedDict, Tuple, Annotated, Optional
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from langchain_community.llms import Ollama
import operator
from concurrent.futures import ThreadPoolExecutor

# --- Configuration ---
SEMANTIC_WEIGHT = 0.7
LEXICAL_WEIGHT = 0.3
CONFIDENCE_THRESHOLD = 0.5
RERANK_ALPHA = 0.5  # Weight for cosine similarity in reranking
TOP_K = 3

# --- Mock Data ---
CORPUS = [
    "Retrieval Augmented Generation (RAG) enhances LLMs by providing external knowledge.",
    "Hybrid retrieval combines vector search and keyword search (like BM25) for better results.",
    "Dense vector retrieval captures semantic meaning but may miss exact keyword matches.",
    "Lexical search is good for specific terms, product names, or IDs.",
    "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
    "Confidence gating allows the system to choose when to perform expensive reranking.",
    "Ollama allows running large language models locally.",
    "FastAPI is a modern, fast (high-performance) web framework for building APIs with Python.",
    "Vector databases like Qdrant or FAISS store embeddings for fast similarity search.",
    "Hallucination in LLMs can be reduced by grounding answers in retrieved context."
]

# --- Helper Functions ---

def create_documents(texts: List[str]) -> List[Document]:
    return [Document(page_content=t, metadata={"id": i}) for i, t in enumerate(texts)]

def normalize_scores(scores: List[float]) -> List[float]:
    """Min-Max normalization to [0, 1] range."""
    if not scores:
        return []
    min_s = min(scores)
    max_s = max(scores)
    if max_s == min_s:
        return [1.0] * len(scores) if max_s > 0 else [0.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

# --- State Definition ---

class AgentState(TypedDict):
    query: str
    documents: List[Document]  # Final retrieved documents for generation
    semantic_results: List[Tuple[Document, float]]
    lexical_results: List[Tuple[Document, float]]
    merged_results: List[Tuple[Document, float]] # Docs with combined scores
    confidence: float
    answer: str
    trace: List[str] # To track the path taken

# --- Retrieval Classes ---

class HybridRetriever:
    def __init__(self, texts: List[str]):
        self.documents = create_documents(texts)
        
        # Initialize Semantic Search (Vector)
        print("Initializing Semantic Search (HuggingFace Embeddings)...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = FAISS.from_documents(self.documents, self.embeddings)
        
        # Initialize Lexical Search (BM25)
        print("Initializing Lexical Search (BM25)...")
        tokenized_corpus = [doc.page_content.split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def semantic_search(self, query: str, k: int = TOP_K) -> List[Tuple[Document, float]]:
        # FAISS default is L2 distance (lower is better).
        # We want similarity (higher is better).
        # We will use L2 and convert to similarity: 1 / (1 + distance)
        docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        results = []
        for doc, score in docs_and_scores:
            # Score is L2 distance.
            similarity = 1.0 / (1.0 + score)
            results.append((doc, similarity))
        return results

    def lexical_search(self, query: str, k: int = TOP_K) -> List[Tuple[Document, float]]:
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        # Pair docs with scores
        doc_scores = list(zip(self.documents, scores))
        # Sort by score desc
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        return doc_scores[:k]

# Global instance
retriever_instance = None
def get_retriever():
    global retriever_instance
    if retriever_instance is None:
        retriever_instance = HybridRetriever(CORPUS)
    return retriever_instance

# --- Nodes ---

def retrieve_parallel(state: AgentState) -> AgentState:
    print("\n--- Node: Parallel Retrieval (Semantic & Lexical) ---")
    retriever = get_retriever()
    query = state["query"]
    
    # Execute in parallel threads
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_sem = executor.submit(retriever.semantic_search, query)
        future_lex = executor.submit(retriever.lexical_search, query)
        
        sem_results = future_sem.result()
        lex_results = future_lex.result()
        
    return {
        "semantic_results": sem_results,
        "lexical_results": lex_results,
        "trace": state.get("trace", []) + ["Parallel Retrieval"]
    }

def merge_results(state: AgentState) -> AgentState:
    print("--- Node: Merge Results ---")
    semantic = state["semantic_results"]
    lexical = state["lexical_results"]
    
    # Create a map of doc_id -> {doc, sem_score, lex_score}
    doc_map = {}
    
    # Process Semantic
    sem_scores = [s for _, s in semantic]
    norm_sem = normalize_scores(sem_scores)
    for i, (doc, _) in enumerate(semantic):
        doc_id = doc.metadata["id"]
        if doc_id not in doc_map:
            doc_map[doc_id] = {"doc": doc, "sem": 0.0, "lex": 0.0, "raw_sem": 0.0}
        doc_map[doc_id]["sem"] = norm_sem[i]
        doc_map[doc_id]["raw_sem"] = sem_scores[i]

    # Process Lexical
    lex_scores = [s for _, s in lexical]
    norm_lex = normalize_scores(lex_scores)
    for i, (doc, _) in enumerate(lexical):
        doc_id = doc.metadata["id"]
        if doc_id not in doc_map:
            doc_map[doc_id] = {"doc": doc, "sem": 0.0, "lex": 0.0, "raw_sem": 0.0}
        doc_map[doc_id]["lex"] = norm_lex[i]
    
    # Calculate Weighted Sum
    merged = []
    for doc_data in doc_map.values():
        final_score = (SEMANTIC_WEIGHT * doc_data["sem"]) + (LEXICAL_WEIGHT * doc_data["lex"])
        # Store RAW semantic score for reranking usage and confidence
        doc_data["doc"].metadata["semantic_score"] = doc_data.get("raw_sem", 0.0)
        merged.append((doc_data["doc"], final_score))
    
    # Sort by final score
    merged.sort(key=lambda x: x[1], reverse=True)
    top_merged = merged[:TOP_K]
    
    # Calculate Confidence
    # Use raw semantic score of the top result
    top_doc = top_merged[0][0] if top_merged else None
    confidence = top_doc.metadata.get("semantic_score", 0.0) if top_doc else 0.0
    
    return {
        "merged_results": top_merged,
        "confidence": confidence,
        "trace": state.get("trace", []) + ["Merge"]
    }

def check_confidence_condition(state: AgentState) -> str:
    print(f"--- Check Confidence: {state['confidence']:.4f} (Threshold: {CONFIDENCE_THRESHOLD}) ---")
    if state["confidence"] < CONFIDENCE_THRESHOLD:
        print("-> Confidence LOW. Routing to Rerank.")
        return "rerank"
    else:
        print("-> Confidence HIGH. Routing to Generate.")
        return "generate"

def rerank(state: AgentState) -> AgentState:
    print("--- Node: Rerank ---")
    # Paper Eq 3: s_new = alpha * cos(q, t) + (1-alpha) * s_orig
    reranked = []
    for doc, orig_score in state["merged_results"]:
        sem_score = doc.metadata.get("semantic_score", 0.0)
        new_score = (RERANK_ALPHA * sem_score) + ((1 - RERANK_ALPHA) * orig_score)
        reranked.append((doc, new_score))
    
    # Re-sort
    reranked.sort(key=lambda x: x[1], reverse=True)
    
    return {
        "documents": [d for d, s in reranked],
        "trace": state.get("trace", []) + ["Rerank"]
    }

def generate_answer(state: AgentState) -> AgentState:
    print("--- Node: Generate ---")
    # If documents not set (skipped rerank), use merged_results docs
    docs = state.get("documents")
    if not docs:
        docs = [d for d, s in state["merged_results"]]
    
    context = "\n\n".join([f"[Source {d.metadata['id']}] {d.page_content}" for d in docs])
    
    prompt = f"Answer based on context:\n{context}\n\nQuestion: {state['query']}"
    
    # Try using Ollama if available, else mock
    answer = ""
    try:
        # Check if Ollama is reachable (simple check)
        # Or just try invoking
        # llm = Ollama(model="llama3") 
        # answer = llm.invoke(prompt)
        raise Exception("Skipping actual LLM call for demo speed/reliability")
    except Exception:
        answer = f"(Mock LLM Output) Based on the retrieved documents, the answer to '{state['query']}' is related to: {docs[0].page_content[:50]}..."

    return {
        "answer": answer,
        "trace": state.get("trace", []) + ["Generate"]
    }

# --- Graph Construction ---

def build_graph():
    workflow = StateGraph(AgentState)
    
    # Add Nodes
    workflow.add_node("retrieve_parallel", retrieve_parallel)
    workflow.add_node("merge_results", merge_results)
    workflow.add_node("rerank", rerank)
    workflow.add_node("generate", generate_answer)
    
    # Add Edges
    workflow.set_entry_point("retrieve_parallel")
    workflow.add_edge("retrieve_parallel", "merge_results")
    
    # Conditional Edge
    workflow.add_conditional_edges(
        "merge_results",
        check_confidence_condition,
        {
            "rerank": "rerank",
            "generate": "generate"
        }
    )
    
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)
    
    return workflow.compile()

# --- Execution ---

if __name__ == "__main__":
    app = build_graph()
    
    # Test Query 1: High Confidence
    query1 = "What provides external knowledge to LLMs?"
    print(f"\nRunning Query 1: '{query1}'")
    result1 = app.invoke({"query": query1})
    print(f"Final Answer: {result1['answer']}")
    print(f"Path: {' -> '.join(result1['trace'])}")
    print("-" * 50)
    
    # Test Query 2: Low Confidence (Ambiguous)
    query2 = "Tell me about bananas."
    print(f"\nRunning Query 2: '{query2}'")
    result2 = app.invoke({"query": query2})
    print(f"Final Answer: {result2['answer']}")
    print(f"Path: {' -> '.join(result2['trace'])}")
