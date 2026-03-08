import os
import numpy as np
from typing import List, Dict, Any, TypedDict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from langchain_community.llms import Ollama

from sentence_transformers import CrossEncoder

# --- Configuration Constants ---
DEFAULT_SEMANTIC_WEIGHT = 0.7
DEFAULT_LEXICAL_WEIGHT = 0.3
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_RERANK_ALPHA = 0.5
DEFAULT_TOP_K = 3

# --- Helper Functions ---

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
    documents: List[Document]
    semantic_results: List[Tuple[Document, float]]
    lexical_results: List[Tuple[Document, float]]
    merged_results: List[Tuple[Document, float]]
    confidence: float
    answer: str
    trace: List[str]
    config: Dict[str, Any]  # Added config to state

# --- Retrieval Class ---

class HybridRetriever:
    def __init__(self, documents: List[Document]):
        self.documents = documents
        
        # Initialize Semantic Search
        # We check if documents exist, else skip (for empty test)
        if self.documents:
            print(f"Initializing Semantic Search with {len(self.documents)} documents...")
            # Using stronger BGE-base model on GPU
            model_name = "BAAI/bge-base-en-v1.5"
            print(f"Loading embedding model: {model_name}...")
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': 'cuda'},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # Batch ingestion to avoid OOM
            batch_size = 32
            print(f"Ingesting documents in batches of {batch_size}...")
            
            # Initialize with first batch
            first_batch = self.documents[:batch_size]
            self.vectorstore = FAISS.from_documents(first_batch, self.embeddings)
            
            # Add remaining batches
            for i in range(batch_size, len(self.documents), batch_size):
                batch = self.documents[i:i+batch_size]
                self.vectorstore.add_documents(batch)
                if i % 100 == 0:
                    print(f"Processed {i}/{len(self.documents)} documents...")
            
            print("Initializing Lexical Search (BM25)...")
            import re
            tokenized_corpus = [re.findall(r'\w+', doc.page_content.lower()) for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_corpus)
        else:
            self.vectorstore = None
            self.bm25 = None

    def semantic_search(self, query: str, k: int = DEFAULT_TOP_K) -> List[Tuple[Document, float]]:
        if not self.vectorstore: return []
        # Increase K to allow reranking to do its job
        k_search = k * 2 
        docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k_search)
        results = []
        for doc, score in docs_and_scores:
            # Score is L2 distance. Convert to similarity: 1 / (1 + distance)
            similarity = 1.0 / (1.0 + score)
            results.append((doc, similarity))
        # We return all candidates so merge step has more to work with
        return results

    def lexical_search(self, query: str, k: int = DEFAULT_TOP_K) -> List[Tuple[Document, float]]:
        if not self.bm25: return []
        
        # Better tokenization for BM25
        # Using simple regex-based tokenization instead of split()
        import re
        tokenized_query = re.findall(r'\w+', query.lower())
        
        scores = self.bm25.get_scores(tokenized_query)
        doc_scores = list(zip(self.documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        # Increase K to allow reranking
        k_search = k * 2
        return doc_scores[:k_search]

# --- Nodes ---

def retrieve_parallel(state: AgentState, retriever: HybridRetriever) -> AgentState:
    query = state["query"]
    mode = state.get("config", {}).get("mode", "hybrid")
    
    sem_results = []
    lex_results = []
    
    if mode == "vector_only":
        sem_results = retriever.semantic_search(query)
    elif mode == "lexical_only":
        lex_results = retriever.lexical_search(query)
    else: # hybrid
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_sem = executor.submit(retriever.semantic_search, query)
            future_lex = executor.submit(retriever.lexical_search, query)
            sem_results = future_sem.result()
            lex_results = future_lex.result()
            
    return {
        "semantic_results": sem_results,
        "lexical_results": lex_results,
        "trace": state.get("trace", []) + [f"Retrieval({mode})"]
    }

def merge_results(state: AgentState) -> AgentState:
    semantic = state["semantic_results"]
    lexical = state["lexical_results"]
    config = state.get("config", {})
    
    # Weights
    sem_w = config.get("semantic_weight", DEFAULT_SEMANTIC_WEIGHT)
    lex_w = config.get("lexical_weight", DEFAULT_LEXICAL_WEIGHT)
    
    doc_map = {}
    
    # Process Semantic
    if semantic:
        sem_scores = [s for _, s in semantic]
        norm_sem = normalize_scores(sem_scores)
        for i, (doc, _) in enumerate(semantic):
            doc_id = doc.metadata.get("id", str(i))
            if doc_id not in doc_map:
                doc_map[doc_id] = {"doc": doc, "sem": 0.0, "lex": 0.0, "raw_sem": 0.0}
            doc_map[doc_id]["sem"] = norm_sem[i]
            doc_map[doc_id]["raw_sem"] = sem_scores[i]

    # Process Lexical
    if lexical:
        lex_scores = [s for _, s in lexical]
        norm_lex = normalize_scores(lex_scores)
        for i, (doc, _) in enumerate(lexical):
            doc_id = doc.metadata.get("id", str(i))
            if doc_id not in doc_map:
                doc_map[doc_id] = {"doc": doc, "sem": 0.0, "lex": 0.0, "raw_sem": 0.0}
            doc_map[doc_id]["lex"] = norm_lex[i]
    
    merged = []
    for doc_data in doc_map.values():
        final_score = (sem_w * doc_data["sem"]) + (lex_w * doc_data["lex"])
        doc_data["doc"].metadata["semantic_score"] = doc_data.get("raw_sem", 0.0)
        doc_data["doc"].metadata["merged_score"] = final_score # Store merged score
        merged.append((doc_data["doc"], final_score))
    
    merged.sort(key=lambda x: x[1], reverse=True)
    # We keep more candidates here (e.g. 2*K) so Rerank has options
    top_merged = merged[:DEFAULT_TOP_K * 2]
    
    # Confidence
    top_doc = top_merged[0][0] if top_merged else None
    confidence = top_doc.metadata.get("semantic_score", 0.0) if top_doc else 0.0
    
    # Return merged results (can be more than K)
    # But for "merged_results" output to be used by "Generate" directly (if skipping rerank),
    # we should maybe trim it or let Generate handle it.
    # Actually, Generate currently uses `merged_results` if `documents` is missing.
    # So we should probably store the full candidates in a separate key or just slice in Generate.
    
    return {
        "merged_results": top_merged,
        "confidence": confidence,
        "trace": state.get("trace", []) + ["Merge"]
    }

def check_confidence_condition(state: AgentState) -> str:
    threshold = state.get("config", {}).get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
    enable_rerank = state.get("config", {}).get("enable_rerank", True)
    
    if enable_rerank and state["confidence"] < threshold:
        return "rerank"
    return "generate"

def rerank(state: AgentState) -> AgentState:
    alpha = state.get("config", {}).get("rerank_alpha", DEFAULT_RERANK_ALPHA)
    reranked = []
    for doc, orig_score in state["merged_results"]:
        sem_score = doc.metadata.get("semantic_score", 0.0)
        # Recalculate based on blend
        # Note: orig_score is already blended, but this step emphasizes semantic score again?
        # The paper says: s_new = alpha * cos(q, t) + (1-alpha) * s_orig
        new_score = (alpha * sem_score) + ((1 - alpha) * orig_score)
        reranked.append((doc, new_score))
    
    reranked.sort(key=lambda x: x[1], reverse=True)
    
    # Return Top K final
    return {
        "documents": [d for d, s in reranked[:DEFAULT_TOP_K]],
        "trace": state.get("trace", []) + ["Rerank"]
    }

def generate_answer(state: AgentState) -> AgentState:
    docs = state.get("documents")
    if not docs:
        docs = [d for d, s in state["merged_results"]]
    
    # Ensure we only use Top K
    docs = docs[:DEFAULT_TOP_K]
    
    context = "\n\n".join([f"[Source {d.metadata.get('id','?')}] {d.page_content}" for d in docs])
    
    # Mock generation or real LLM call
    answer = f"(Mock Answer) Based on {len(docs)} documents. Top source: {docs[0].page_content[:50]}..."
    
    return {
        "answer": answer,
        "trace": state.get("trace", []) + ["Generate"]
    }

# --- Pipeline Builder ---

def build_rag_pipeline(retriever: HybridRetriever):
    workflow = StateGraph(AgentState)
    
    # Wrap nodes to pass retriever
    workflow.add_node("retrieve", lambda s: retrieve_parallel(s, retriever))
    workflow.add_node("merge", merge_results)
    workflow.add_node("rerank", rerank)
    workflow.add_node("generate", generate_answer)
    
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "merge")
    
    workflow.add_conditional_edges(
        "merge",
        check_confidence_condition,
        {
            "rerank": "rerank",
            "generate": "generate"
        }
    )
    
    workflow.add_edge("rerank", "generate")
    workflow.add_edge("generate", END)
    
    return workflow.compile()
