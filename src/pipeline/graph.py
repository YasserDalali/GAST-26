from typing import List, Tuple, Dict, Any, TypedDict, Optional
from concurrent.futures import ThreadPoolExecutor
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM

from src.core.config import Config
from src.domain.retrieval.retriever import HybridRetriever
from src.domain.reranking.cross_encoder import Reranker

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
    config: Dict[str, Any]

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
    sem_w = config.get("semantic_weight", Config.SEMANTIC_WEIGHT)
    lex_w = config.get("lexical_weight", Config.LEXICAL_WEIGHT)
    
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
        doc_data["doc"].metadata["merged_score"] = final_score
        merged.append((doc_data["doc"], final_score))
    
    merged.sort(key=lambda x: x[1], reverse=True)
    
    # Keep more candidates for Rerank
    top_merged = merged[:Config.TOP_K * 5]
    
    # Confidence
    top_doc = top_merged[0][0] if top_merged else None
    confidence = top_doc.metadata.get("semantic_score", 0.0) if top_doc else 0.0
    
    return {
        "merged_results": top_merged,
        "confidence": confidence,
        "trace": state.get("trace", []) + ["Merge"]
    }

def check_confidence_condition(state: AgentState) -> str:
    threshold = state.get("config", {}).get("confidence_threshold", Config.CONFIDENCE_THRESHOLD)
    enable_rerank = state.get("config", {}).get("enable_rerank", True)
    
    if enable_rerank:
        return "rerank"
        
    return "generate"

def rerank_node(state: AgentState) -> AgentState:
    query = state["query"]
    docs = [doc for doc, score in state["merged_results"]]
    
    if not docs:
         return {"documents": [], "trace": state.get("trace", []) + ["Rerank(Empty)"]}

    reranker = Reranker.get_instance()
    
    if reranker.model:
        reranked_results = reranker.rerank(query, docs, top_k=Config.TOP_K)
        final_docs = [d for d, s in reranked_results]
        trace_tag = "Rerank(CrossEncoder)"
    else:
        # Fallback
        final_docs = docs[:Config.TOP_K]
        trace_tag = "Rerank(Fallback)"
    
    return {
        "documents": final_docs,
        "trace": state.get("trace", []) + [trace_tag]
    }

_generator_llm = None

def get_generator_llm(model_name="qwen2.5:3b"):
    global _generator_llm
    if _generator_llm is None:
        try:
            _generator_llm = OllamaLLM(model=model_name, temperature=0.0)
        except Exception as e:
            print(f"Generator LLM init failed: {e}")
            return None
    return _generator_llm

def generate_answer(state: AgentState) -> AgentState:
    docs = state.get("documents")
    if not docs:
        docs = [d for d, s in state["merged_results"]][:Config.TOP_K]
    
    # Check if we should skip generation (for speed in benchmarks)
    skip_gen = state.get("config", {}).get("skip_generation", False)
    if skip_gen:
        return {
            "answer": "(Skipped Generation)",
            "trace": state.get("trace", []) + ["Generate(Skipped)"]
        }
        
    query = state["query"]
    context = "\n\n".join([f"[Source {d.metadata.get('id','?')}] {d.page_content}" for d in docs])
    
    prompt = f"""
    Answer the question based ONLY on the context below.
    
    Context:
    {context}
    
    Question: {query}
    
    Answer:
    """
    
    llm = get_generator_llm()
    if llm:
        try:
            answer = llm.invoke(prompt)
        except Exception as e:
            answer = f"(Error generating answer: {e})"
    else:
        answer = "(LLM not available)"
    
    return {
        "answer": answer,
        "trace": state.get("trace", []) + ["Generate"]
    }

# --- Pipeline Builder ---

def build_rag_pipeline(retriever: HybridRetriever):
    workflow = StateGraph(AgentState)
    
    workflow.add_node("retrieve", lambda s: retrieve_parallel(s, retriever))
    workflow.add_node("merge", merge_results)
    workflow.add_node("rerank", rerank_node)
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
