from sentence_transformers import CrossEncoder
import torch
from typing import List, Tuple
from langchain_core.documents import Document

from src.core.config import Config

class Reranker:
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        self.model = None
        try:
            print(f"Loading Cross-Encoder model: {Config.CROSS_ENCODER_MODEL}...")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model = CrossEncoder(Config.CROSS_ENCODER_MODEL, device=device)
        except Exception as e:
            print(f"Failed to load CrossEncoder: {e}")
            self.model = None

    def rerank(self, query: str, documents: List[Document], top_k: int = Config.TOP_K) -> List[Tuple[Document, float]]:
        if not self.model or not documents:
            return [(d, 0.0) for d in documents[:top_k]]
            
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Combine and sort
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]
