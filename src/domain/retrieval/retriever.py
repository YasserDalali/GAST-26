import os
import pickle
import re
import torch
from typing import List, Tuple, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from src.core.config import Config

class HybridRetriever:
    def __init__(self, documents: List[Document], rebuild_cache: bool = False):
        self.documents = documents
        self.embeddings = None
        self.vectorstore = None
        self.bm25 = None
        
        # Initialize
        self._initialize_embeddings()
        
        if self.documents:
            # Check cache or rebuild
            if not rebuild_cache and self._load_cache():
                print("Loaded index from local cache.")
            else:
                print("Building new index (cache missing or rebuild requested)...")
                self._build_index()
                self._save_cache()

    def _initialize_embeddings(self):
        print(f"Loading embedding model: {Config.EMBEDDING_MODEL}...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {device}")
        
        # Using updated langchain_huggingface class
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )

    def _build_index(self):
        # 1. FAISS
        print(f"Ingesting {len(self.documents)} documents into FAISS...")
        batch_size = 32
        first_batch = self.documents[:batch_size]
        self.vectorstore = FAISS.from_documents(first_batch, self.embeddings)
        
        for i in range(batch_size, len(self.documents), batch_size):
            batch = self.documents[i:i+batch_size]
            self.vectorstore.add_documents(batch)
            if i % 500 == 0:
                print(f"Processed {i}/{len(self.documents)}...")
        
        # 2. BM25
        print("Building BM25 index...")
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        # Simple regex tokenization
        return re.findall(r'\w+', text.lower())

    def _save_cache(self):
        if not os.path.exists(Config.CACHE_DIR):
            os.makedirs(Config.CACHE_DIR)
            
        print(f"Saving FAISS index to {Config.FAISS_INDEX_PATH}...")
        self.vectorstore.save_local(Config.FAISS_INDEX_PATH)
        
        print(f"Saving BM25 index and documents to {Config.BM25_PATH}...")
        with open(Config.BM25_PATH, "wb") as f:
            pickle.dump({"bm25": self.bm25, "docs": self.documents}, f)

    def _load_cache(self) -> bool:
        if not os.path.exists(Config.FAISS_INDEX_PATH) or not os.path.exists(Config.BM25_PATH):
            return False
            
        try:
            print("Loading cached FAISS index...")
            # Allow dangerous deserialization since we trust local cache
            self.vectorstore = FAISS.load_local(
                Config.FAISS_INDEX_PATH, 
                self.embeddings, 
                allow_dangerous_deserialization=True
            )
            
            print("Loading cached BM25 index...")
            with open(Config.BM25_PATH, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                # Use cached docs to ensure alignment
                self.documents = data["docs"]
            return True
        except Exception as e:
            print(f"Cache load failed: {e}")
            return False

    def semantic_search(self, query: str, k: int = Config.TOP_K) -> List[Tuple[Document, float]]:
        if not self.vectorstore: return []
        # Get more candidates for potential reranking
        k_search = k * 5 
        docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k_search)
        results = []
        for doc, score in docs_and_scores:
            # Score is L2 distance. Convert to similarity: 1 / (1 + distance)
            similarity = 1.0 / (1.0 + score)
            results.append((doc, similarity))
        return results

    def lexical_search(self, query: str, k: int = Config.TOP_K) -> List[Tuple[Document, float]]:
        if not self.bm25: return []
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        doc_scores = list(zip(self.documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        k_search = k * 5
        return doc_scores[:k_search]
