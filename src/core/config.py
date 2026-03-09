import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

class Config:
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    # Model Configs
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Paths
    CACHE_DIR = "cache"
    FAISS_INDEX_PATH = os.path.join(CACHE_DIR, "faiss_index")
    BM25_PATH = os.path.join(CACHE_DIR, "bm25.pkl")
    
    # RAG Defaults
    SEMANTIC_WEIGHT = 0.7
    LEXICAL_WEIGHT = 0.3
    CONFIDENCE_THRESHOLD = 0.5
    RERANK_ALPHA = 0.5
    TOP_K = 3

    @classmethod
    def validate(cls):
        if not cls.HF_TOKEN:
            print("WARNING: HF_TOKEN is not set. Rate limits may apply.")
        else:
            # Set HF_TOKEN env var explicitly for libraries that look for it
            os.environ["HF_TOKEN"] = cls.HF_TOKEN
            os.environ["HUGGING_FACE_HUB_TOKEN"] = cls.HF_TOKEN

# Ensure validation runs on import
Config.validate()
