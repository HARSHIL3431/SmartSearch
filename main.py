from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import pickle
import re
from typing import Optional

app = FastAPI(title="Smart Search API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for search components
products_df = None
id_map = None
faiss_index = None
bm25 = None
model = None

def tokenize(text):
    """Simple tokenizer: lowercase and split by non-alphanumeric"""
    return re.findall(r'\w+', text.lower())

@app.on_event("startup")
async def startup_event():
    global products_df, id_map, faiss_index, bm25, model
    
    print("Loading data and models...")
    
    # Load products
    #products_df = pd.read_csv('products_clean.csv')------------------->>>>>>3
    products_df = pd.read_csv('products_clean_extended.csv')
    
    # Load id_map
    with open('id_map.pkl', 'rb') as f:
        id_map = pickle.load(f)
    
    # Load FAISS index
    faiss_index = faiss.read_index('faiss_index.bin')
    
    # Load sentence transformer model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Build BM25 index
    corpus = products_df['text'].tolist()
    tokenized_corpus = [tokenize(doc) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    
    print(f"✓ Loaded {len(products_df)} products")
    print(f"✓ FAISS index ready with {faiss_index.ntotal} vectors")
    print(f"✓ BM25 index ready")

@app.get("/")
async def root():
    return {
        "message": "Smart Search API is running!",
        "docs": "Visit /docs for interactive API documentation",
        "endpoints": {
            "/search": "Hybrid semantic + keyword search"
        }
    }

@app.get("/search")
async def search(
    q: str = Query(..., description="Search query"),
    k: int = Query(10, ge=1, le=100, description="Number of results to return"),
    alpha: float = Query(0.6, ge=0.0, le=1.0, description="Weight for semantic search (0=keyword only, 1=semantic only)"),
    category: Optional[str] = Query(None, description="Filter by category"),
    max_candidates: int = Query(50, ge=10, le=200, description="Maximum candidates for each search method")
):
    """
    Hybrid search combining semantic (FAISS) and keyword (BM25) search.
    
    - **q**: Search query text
    - **k**: Number of results to return
    - **alpha**: Balance between semantic (alpha) and keyword (1-alpha) search
    - **category**: Optional category filter
    - **max_candidates**: Number of candidates from each method before fusion
    """
    
    # Tokenize query
    query_tokens = tokenize(q)
    
    # 1. BM25 Keyword Search
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:max_candidates]
    bm25_score_dict = {idx: bm25_scores[idx] for idx in bm25_top_indices if bm25_scores[idx] > 0}
    
    # 2. FAISS Semantic Search
    query_embedding = model.encode([q])
    query_embedding = query_embedding.astype('float32')
    faiss.normalize_L2(query_embedding)
    
    distances, indices = faiss_index.search(query_embedding, max_candidates)
    faiss_score_dict = {int(indices[0][i]): float(distances[0][i]) for i in range(len(indices[0]))}
    
    # 3. Normalize scores to 0-1 range
    def min_max_normalize(score_dict):
        if not score_dict:
            return {}
        scores = list(score_dict.values())
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return {k: 1.0 for k in score_dict}
        return {k: (v - min_score) / (max_score - min_score) for k, v in score_dict.items()}
    
    bm25_normalized = min_max_normalize(bm25_score_dict)
    faiss_normalized = min_max_normalize(faiss_score_dict)
    
    # 4. Combine scores with alpha weighting
    all_indices = set(bm25_normalized.keys()) | set(faiss_normalized.keys())
    combined_scores = {}
    
    for idx in all_indices:
        semantic_score = faiss_normalized.get(idx, 0.0)
        keyword_score = bm25_normalized.get(idx, 0.0)
        combined_scores[idx] = alpha * semantic_score + (1 - alpha) * keyword_score
    
    # 5. Sort by combined score
    sorted_indices = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 6. Apply category filter if provided
    results = []
    for idx, score in sorted_indices:
        row = products_df.iloc[idx]
        
        # Category filter
        if category and row['category'] != category:
            continue
        
        results.append({
            "product_id": int(row['product_id']),
            "title": row['title'],
            "description": row['description'],
            "category": row['category'],
            "price": float(row['price']),
            "score": round(score, 4)
        })
        
        if len(results) >= k:
            break
    
    return {
        "query": q,
        "k": k,
        "alpha": alpha,
        "category": category,
        "count": len(results),
        "results": results
    }

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "products_loaded": len(products_df) if products_df is not None else 0,
        "faiss_vectors": faiss_index.ntotal if faiss_index is not None else 0
    }
