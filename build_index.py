import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle

def build_index():
    print("Loading products.csv...")
    # df = pd.read_csv('products.csv') ---------------------->>>>>>>>>>>>>>>>> 1
    df = pd.read_csv('products_extended.csv')
    
    # Create text field for embedding
    df['text'] = df['title'] + ". " + df['description']
    
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Encoding texts to embeddings...")
    texts = df['text'].tolist()
    embeddings = model.encode(texts, show_progress_bar=True)
    
    # Normalize embeddings for cosine similarity via inner product
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)
    
    # Build FAISS index
    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product for normalized vectors = cosine similarity
    index.add(embeddings)
    
    # Save everything
    print("Saving files...")
    faiss.write_index(index, 'faiss_index.bin')
    np.save('embeddings.npy', embeddings)
    #df.to_csv('products_clean.csv', index=False)-------------------> 2
    df.to_csv('products_clean_extended.csv', index=False)
    
    # Save id_map (list of product_ids)
    id_map = df['product_id'].tolist()
    with open('id_map.pkl', 'wb') as f:
        pickle.dump(id_map, f)
    
    print(f"\n✓ Index built: {len(df)} items")
    print(f"  - faiss_index.bin")
    print(f"  - embeddings.npy")
    print(f"  - products_clean.csv")
    print(f"  - id_map.pkl")

if __name__ == '__main__':
    build_index()
