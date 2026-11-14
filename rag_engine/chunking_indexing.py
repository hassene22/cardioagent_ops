"""
RAG Chunking & Embedding Indexing script for Qdrant Vector DB
Indexes European Society of Cardiology (ESC) Clinical Directives
"""
import json
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

client = QdrantClient(host="vector-db", port=6333)
model = SentenceTransformer("all-MiniLM-L6-v2")

COLLECTION_NAME = "esc_cardiology_guidelines"

def index_guidelines():
    with open("rag_engine/esc_guidelines.json") as f:
        docs = json.load(f)

    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )

    points = []
    for idx, doc in enumerate(docs):
        text = f"{doc['title']}: {doc['recommendation']}"
        vector = model.encode(text).tolist()
        points.append(PointStruct(id=idx, vector=vector, payload=doc))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Indexed {len(points)} ESC guidelines in Qdrant vector database.")

if __name__ == "__main__":
    index_guidelines()
