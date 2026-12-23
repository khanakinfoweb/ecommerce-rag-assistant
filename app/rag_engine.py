import os
import logging
from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

try:
    from groq import Groq
except ImportError:
    Groq = None

load_dotenv()
logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_storage")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

class EcommerceRAGEngine:
    def __init__(self):
        # Persistent ChromaDB client
        self.client = chromadb.PersistentClient(path=CHROMA_PATH)
        # Local HuggingFace Embedding Model (runs offline, zero cost)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.collection = self.client.get_or_create_collection(
            name="magento_knowledge_base",
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"}
        )
        self.llm_client = Groq(api_key=GROQ_API_KEY) if (GROQ_API_KEY and Groq) else None

    def upsert_product(self, product: Dict[str, Any]):
        stock_text = "In Stock" if product["in_stock"] else "Out of Stock"
        document_text = (
            f"Product Name: {product['name']} (SKU: {product['sku']}). "
            f"Category: {product['category']}. Price: Rs. {product['price']}. "
            f"Availability: {stock_text}. Details: {product['description']}"
        )
        self.collection.upsert(
            ids=[f"prod_{product['sku']}"],
            documents=[document_text],
            metadatas=[{
                "type": "product",
                "title": product["name"],
                "sku": product["sku"],
                "price": float(product["price"]),
                "in_stock": bool(product["in_stock"])
            }]
        )

    def upsert_policy(self, policy: Dict[str, Any]):
        document_text = f"Store Policy - {policy['title']}: {policy['content']}"
        self.collection.upsert(
            ids=[f"pol_{policy['policy_id']}"],
            documents=[document_text],
            metadatas=[{
                "type": "policy",
                "title": policy["title"]
            }]
        )

    def ask(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        if self.collection.count() == 0:
            return {
                "question": question,
                "answer": "Knowledge base is empty. Please ingest products or policies first.",
                "sources": [],
                "mode": "empty"
            }

        # 1. Retrieve top-k semantically similar documents
        results = self.collection.query(
            query_texts=[question],
            n_results=min(top_k, self.collection.count())
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        ids = results["ids"][0]
        distances = results["distances"][0]

        sources = []
        context_blocks = []

        for doc_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
            similarity = round(max(0.0, 1.0 - dist), 3)
            sources.append({
                "id": doc_id,
                "type": meta.get("type", "unknown"),
                "title": meta.get("title", doc_id),
                "relevance_score": similarity,
                "snippet": doc_text
            })
            context_blocks.append(f"- {doc_text}")

        joined_context = "\n".join(context_blocks)

        # 2. Generate Answer (LLM if key available, else smart context synthesis)
        if self.llm_client:
            prompt = (
                "You are a helpful e-commerce shopping and support assistant for a Magento store. "
                "Answer the customer's question strictly using ONLY the provided context below. "
                "If the answer is not in the context, politely say you don't have that information.\n\n"
                f"Context:\n{joined_context}\n\n"
                f"Customer Question: {question}"
            )
            chat_completion = self.llm_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.2
            )
            answer = chat_completion.choices[0].message.content
            mode = "rag_llm_groq"
        else:
            top_matches = "\n".join([f"• {s['title']}: {s['snippet']}" for s in sources])
            answer = (
                "Based on our store catalog and policies, here are the most relevant matches:\n\n"
                f"{top_matches}"
            )
            mode = "semantic_search_fallback"

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "mode": mode
        }

# Singleton instance
rag_engine = EcommerceRAGEngine()
