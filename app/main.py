import logging
from fastapi import FastAPI, status
from app.rag_engine import rag_engine
from app.sample_catalog import SAMPLE_POLICIES, SAMPLE_PRODUCTS
from app.schemas import ChatQuery, ChatResponse, PolicyIngest, ProductIngest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Magento 2 AI RAG Product Search & Support Microservice",
    description="Semantic Vector Search (ChromaDB + SentenceTransformers) and RAG Chatbot for E-commerce.",
    version="1.0.0"
)

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "indexed_documents": rag_engine.collection.count(),
        "llm_enabled": rag_engine.llm_client is not None
    }

@app.post("/api/v1/rag/seed-sample-data", status_code=status.HTTP_201_CREATED, tags=["Knowledge Base Ingestion"])
def seed_magento_catalog():
    """Loads sample Magento products and store policies into ChromaDB Vector Store."""
    for prod in SAMPLE_PRODUCTS:
        rag_engine.upsert_product(prod)
    for pol in SAMPLE_POLICIES:
        rag_engine.upsert_policy(pol)

    return {
        "message": "Sample Magento catalog and policies indexed successfully!",
        "total_indexed_documents": rag_engine.collection.count()
    }

@app.post("/api/v1/rag/ingest/product", status_code=status.HTTP_201_CREATED, tags=["Knowledge Base Ingestion"])
def ingest_single_product(product: ProductIngest):
    """Webhook endpoint: Magento calls this when a product is created or updated."""
    rag_engine.upsert_product(product.model_dump())
    return {
        "message": f"Product {product.sku} indexed into vector database",
        "total_indexed_documents": rag_engine.collection.count()
    }

@app.post("/api/v1/rag/ingest/policy", status_code=status.HTTP_201_CREATED, tags=["Knowledge Base Ingestion"])
def ingest_single_policy(policy: PolicyIngest):
    """Ingests or updates store policies (returns, shipping, warranty)."""
    rag_engine.upsert_policy(policy.model_dump())
    return {
        "message": f"Policy {policy.policy_id} indexed into vector database",
        "total_indexed_documents": rag_engine.collection.count()
    }

@app.post("/api/v1/rag/ask", response_model=ChatResponse, tags=["AI Shopping & Support Assistant"])
def ask_ai_assistant(query: ChatQuery):
    """Semantic search + RAG endpoint answering customer product and policy queries."""
    return rag_engine.ask(question=query.question, top_k=query.top_k)
