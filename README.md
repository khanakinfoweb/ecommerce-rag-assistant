# Magento 2 AI RAG Product Search & Customer Support Assistant

An AI-powered Retrieval-Augmented Generation (RAG) microservice built with **FastAPI**, **ChromaDB**, **SentenceTransformers**, and **Groq LLM** to enable semantic product discovery and automated policy support for e-commerce stores.

## Key Engineering Highlights
- **Semantic Vector Search:** Converts Magento product descriptions and store policies into 384-dimensional dense embeddings using `all-MiniLM-L6-v2` and Cosine Similarity.
- **Real-Time Catalog Sync:** Exposes webhook ingestion endpoints to upsert product and policy updates directly into persistent **ChromaDB**.
- **Hallucination-Free RAG Pipeline:** Grounds LLM responses strictly in retrieved catalog context with relevance scores and source attribution, plus an extractive fallback mode.
