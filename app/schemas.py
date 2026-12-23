from typing import List, Optional
from pydantic import BaseModel, Field

class ProductIngest(BaseModel):
    sku: str = Field(min_length=2)
    name: str
    category: str
    price: float = Field(ge=0)
    description: str
    in_stock: bool = True

class PolicyIngest(BaseModel):
    policy_id: str
    title: str
    content: str

class ChatQuery(BaseModel):
    question: str = Field(min_length=3, description="Customer question in natural language")
    top_k: int = Field(default=3, ge=1, le=10)

class RetrievedSource(BaseModel):
    id: str
    type: str
    title: str
    relevance_score: float
    snippet: str

class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: List[RetrievedSource]
    mode: str
