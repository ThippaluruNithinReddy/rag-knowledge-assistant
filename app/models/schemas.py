"""
This file defines the request and response data models used by the API.

Why it exists:
We need a clear and validated structure for the data that comes into
the API and the data that goes out of it. FastAPI uses these models to
validate requests, shape responses, and generate API documentation.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """
    Request body for the basic chat endpoint.
    """

    message: str = Field(..., description="The user's chat message.")
    provider: Literal["auto", "gemini", "groq"] = Field(
        default="auto",
        description="The LLM provider to use for this chat request.",
    )
    gemini_api_key: Optional[str] = Field(
        default=None,
        description="Optional Gemini key from the user. Used only for Gemini.",
    )
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Optional Groq key from the user. Used only for Groq.",
    )
    api_key: Optional[str] = Field(
        default=None,
        description=(
            "Older single key. Used only when provider is 'gemini' or 'groq', "
            "and ignored in 'auto' mode. Prefer gemini_api_key / groq_api_key."
        ),
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Controls creativity of response. Range 0.0-1.0.",
    )


class ChatResponse(BaseModel):
    """
    Response body returned by the basic chat endpoint.
    """

    answer: str = Field(..., description="The answer returned by the model.")
    provider: str = Field(..., description="The model provider name.")
    fallback_used: bool = Field(
        ..., description="Whether the response came from a fallback provider."
    )


class RAGRequest(BaseModel):
    """
    Request body for asking a question over uploaded documents.
    """

    question: str = Field(..., min_length=1, description="The user's question about the document.")
    provider: Literal["auto", "gemini", "groq"] = Field(
        default="auto",
        description="The LLM provider to use for this request.",
    )
    gemini_api_key: Optional[str] = Field(
        default=None,
        description=(
            "Optional Gemini key from the user. Used for Gemini answers and for "
            "embedding the question. Without it the server's key is used."
        ),
    )
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Optional Groq key from the user. Used only for Groq answers.",
    )
    api_key: Optional[str] = Field(
        default=None,
        description=(
            "Older single key. Used only when provider is 'gemini' or 'groq', "
            "and ignored in 'auto' mode. Prefer gemini_api_key / groq_api_key."
        ),
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Controls creativity of response. Range 0.0-1.0.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve for context.",
    )


class RAGResponse(BaseModel):
    """
    Response body returned by the RAG question-answering endpoint.
    """

    answer: str = Field(..., description="The answer generated from retrieved context.")
    sources: list[str] = Field(
        ..., description="The source filenames used to generate the answer."
    )
    answerable: bool = Field(
        ..., description="Whether the system found enough context to answer."
    )
    provider: str = Field(
        ..., description="The LLM provider that generated this answer."
    )
    fallback_used: bool = Field(
        ..., description="Whether the response came from a fallback provider."
    )


class DocumentUploadResponse(BaseModel):
    """
    Response body returned after a document is uploaded and processed.
    """

    filename: str = Field(..., description="The uploaded document filename.")
    chunks_created: int = Field(
        ..., description="The number of chunks created from the document."
    )
    chunk_size: int = Field(
        ..., description="The chunk size used for splitting."
    )
    chunk_overlap: int = Field(
        ..., description="The overlap size used for splitting."
    )
    message: str = Field(..., description="A short status message about the upload.")


class DocumentStatusResponse(BaseModel):
    """
    Response body describing the document indexed for the current session.
    """

    indexed: bool = Field(..., description="Whether a document index exists.")
    filename: Optional[str] = Field(default=None, description="The indexed document name.")
    chunks_created: Optional[int] = Field(default=None, description="Chunks in the index.")
    chunk_size: Optional[int] = Field(default=None, description="Chunk size used.")
    chunk_overlap: Optional[int] = Field(default=None, description="Chunk overlap used.")
