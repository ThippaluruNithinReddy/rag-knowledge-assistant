"""
This file contains RAG-related API endpoints.

Why it exists:
We keep document upload and retrieval-based question answering routes
separate from basic chat routes so the document workflow stays clean,
testable, and easy to understand.

Each browser sends an X-Session-Id header, so every visitor gets a private
index and one person's upload never replaces another's. Requests without the
header (curl, /docs) use the shared default index.
"""

import json
import logging
import re
from pathlib import Path

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile, status

from app.models.schemas import (
    DocumentStatusResponse,
    DocumentUploadResponse,
    RAGRequest,
    RAGResponse,
)
from app.services.chunker import chunk_documents
from app.services.document_loader import load_document
from app.services.errors import classify_error
from app.services.rag_chain import run_rag
from app.services.vector_store import create_and_save_store, index_exists, load_store

router = APIRouter(tags=["rag"])

logger = logging.getLogger(__name__)

UPLOADS_DIR = Path("data/uploads")
FAISS_INDEX_DIR = Path("faiss_index")
SUPPORTED_UPLOAD_EXTENSIONS = {".pdf", ".txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
METADATA_FILENAME = "document.json"


def resolve_session_dirs(session_id: str | None) -> tuple[Path, Path]:
    """
    Return (uploads folder, index folder) for a session.

    The id is validated so it can never contain path separators or "..".
    """
    if session_id is None:
        return UPLOADS_DIR, FAISS_INDEX_DIR

    if not SESSION_ID_PATTERN.fullmatch(session_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session id.",
        )

    return UPLOADS_DIR / session_id, FAISS_INDEX_DIR / session_id


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(1000, ge=200, le=4000),
    chunk_overlap: int = Form(200, ge=0, le=1000),
    gemini_api_key: str | None = Form(None),
    x_session_id: str | None = Header(default=None),
) -> DocumentUploadResponse:
    """
    Save an uploaded document, load it, chunk it, and build the FAISS index.

    Form fields:
        file: PDF or TXT file (maximum 10 MB)
        chunk_size: Characters per chunk (200-4000, default 1000)
        chunk_overlap: Overlap between chunks (default 200, must be below chunk_size)
        gemini_api_key: Optional Gemini key used to create the embeddings
    """
    uploads_dir, index_dir = resolve_session_dirs(x_session_id)

    original_filename = file.filename or ""
    safe_filename = Path(original_filename).name
    file_extension = Path(safe_filename).suffix.lower()

    if file_extension not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF and TXT files are supported",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Chunk overlap must be smaller than the chunk size.",
        )

    try:
        # Read one byte more than the limit, so an oversized file is detected without loading all of it.
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="File is too large. The limit is 10 MB.",
            )

        uploads_dir.mkdir(parents=True, exist_ok=True)
        saved_file_path = uploads_dir / safe_filename
        saved_file_path.write_bytes(file_bytes)

        documents = load_document(str(saved_file_path))
        # chunk_documents returns tuple of (chunks, used_size, used_overlap)
        chunks, used_chunk_size, used_chunk_overlap = chunk_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        create_and_save_store(chunks, str(index_dir), gemini_api_key)

        # Remember what was indexed, so the UI can restore it after a page reload.
        (index_dir / METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "filename": safe_filename,
                    "chunks_created": len(chunks),
                    "chunk_size": used_chunk_size,
                    "chunk_overlap": used_chunk_overlap,
                }
            ),
            encoding="utf-8",
        )

        logger.info(
            "Uploaded and indexed document '%s' into %s chunk(s) with size=%s, overlap=%s.",
            safe_filename,
            len(chunks),
            used_chunk_size,
            used_chunk_overlap,
        )
        return DocumentUploadResponse(
            filename=safe_filename,
            chunks_created=len(chunks),
            chunk_size=used_chunk_size,
            chunk_overlap=used_chunk_overlap,
            message="Document uploaded and indexed successfully",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Document upload and indexing failed for '%s'.", safe_filename)
        status_code, message = classify_error(exc)
        if status_code == status.HTTP_500_INTERNAL_SERVER_ERROR:
            message = "Could not read or index this document. Please try another file."
        raise HTTPException(status_code=status_code, detail=message) from exc
    finally:
        await file.close()


@router.post(
    "/rag/ask",
    response_model=RAGResponse,
    status_code=status.HTTP_200_OK,
)
def ask_rag_question(
    request: RAGRequest,
    x_session_id: str | None = Header(default=None),
) -> RAGResponse:
    """
    Load the FAISS index and answer a document question using RAG.

    Accepts:
        question: The user's question
        provider: LLM provider ("auto", "gemini", "groq")
        gemini_api_key / groq_api_key: Optional client keys, each used only for its own provider
        temperature: Response creativity (0.0-1.0)
        top_k: Number of document chunks to use for context
    """
    _, index_dir = resolve_session_dirs(x_session_id)

    try:
        store = load_store(str(index_dir), request.gemini_api_key)
        result = run_rag(
            question=request.question,
            store=store,
            provider=request.provider,
            api_key=request.api_key,
            temperature=request.temperature,
            top_k=request.top_k,
            gemini_api_key=request.gemini_api_key,
            groq_api_key=request.groq_api_key,
        )
        return RAGResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No document uploaded yet. Please upload a document first.",
        ) from exc
    except Exception as exc:
        logger.exception("RAG request failed during retrieval or generation.")
        status_code, message = classify_error(exc)
        raise HTTPException(status_code=status_code, detail=message) from exc


@router.get(
    "/rag/status",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_200_OK,
)
def document_status(
    x_session_id: str | None = Header(default=None),
) -> DocumentStatusResponse:
    """
    Report whether this session has an indexed document, and which one.
    """
    _, index_dir = resolve_session_dirs(x_session_id)

    if not index_exists(str(index_dir)):
        return DocumentStatusResponse(indexed=False)

    metadata: dict = {}
    metadata_file = index_dir / METADATA_FILENAME
    if metadata_file.exists():
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read document metadata in %s.", index_dir)

    return DocumentStatusResponse(
        indexed=True,
        filename=metadata.get("filename"),
        chunks_created=metadata.get("chunks_created"),
        chunk_size=metadata.get("chunk_size"),
        chunk_overlap=metadata.get("chunk_overlap"),
    )
