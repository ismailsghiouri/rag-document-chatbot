import uuid
from datetime import datetime
from pathlib import PureWindowsPath
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import get_embedder
from app.core.config import Settings, get_settings
from app.db.models import DocumentStatus
from app.db.session import get_session, get_sessionmaker
from app.embeddings.embedder import Embedder
from app.ingestion.extraction import PDFExtractionError
from app.ingestion.service import (
    DocumentSummary,
    EmptyDocumentError,
    ParsedDocument,
    create_documents,
    delete_document,
    get_document,
    index_document,
    list_documents,
    parse_pdf,
)

router = APIRouter(prefix="/documents", tags=["documents"])

SessionDep = Annotated[Session, Depends(get_session)]
SessionFactoryDep = Annotated[sessionmaker[Session], Depends(get_sessionmaker)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


class DocumentResponse(BaseModel):
    id: uuid.UUID
    filename: str
    pages: int
    status: DocumentStatus
    # Set when status is "error"; meant to be displayed as is.
    error_message: str | None
    # 0 until the document is ready.
    chunk_count: int
    uploaded_at: datetime

    @classmethod
    def from_summary(cls, summary: DocumentSummary) -> "DocumentResponse":
        document = summary.document
        return cls(
            id=document.id,
            filename=document.filename,
            pages=document.pages,
            status=document.status,
            error_message=document.error_message,
            chunk_count=summary.chunk_count,
            uploaded_at=document.uploaded_at,
        )


@router.post("", status_code=status.HTTP_202_ACCEPTED)
def upload_documents(
    files: Annotated[list[UploadFile], File(description="Un ou plusieurs fichiers PDF")],
    background_tasks: BackgroundTasks,
    session: SessionDep,
    session_factory: SessionFactoryDep,
    embedder: EmbedderDep,
    settings: SettingsDep,
) -> list[DocumentResponse]:
    """Register the uploaded PDFs and index them in the background.

    All files are validated before anything is stored. The documents are returned with the
    status `processing`; poll `GET /documents/{id}` until it becomes `ready` or `error`.
    """
    parsed = [_parse_upload(upload, settings) for upload in files]
    documents = create_documents(session, parsed)
    for document, item in zip(documents, parsed, strict=True):
        background_tasks.add_task(
            index_document, session_factory, embedder, document.id, item.chunks
        )
    return [
        DocumentResponse.from_summary(DocumentSummary(document=document, chunk_count=0))
        for document in documents
    ]


@router.get("")
def get_documents(session: SessionDep) -> list[DocumentResponse]:
    return [DocumentResponse.from_summary(s) for s in list_documents(session)]


@router.get("/{document_id}")
def get_document_by_id(document_id: uuid.UUID, session: SessionDep) -> DocumentResponse:
    summary = get_document(session, document_id)
    if summary is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document introuvable.")
    return DocumentResponse.from_summary(summary)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(document_id: uuid.UUID, session: SessionDep) -> Response:
    if not delete_document(session, document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document introuvable.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _parse_upload(upload: UploadFile, settings: Settings) -> ParsedDocument:
    # Browsers send a bare name, but strip any client-side directory to be safe.
    filename = PureWindowsPath(upload.filename or "").name or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"« {filename} » n'est pas un fichier PDF.",
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"« {filename} » dépasse la taille maximale de {settings.max_upload_size_mb} Mo."
            ),
        )
    if not data:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"« {filename} » est vide."
        )

    try:
        return parse_pdf(
            filename,
            data,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except PDFExtractionError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"« {filename} » n'est pas un PDF valide ou est protégé par un mot de passe.",
        ) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"« {filename} » ne contient aucun texte extractible (PDF scanné ?).",
        ) from exc
