"""FastAPI application for clinical voice AI."""

import json
from collections.abc import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.llm_service import LLMService
from app.rag_service import RAGService
from app.schemas import GenerateNoteRequest, GenerateNoteResponse
from app.streaming import StreamingLLMService
from app.transcription import TranscriptionService

app = FastAPI(
    title="Clinical Voice AI",
    description="AI-powered clinical documentation assistant",
    version="0.1.0",
)


def get_llm_service(settings: Settings = Depends(get_settings)) -> LLMService:
    """Dependency provider for LLM service."""
    return LLMService(settings=settings)


def get_streaming_service(
    settings: Settings = Depends(get_settings),
) -> StreamingLLMService:
    """Dependency provider for streaming LLM service."""
    return StreamingLLMService(settings=settings)


def get_rag_service(
    settings: Settings = Depends(get_settings),
) -> RAGService:
    """Dependency provider for RAG service."""
    return RAGService(settings=settings)


def get_transcription_service(
    settings: Settings = Depends(get_settings),
) -> TranscriptionService:
    """Dependency provider for transcription service."""
    return TranscriptionService(settings=settings)


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post(
    "/generate",
    response_model=GenerateNoteResponse,
    status_code=status.HTTP_200_OK,
)
async def generate_note(
    request: GenerateNoteRequest,
    llm_service: LLMService = Depends(get_llm_service),
) -> GenerateNoteResponse:
    """Generate a structured SOAP note from clinical text."""
    try:
        soap_note = llm_service.generate_soap_note(request.transcript)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        ) from e

    return GenerateNoteResponse(
        soap_note=soap_note,
        model=llm_service._model,
        transcript_word_count=len(request.transcript.split()),
    )


@app.post("/generate/stream")
async def generate_note_stream(
    request: GenerateNoteRequest,
    streaming_service: StreamingLLMService = Depends(get_streaming_service),
) -> StreamingResponse:
    """Stream a SOAP note generation token by token via SSE."""
    return StreamingResponse(
        streaming_service.stream_soap_note(request.transcript),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/generate/rag")
async def generate_rag_note(
    request: GenerateNoteRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Stream a RAG-enhanced SOAP note with clinical guideline grounding."""
    return StreamingResponse(
        rag_service.stream_rag_note(request.transcript),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/transcribe")
async def transcribe_audio(
    file: UploadFile,
    transcription_service: TranscriptionService = Depends(get_transcription_service),
) -> dict[str, str]:
    """Transcribe an audio file to text."""
    if file.filename is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required",
        )

    audio_bytes = await file.read()

    if len(audio_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty audio file",
        )

    try:
        transcript = await transcription_service.transcribe(
            audio_bytes=audio_bytes,
            filename=file.filename,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        ) from e

    return {"transcript": transcript, "filename": file.filename}


@app.post("/pipeline")
async def full_pipeline(
    file: UploadFile,
    transcription_service: TranscriptionService = Depends(get_transcription_service),
    rag_service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Full pipeline: Audio → Transcription → RAG → Streaming SOAP Note."""
    if file.filename is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required",
        )

    audio_bytes = await file.read()

    if len(audio_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty audio file",
        )

    # Step 1: Transcribe
    try:
        transcript = await transcription_service.transcribe(
            audio_bytes=audio_bytes,
            filename=file.filename,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        ) from e

    # Step 2: Stream RAG-enhanced SOAP note
    async def pipeline_stream() -> AsyncGenerator[str, None]:
        """Stream transcription result then SOAP note generation."""
        # Send transcript as first event
        yield f"data: {json.dumps({'transcript': transcript})}\n\n"

        # Stream the RAG note
        async for event in rag_service.stream_rag_note(transcript):
            yield event

    return StreamingResponse(
        pipeline_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
