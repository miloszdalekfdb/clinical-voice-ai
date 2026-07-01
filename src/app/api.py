"""FastAPI application for clinical voice AI."""

from fastapi import Depends, FastAPI, HTTPException, status

from app.config import Settings, get_settings
from app.llm_service import LLMService
from app.schemas import GenerateNoteRequest, GenerateNoteResponse

app = FastAPI(
    title="Clinical Voice AI",
    description="AI-powered clinical documentation assistant",
    version="0.1.0",
)


def get_llm_service(settings: Settings = Depends(get_settings)) -> LLMService:
    """Dependency provider for LLM service."""
    return LLMService(settings=settings)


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
