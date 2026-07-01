"""Schemas for clinical documentation."""

from pydantic import BaseModel, Field


class SOAPNote(BaseModel):
    """Structured SOAP note generated from clinical text."""

    subjective: str = Field(description="Patient's reported symptoms and history")
    objective: str = Field(description="Clinical observations and measurements")
    assessment: str = Field(description="Clinical impression and diagnosis")
    plan: str = Field(description="Treatment plan and follow-up actions")
    summary: str = Field(description="One-sentence summary of the consultation")


class GenerateNoteRequest(BaseModel):
    """Request to generate a structured note from clinical text."""

    transcript: str = Field(
        min_length=10,
        description="Raw clinical consultation text or transcript",
    )


class GenerateNoteResponse(BaseModel):
    """Response containing the generated SOAP note."""

    soap_note: SOAPNote
    model: str
    transcript_word_count: int
