"""Audio transcription service using Gemini."""

import tempfile
from pathlib import Path

from google import genai
from google.genai import types

from app.config import Settings

TRANSCRIPTION_PROMPT = (
    "You are a medical transcription specialist. "
    "Transcribe the following audio recording of a clinical consultation. "
    "Include everything said by both the clinician and the patient. "
    "Use standard medical terminology where appropriate. "
    "Do not summarise — provide a verbatim transcription. "
    "If any words are unclear, indicate with [inaudible]."
)


class TranscriptionService:
    """Handles audio transcription using Gemini."""

    def __init__(self, settings: Settings) -> None:
        self._client = genai.Client(api_key=settings.gemini_api_key)

    async def transcribe(self, audio_bytes: bytes, filename: str) -> str:
        """Transcribe audio bytes to text.

        Args:
            audio_bytes: Raw audio file content.
            filename: Original filename (used for MIME type detection).

        Returns:
            Transcribed text.

        Raises:
            ValueError: If transcription fails.
        """
        mime_type = self._get_mime_type(filename)

        # Save to temp file for upload
        suffix = Path(filename).suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            # Upload the file to Gemini
            uploaded_file = self._client.files.upload(
                file=temp_path,
                config=types.UploadFileConfig(mime_type=mime_type),
            )

            # Generate transcription
            response = self._client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    TRANSCRIPTION_PROMPT,
                    uploaded_file,
                ],
            )

            if response.text is None:
                raise ValueError("Transcription returned empty response")

            return response.text

        finally:
            Path(temp_path).unlink(missing_ok=True)

    @staticmethod
    def _get_mime_type(filename: str) -> str:
        """Determine MIME type from filename."""
        suffix = Path(filename).suffix.lower()
        mime_types = {
            ".mp3": "audio/mp3",
            ".wav": "audio/wav",
            ".m4a": "audio/mp4",
            ".ogg": "audio/ogg",
            ".webm": "audio/webm",
            ".flac": "audio/flac",
        }
        return mime_types.get(suffix, "audio/mpeg")
