"""LLM service for clinical note generation."""

import json

from openai import AzureOpenAI

from app.config import Settings
from app.schemas import SOAPNote

SYSTEM_PROMPT = (
    "You are an experienced clinical documentation specialist. "
    "Your task is to convert raw clinical consultation text into "
    "a structured SOAP note.\n\n"
    "Rules:\n"
    "- Be concise and use standard clinical terminology\n"
    "- Only include information explicitly stated or clearly "
    "implied in the transcript\n"
    "- Do NOT invent or hallucinate clinical details\n"
    "- If a section has no relevant information, write "
    '"Not documented"\n'
    "- Use present tense for current findings, past tense "
    "for history\n\n"
    "Output MUST be valid JSON with exactly these fields:\n"
    "{\n"
    '    "subjective": "...",\n'
    '    "objective": "...",\n'
    '    "assessment": "...",\n'
    '    "plan": "...",\n'
    '    "summary": "..."\n'
    "}"
)

USER_PROMPT_TEMPLATE = (
    "Convert this consultation into a SOAP note:\n\n{transcript}"
)


class LLMService:
    """Handles interactions with Azure OpenAI for clinical note generation."""

    def __init__(self, settings: Settings) -> None:
        self._client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self._model = settings.azure_openai_model

    def generate_soap_note(self, transcript: str) -> SOAPNote:
        """Generate a structured SOAP note from clinical text.

        Args:
            transcript: Raw clinical consultation text.

        Returns:
            A structured SOAP note.

        Raises:
            ValueError: If the LLM response cannot be parsed.
        """
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(
                        transcript=transcript
                    ),
                },
            ],
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty response")

        try:
            data = json.loads(content)
            return SOAPNote(**data)
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"Failed to parse LLM response: {e}") from e
