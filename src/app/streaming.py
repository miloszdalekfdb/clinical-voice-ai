"""Streaming LLM responses via Server-Sent Events."""

import json
from collections.abc import AsyncGenerator

from openai import AzureOpenAI

from app.config import Settings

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
    "Format your response as a clinical SOAP note with clear "
    "headings: SUBJECTIVE, OBJECTIVE, ASSESSMENT, PLAN."
)

USER_PROMPT_TEMPLATE = "Convert this consultation into a SOAP note:\n\n{transcript}"


class StreamingLLMService:
    """Handles streaming interactions with Azure OpenAI."""

    def __init__(self, settings: Settings) -> None:
        self._client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
        self._model = settings.azure_openai_model

    async def stream_soap_note(self, transcript: str) -> AsyncGenerator[str, None]:
        """Stream a SOAP note generation token by token.

        Yields Server-Sent Event formatted strings.

        Args:
            transcript: Raw clinical consultation text.

        Yields:
            SSE-formatted strings containing tokens or control events.
        """
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(transcript=transcript),
                },
            ],
            stream=True,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                event_data = json.dumps({"token": token})
                yield f"data: {event_data}\n\n"

        yield 'data: {"done": true}\n\n'
