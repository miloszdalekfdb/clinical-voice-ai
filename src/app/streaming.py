"""Streaming LLM responses via Server-Sent Events."""

import json
from collections.abc import AsyncGenerator

import anthropic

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
    """Handles streaming interactions with Anthropic via AWS Bedrock."""

    def __init__(self, settings: Settings) -> None:
        self._client = anthropic.AsyncAnthropicBedrock(
            aws_access_key=settings.aws_access_key_id,
            aws_secret_key=settings.aws_secret_access_key,
            aws_region=settings.aws_region,
        )
        self._model = settings.bedrock_model_id

    async def stream_soap_note(self, transcript: str) -> AsyncGenerator[str, None]:
        """Stream a SOAP note generation token by token.

        Yields Server-Sent Event formatted strings.
        """
        async with self._client.messages.stream(
            model=self._model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.format(transcript=transcript),
                },
            ],
        ) as stream:
            async for text in stream.text_stream:
                event_data = json.dumps({"token": text})
                yield f"data: {event_data}\n\n"

        yield 'data: {"done": true}\n\n'
