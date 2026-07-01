"""RAG-enhanced clinical note generation."""

import json
from collections.abc import AsyncGenerator
from pathlib import Path

import anthropic

from app.config import Settings
from app.knowledge_base import KnowledgeBase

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
    "for history\n"
    "- Where relevant, reference the clinical guidelines provided\n"
    "- Include guideline-based recommendations in the PLAN\n\n"
    "Format your response as a clinical SOAP note with clear "
    "headings: SUBJECTIVE, OBJECTIVE, ASSESSMENT, PLAN.\n\n"
    "After the PLAN, add a REFERENCES section listing which "
    "guidelines informed your recommendations."
)

USER_PROMPT_TEMPLATE = (
    "RELEVANT CLINICAL GUIDELINES:\n"
    "{guidelines}\n\n"
    "---\n\n"
    "CONSULTATION TRANSCRIPT:\n"
    "{transcript}\n\n"
    "---\n\n"
    "Generate a SOAP note using the transcript above. "
    "Where appropriate, incorporate recommendations from "
    "the provided guidelines."
)


class RAGService:
    """RAG-enhanced clinical note generation with streaming."""

    def __init__(self, settings: Settings) -> None:
        self._client = anthropic.AsyncAnthropicBedrock(
            aws_access_key=settings.aws_access_key_id,
            aws_secret_key=settings.aws_secret_access_key,
            aws_region=settings.aws_region,
        )
        self._model = settings.bedrock_model_id
        self._knowledge_base = KnowledgeBase(data_path=Path("data/guidelines.json"))

    def retrieve_context(self, transcript: str) -> list[dict[str, str]]:
        """Retrieve relevant clinical guidelines for the transcript."""
        return self._knowledge_base.search(transcript, n_results=3)

    async def stream_rag_note(self, transcript: str) -> AsyncGenerator[str, None]:
        """Stream a RAG-enhanced SOAP note generation.

        Retrieves relevant guidelines, then generates a grounded note.

        Yields:
            SSE-formatted strings containing tokens or control events.
        """
        # Step 1: Retrieve relevant guidelines
        guidelines = self.retrieve_context(transcript)
        guidelines_text = "\n\n".join(
            f"[{g['source']} - {g['condition']}]\n{g['content']}" for g in guidelines
        )

        # Send retrieval info as first event
        retrieval_event = json.dumps(
            {
                "retrieval": [
                    {"condition": g["condition"], "source": g["source"]}
                    for g in guidelines
                ]
            }
        )
        yield f"data: {retrieval_event}\n\n"

        # Step 2: Generate grounded note
        user_prompt = USER_PROMPT_TEMPLATE.format(
            guidelines=guidelines_text,
            transcript=transcript,
        )

        async with self._client.messages.stream(
            model=self._model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            async for text in stream.text_stream:
                event_data = json.dumps({"token": text})
                yield f"data: {event_data}\n\n"

        yield 'data: {"done": true}\n\n'
