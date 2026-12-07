"""One structured-output call per passage, with an on-disk response cache.

The cache key covers everything that affects the answer (model, effort, prompt, schema), so a
re-run with the same inputs costs nothing and is reproducible. `replay=True` refuses to call the
API at all, which is how the tests and CI rebuild the example graph without an API key.
"""
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .prompt import SYSTEM_PROMPT, render_user_message
from .schema import Extraction

log = logging.getLogger("storygraph")

DEFAULT_MODEL = "claude-opus-5-5"


class Extractor(Protocol):
    def extract(self, passage: str, known_entities: list[dict], active_relations: list[dict]) -> Extraction: ...


class CacheMiss(RuntimeError):
    pass


class ExtractionRefused(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class ClaudeExtractor:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium",
                 cache_dir: Path | None = None, replay: bool = False, client=None):
        self.model = model
        self.effort = effort
        self.cache_dir = cache_dir
        self.replay = replay
        self._client = client
        self.usage = Usage()

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily: replay mode needs no SDK credentials
            self._client = anthropic.Anthropic()
        return self._client

    def _cache_key(self, user_message: str) -> str:
        schema = json.dumps(Extraction.model_json_schema(), sort_keys=True)
        raw = json.dumps([self.model, self.effort, SYSTEM_PROMPT, user_message, schema])
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def extract(self, passage: str, known_entities: list[dict], active_relations: list[dict]) -> Extraction:
        user_message = render_user_message(passage, known_entities, active_relations)
        path = self.cache_dir / f"{self._cache_key(user_message)}.json" if self.cache_dir else None
        if path and path.exists():
            self.usage.cached += 1
            return Extraction.model_validate_json(path.read_text(encoding="utf-8"))
        if self.replay:
            raise CacheMiss(f"no cached response for this passage ({path}); run without --replay to call the API")

        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",            # on a policy refusal, retry server-side on a fallback model
            output_config={"effort": self.effort},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
            output_format=Extraction,
        )
        self.usage.calls += 1
        self.usage.input_tokens += response.usage.input_tokens
        self.usage.output_tokens += response.usage.output_tokens
        if response.stop_reason == "refusal":
            raise ExtractionRefused(f"model declined the passage: {response.stop_details}")
        if response.stop_reason == "max_tokens" or response.parsed_output is None:
            raise RuntimeError(f"incomplete response (stop_reason={response.stop_reason})")

        extraction = response.parsed_output
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(extraction.model_dump_json(indent=2), encoding="utf-8")
        return extraction
