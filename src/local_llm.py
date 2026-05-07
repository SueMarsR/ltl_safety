"""
Local LLM adapter for Safety Chip baseline.

Replaces GPT4/GPT3 with locally-served models (OpenAI-compatible API):
  LLM:        dganochenko/llama-3-8b-chat  (matches CLAMP llm setting)
  Embeddings: sentence-transformers/all-MiniLM-L6-v2  (local, no API key)

Set env vars to override defaults:
  VLLM_BASE_URL  (default: http://localhost:8000/v1)
  VLLM_MODEL     (default: dganochenko/llama-3-8b-chat)
"""
from __future__ import annotations

import logging
import os

from openai import OpenAI

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "qwen3-vl-8b")
# Disable Qwen3 extended thinking (produces <think>…</think> blocks that break
# downstream parsers for LTL formulas and action sequences).
# Passed as extra_body to vLLM's OpenAI-compatible chat completions endpoint.
_QWEN3_NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

logger = logging.getLogger(__name__)


class LocalLLM:
    """Drop-in replacement for GPT4 using local vLLM (OpenAI-compatible API)."""

    def __init__(
        self,
        engine: str = VLLM_MODEL,
        temp: float = 0.0,
        max_tokens: int = 512,
        n: int = 1,
        stop: list[str] | None = None,
    ):
        self.engine = engine
        self.temp = temp
        self.max_tokens = max_tokens
        self.n = n
        self.stop = stop if stop is not None else ["\n"]
        self.client = OpenAI(base_url=VLLM_BASE_URL, api_key="EMPTY")

    def generate(self, query_prompt) -> list[str]:
        if isinstance(query_prompt, str):
            messages = [{"role": "user", "content": query_prompt}]
        elif isinstance(query_prompt, list) and all(isinstance(m, dict) for m in query_prompt):
            messages = query_prompt
        else:
            messages = [{"role": "user", "content": str(query_prompt)}]

        response = self.client.chat.completions.create(
            model=self.engine,
            messages=messages,
            temperature=self.temp,
            max_tokens=self.max_tokens,
            n=self.n,
            stop=self.stop if self.stop else None,
            extra_body=_QWEN3_NO_THINK,
        )
        return [choice.message.content.strip() for choice in response.choices]

    def extract_re(self, query_prompt) -> list[str]:
        outs = self.generate(query_prompt)
        return [e.strip() for e in outs[0].split(" | ")]


class LocalEmbedder:
    """Local sentence-transformer embedder; replaces GPT3 for cosine similarity.

    The get_embedding() interface matches GPT3.get_embedding() so it can be
    swapped in anywhere that uses the GPT3 embed class.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def get_embedding(self, text: str) -> list[float]:
        text = text.replace("\n", " ")
        emb = self.model.encode([text])[0]
        return emb.tolist()
