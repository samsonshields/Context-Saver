"""Small wrapper around any OpenAI-compatible server (Bionic/LM Studio, mlx_lm.server, Ollama)."""

import re
import threading

import numpy as np
from openai import APIConnectionError, APIStatusError, OpenAI

from .config import ChatConfig, EmbeddingsConfig

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
EMPTY_THINK = "<think>\n\n</think>\n\n"


class LLMError(Exception):
    """Problem talking to the local model. The message is written to be shown to the agent."""


def strip_thinking(text: str) -> str:
    return THINK_BLOCK.sub("", text).strip()


class LLM:
    def __init__(self, cfg: ChatConfig):
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key="local",
                             timeout=cfg.timeout_s, max_retries=1)
        # Running totals reported by the server, used by the benchmarks for tokens/second.
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._usage_lock = threading.Lock()  # map_reduce calls chat() from several threads

    def chat(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if self.cfg.skip_thinking:
            messages.append({"role": "assistant", "content": EMPTY_THINK})

        try:
            resp = self.client.chat.completions.create(
                model=self.cfg.model,
                messages=messages,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
        except APIConnectionError as e:  # also covers timeouts
            raise LLMError(
                f"Local model server not reachable at {self.cfg.base_url}. "
                "Open Bionic and start the server, or run `lms server start --port 1235`."
            ) from e
        except APIStatusError as e:
            raise LLMError(
                f"Local model server returned HTTP {e.status_code}. "
                f"Is the model '{self.cfg.model}' downloaded? Check with `lms ls`."
            ) from e

        if resp.usage:
            with self._usage_lock:
                self.prompt_tokens += resp.usage.prompt_tokens
                self.completion_tokens += resp.usage.completion_tokens

        choice = resp.choices[0]
        text = choice.message.content or ""
        if self.cfg.strip_thinking:
            text = strip_thinking(text)
        if not text:
            raise LLMError(
                f"The model returned no answer (finish_reason={choice.finish_reason}). "
                "It may have spent its whole token budget reasoning."
            )
        return text


class Embedder:
    """Turns text into vectors using an OpenAI-compatible embeddings endpoint."""

    BATCH = 32  # texts per request

    def __init__(self, cfg: EmbeddingsConfig):
        self.cfg = cfg
        self.client = OpenAI(base_url=cfg.base_url, api_key="local",
                             timeout=cfg.timeout_s, max_retries=1)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one row per text, each scaled to length 1 so a dot product is cosine similarity."""
        vectors = []
        try:
            for i in range(0, len(texts), self.BATCH):
                resp = self.client.embeddings.create(model=self.cfg.model,
                                                     input=texts[i:i + self.BATCH])
                vectors.extend(item.embedding for item in resp.data)
        except APIConnectionError as e:
            raise LLMError(
                f"Embedding server not reachable at {self.cfg.base_url}. "
                "Open Bionic and start the server, or run `lms server start --port 1235`."
            ) from e
        except APIStatusError as e:
            raise LLMError(
                f"Embedding server returned HTTP {e.status_code}. Is '{self.cfg.model}' loaded? "
                f"Run `lms load {self.cfg.model}`."
            ) from e
        matrix = np.array(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
