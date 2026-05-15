"""Needle router — fast tool pre-selection.

Uses sentence-transformers for tool retrieval (embedding similarity)
and needle's generate for quick intent classification.
Falls back to all tools if either component is unavailable.
"""

import logging
import json
from typing import TYPE_CHECKING

logger = logging.getLogger("polaris.needle")

_encoder = None
_needle_model = None
_needle_params = None
_needle_tokenizer = None


def _ensure_encoder():
    global _encoder
    if _encoder is not None:
        return
    try:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        logger.info("sentence-transformers loaded")
    except Exception:
        logger.warning("sentence-transformers load failed", exc_info=True)


def _ensure_needle():
    global _needle_model, _needle_params, _needle_tokenizer
    if _needle_model is not None:
        return
    try:
        from needle import SimpleAttentionNetwork, load_checkpoint, get_tokenizer
        from pathlib import Path

        ckpt = Path(__file__).parent.parent.parent / "checkpoints" / "needle.pkl"
        if not ckpt.exists():
            logger.warning(f"needle checkpoint not found: {ckpt}")
            return
        _needle_params, config = load_checkpoint(str(ckpt))
        _needle_model = SimpleAttentionNetwork(config)
        _needle_tokenizer = get_tokenizer()
        logger.info("needle model loaded")
    except Exception:
        logger.warning("needle load failed", exc_info=True)


def select_tools(query: str, all_tools: list, top_k: int = 4) -> list:
    """Select top_k most relevant tools via embedding similarity.

    Returns a subset of all_tools, or all_tools if embedding is unavailable.
    """
    _ensure_encoder()
    if _encoder is None or not all_tools:
        return all_tools

    try:
        import numpy as np

        descriptions = []
        for t in all_tools:
            desc = getattr(t, "description", "") or ""
            descriptions.append(desc.split("\n")[0][:100])

        # Encode query and tool descriptions
        all_texts = [query] + descriptions
        embeddings = _encoder.encode(all_texts, normalize_embeddings=True)
        query_emb = embeddings[0]
        tool_embs = embeddings[1:]

        # Cosine similarity (already normalized)
        scores = tool_embs @ query_emb
        top_idx = np.argsort(-scores)[:top_k]

        # Only filter if there's clear signal (best score > threshold)
        best_score = float(scores[top_idx[0]])
        if best_score < 0.15:
            return all_tools

        selected = [all_tools[i] for i in top_idx]
        names = [t.name for t in selected]
        logger.debug(f"needle selected {names} (best={best_score:.2f})")
        return selected
    except Exception:
        logger.debug("needle select failed, using all tools", exc_info=True)
        return all_tools


def try_quick_call(query: str, tools: list) -> dict | None:
    """Try to generate a tool call directly via needle (bypass LLM).

    Returns {"name": ..., "arguments": ...} if successful, None otherwise.
    Only works for simple, unambiguous queries.
    """
    _ensure_needle()
    if _needle_model is None:
        return None

    try:
        from needle import generate

        # Build minimal tool schema for needle
        tool_schemas = []
        for t in tools:
            schema = {"name": t.name, "parameters": {}}
            if hasattr(t, "args_schema") and t.args_schema:
                try:
                    props = t.args_schema.model_json_schema().get("properties", {})
                    schema["parameters"] = {k: "string" for k in props}
                except Exception:
                    pass
            tool_schemas.append(schema)

        result = generate(
            _needle_model, _needle_params, _needle_tokenizer,
            query=query,
            tools=json.dumps(tool_schemas),
            stream=False,
            constrained=True,
        )

        if not result or result.strip() in ("[]", ""):
            return None

        calls = json.loads(result)
        if isinstance(calls, list) and len(calls) == 1:
            call = calls[0]
            if call.get("name") and call["name"] in {t.name for t in tools}:
                logger.info(f"needle quick call: {call['name']}({call.get('arguments', {})})")
                return call

        return None
    except Exception:
        logger.debug("needle quick call failed", exc_info=True)
        return None
