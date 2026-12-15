"""Reuse unchanged, real document embeddings during offline comparison studies."""

from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import sqlite3
from unittest.mock import patch

import numpy as np

from app import embeddings


@contextmanager
def indexed_vector_cache(path, model, settings):
    import sentence_transformers
    import torch
    from huggingface_hub import try_to_load_from_cache
    from app.config import BGE_ENCODER, BGE_REVISION

    name = settings.embedding_model
    encoder = model._first_module().auto_model.config
    weights = try_to_load_from_cache(name, "model.safetensors")
    revision = (BGE_REVISION if name == BGE_ENCODER else getattr(encoder, "_commit_hash", None)
                or (Path(weights).resolve().name if isinstance(weights, str) else encoder.name_or_path))
    content = inspect.getsource(embeddings._encode_texts)
    profile = hashlib.sha256(
        f"{name}:{revision}:{model.max_seq_length}:{model.device}:{content}:{torch.__version__}:{sentence_transformers.__version__}".encode()
    ).digest()
    cache = sqlite3.connect(path, timeout=20)
    cache.execute("CREATE TABLE IF NOT EXISTS vectors (key BLOB PRIMARY KEY, value BLOB NOT NULL)")
    original = embeddings._embed_texts

    async def cached(encoder, texts, batch_size=16):
        if encoder is not model:
            return await original(encoder, texts, batch_size)
        values, missing = {}, {}
        keys = [hashlib.sha256(profile + text.encode()).digest() for text in texts]
        for key, text in zip(keys, texts, strict=True):
            row = cache.execute("SELECT value FROM vectors WHERE key=?", (key,)).fetchone()
            if row:
                values[key] = np.frombuffer(row[0], dtype="<f8", count=settings.embedding_dimension).tolist()
            else:
                missing[key] = text
        if missing:
            computed = await original(encoder, list(missing.values()), batch_size)
            with cache:
                for key, vector in zip(missing, computed, strict=True):
                    cache.execute("INSERT OR IGNORE INTO vectors VALUES (?, ?)",
                                  (key, np.asarray(vector, dtype="<f8").tobytes()))
                    values[key] = vector
        return [values[key] for key in keys]

    try:
        with patch.object(embeddings, "_embed_texts", cached):
            yield
    finally:
        cache.close()
