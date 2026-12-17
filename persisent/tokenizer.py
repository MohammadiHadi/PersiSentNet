"""Verified Persian BPEmb tokenizer and aligned embedding loader."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import sentencepiece as spm
from .prepare import normalize, dedup_key
from .bpemb_assets import FILES, MODEL

VOCAB = 200_000
DIM = 100
PAD_ID = 0
VECTOR = "fa.wiki.bpe.vs200000.d100.w2v.bin"
VECTOR_SHA = "5c57c05a159804c14bc1c86baf5e267c4b78a5ede21bce2e3c4c7d9d4ec23c79"

def file_hash(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

class BPEmbTokenizer:
    """Shift every SentencePiece ID up one; pad=0, unknown=1."""
    def __init__(self, assets: Path, max_len: int = 60):
        self.assets = Path(assets)
        self.max_len = int(max_len)
        if self.max_len < 1:
            raise ValueError("max_len must be positive")
        path = self.assets / MODEL
        self.model_hash = file_hash(path)
        if self.model_hash != FILES[MODEL]:
            raise ValueError("Tokenizer SHA-256 mismatch")
        self.processor = spm.SentencePieceProcessor(model_file=str(path))
        if (self.processor.get_piece_size(), self.processor.unk_id(), self.processor.pad_id()) != (VOCAB, 0, -1):
            raise ValueError("Unexpected SentencePiece vocabulary or native IDs")

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.empty((0, self.max_len), dtype=np.int32)
        normalized = [normalize(str(t)) for t in texts]
        if any(not dedup_key(t) for t in normalized):
            raise ValueError("Empty or punctuation-only model input")
        out = np.zeros((len(texts), self.max_len), dtype=np.int32)
        for start in range(0, len(texts), 4096):
            enc = self.processor.encode(normalized[start:start+4096], out_type=int)
            for i, ids in enumerate(enc, start):
                if not ids or not all(0 <= x < VOCAB for x in ids):
                    raise ValueError("Unexpected token IDs")
                ids = ids[:self.max_len]
                out[i,:len(ids)] = np.asarray(ids, dtype=np.int32) + 1
        return out

    def load_embeddings(self) -> np.ndarray:
        path = self.assets / VECTOR
        if file_hash(path) != VECTOR_SHA:
            raise ValueError("Embedding SHA-256 mismatch")
        table = np.zeros((VOCAB+1, DIM), np.float32)
        with path.open("rb") as f:
            if f.readline(100).strip() != b"200000 100":
                raise ValueError("Unexpected embedding header")
            for i in range(VOCAB):
                b = f.read(1)
                while b in (b"\n", b"\r"):
                    b = f.read(1)
                word = bytearray(b)
                if not b:
                    raise EOFError("Missing vector row")
                while (c := f.read(1)) != b" ":
                    if not c or len(word)>1024:
                        raise ValueError("Invalid vector token")
                    word.extend(c)
                if word.decode("utf-8") != self.processor.id_to_piece(i):
                    raise ValueError(f"Misaligned embedding row {i}")
                vector = f.read(4*DIM)
                if len(vector) != 4*DIM:
                    raise EOFError("Truncated embedding vector")
                table[i+1] = np.frombuffer(vector, dtype="<f4")
            if f.read().strip():
                raise ValueError("Unexpected trailing bytes")
        if not np.isfinite(table).all():
            raise ValueError("Nonfinite embedding values")
        return table
