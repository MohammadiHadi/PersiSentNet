"""Read explicitly authorized binary-labeled CSV partitions without resplitting."""
from pathlib import Path
import pandas as pd
import numpy as np
from .prepare import normalize, dedup_key, sha256

GROUP_COLUMNS = ("source_group", "product_id", "user_id", "record_id")
MISSING = {"", "nan", "none", "null", "<na>"}

def load_split(path):
    path = Path(path)
    before = sha256(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"Comment", "Label"}.issubset(frame.columns):
        raise ValueError("CSV requires Comment and Label columns.")
    if not len(frame) or set(frame.Label) != {"0", "1"}:
        raise ValueError("Each partition must contain both binary classes (0 = negative, 1 = positive).")
    if frame.Comment.str.strip().str.casefold().isin(MISSING).any():
        raise ValueError("Missing comment; clean the authorized dataset before fitting.")
    texts = [normalize(text) for text in frame.Comment]
    keys = [dedup_key(text) for text in texts]
    if not all(keys) or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicate normalized comments; clean before splitting.")
    groups = {}
    for name in GROUP_COLUMNS:
        if name in frame:
            values = frame[name].str.strip()
            if values.str.casefold().isin(MISSING).any():
                raise ValueError("Missing grouping identifier: " + name)
            if name == "record_id" and values.duplicated().any():
                raise ValueError("Duplicate record_id.")
            groups[name] = set(values)
    after=sha256(path)
    if before!=after:
        raise ValueError("CSV changed during reading.")
    return {"texts":texts,"labels":frame.Label.to_numpy(dtype=np.float32),
            "keys":set(keys),"groups":groups,"sha256":before}

def require_disjoint(*parts):
    for i,a in enumerate(parts):
        for b in parts[i+1:]:
            if a["keys"] & b["keys"]:
                raise ValueError("Normalized comment overlap between partitions.")
            if a["groups"].keys() != b["groups"].keys():
                raise ValueError("Grouping columns must match across partitions.")
            for name in a["groups"]:
                if a["groups"][name] & b["groups"][name]:
                    raise ValueError("Grouping overlap between partitions: " + name)

def model_texts(texts, unit):
    if unit == "words":
        return [" ".join(normalize(t).split()[:60]) for t in texts]
    if unit == "subwords":
        return list(texts)
    raise ValueError("Unknown input unit.")

def oversample_indices(labels, seed):
    labels=np.asarray(labels)
    if set(labels)!={0,1}:
        raise ValueError("Both binary classes required.")
    classes=[np.flatnonzero(labels==k) for k in (0,1)]
    target=max(map(len,classes))
    rng=np.random.default_rng(seed)
    return np.concatenate([np.arange(len(labels))]+
                          [rng.choice(c,size=target-len(c),replace=True) for c in classes])
