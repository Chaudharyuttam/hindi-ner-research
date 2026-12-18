"""Load Naamapadam Hindi from the archive in its Hugging Face repository.

The repository is script-based (naamapadam.py), which datasets>=4 no longer runs, so the zip that
the script points to is read directly. Nothing is extracted or unpickled.
"""
import json
import os
import sys
import zipfile
from pathlib import PurePosixPath

from src.data.bio_to_json import LABELS
from src.utils.common import log

SPLIT_FILES = {"train": "train", "validation": "val", "test": "test"}


def fetch_archive(cfg):
    """Returns (local path, commit sha). NAAMAPADAM_ZIP overrides the download."""
    if os.environ.get("NAAMAPADAM_ZIP"):
        return os.environ["NAAMAPADAM_ZIP"], "local-file"
    from huggingface_hub import HfApi, hf_hub_download
    d = cfg["dataset"]
    sha = HfApi().dataset_info(d["repo"], revision=d["revision"]).sha
    return hf_hub_download(d["repo"], d["filename"], repo_type="dataset", revision=sha), sha


def _to_tags(values):
    """The archive may hold label strings or class ids; both are accepted."""
    return [LABELS[v] if isinstance(v, int) and 0 <= v < len(LABELS) else v for v in values]


def read_split(zip_path, language, split):
    """Returns (rows, raw schema). Rows are {id, tokens, tags}; malformed rows are kept for audit."""
    name = f"{language}_{SPLIT_FILES[split]}.json"
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if PurePosixPath(m).name == name and "__MACOSX" not in m]
        if len(members) != 1:
            raise FileNotFoundError(f"expected one {name} in archive, found {members}; has {z.namelist()}")
        rows, schema = [], None
        with z.open(members[0]) as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if schema is None:
                    schema = {k: type(v).__name__ + (f"[{type(v[0]).__name__}]" if isinstance(v, list) and v else "")
                              for k, v in obj.items()}
                tokens = obj.get("words", obj.get("tokens")) or []
                tags = _to_tags(obj.get("ner", obj.get("ner_tags")) or [])
                # interning shares repeated strings: ~1M rows then fit in Colab's RAM
                rows.append({"id": f"{split}-{i}",
                             "tokens": [sys.intern(t) if isinstance(t, str) else t for t in tokens],
                             "tags": [sys.intern(t) if isinstance(t, str) else t for t in tags]})
    log.info("%s: %d rows, raw schema %s", split, len(rows), schema)
    return rows, schema


def malformed_reason(row):
    """None for a usable row, else why it is not."""
    tokens, tags = row["tokens"], row["tags"]
    if not tokens:
        return "empty"
    if len(tokens) != len(tags):
        return "length_mismatch"
    if any(not isinstance(t, str) or not t.strip() for t in tokens):
        return "blank_token"
    if any(t not in LABELS for t in tags):
        return "unknown_tag"
    return None
