"""Paths, config, JSONL helpers, seeding and hardware detection."""
import json
import logging
import os
import platform
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
# Large, resumable artefacts (data pools, checkpoints). Point at Google Drive on Colab.
WORK = Path(os.environ.get("HINDI_NER_WORK", ROOT / "work"))
# Small, committed artefacts that the report is built from.
RESULTS = Path(os.environ.get("HINDI_NER_RESULTS", ROOT / "results"))
CONFIG = Path(os.environ.get("HINDI_NER_CONFIG", ROOT / "configs" / "config.yaml"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hindi-ner")


def load_config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")       # atomic: a killed session leaves no half file
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hardware():
    """What this session really has; saved beside every run."""
    import torch
    import transformers
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": "cpu", "gpu": None}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(device="cuda", gpu=p.name, gpu_memory_gb=round(p.total_memory / 2**30, 2),
                    native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                    visible_gpus=torch.cuda.device_count())
    return info
