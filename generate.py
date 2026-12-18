"""Batched greedy generation, resumable after a disconnected session."""
import json
import time

import torch

from src.models.prompting import build_prompt, end_of_turn
from src.utils.common import log, read_jsonl


@torch.inference_mode()
def generate(model, tokenizer, examples, out_path, shots=(), batch_size=16, max_new_tokens=384):
    """Writes {id, raw, seconds, new_tokens, truncated} rows and returns them in `examples` order.
    `seconds` is the batch wall time divided by batch size, so the column sums to total time."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                done[row["id"]] = row
            except json.JSONDecodeError:
                log.warning("ignoring a partly written line in %s", out_path)
        out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")
    with out_path.open("a", encoding="utf-8") as f:
        for e in examples:
            if not e["text"].strip() and e["id"] not in done:
                done[e["id"]] = {"id": e["id"], "raw": '{"entities": []}', "seconds": 0.0, "new_tokens": 0, "truncated": False}
                f.write(json.dumps(done[e["id"]], ensure_ascii=False) + "\n")
    todo = [e for e in examples if e["id"] not in done]
    todo.sort(key=lambda e: len(e["text"]), reverse=True)          # longest first: out-of-memory shows at once
    model.eval()
    model.config.use_cache = True
    stop = [tokenizer.convert_tokens_to_ids(end_of_turn(tokenizer)), tokenizer.eos_token_id]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        prompts = [build_prompt(tokenizer, e["text"], shots) for e in batch]
        # the template already contains any BOS, so special tokens must not be added again
        enc = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left",
                        add_special_tokens=False).to(model.device)
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, eos_token_id=sorted(set(stop)), pad_token_id=tokenizer.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / len(batch)
        with out_path.open("a", encoding="utf-8") as f:
            for e, ids in zip(batch, out[:, enc["input_ids"].shape[1]:].tolist()):
                end = next((i for i, t in enumerate(ids) if t in stop), None)
                body = ids if end is None else ids[:end]
                row = {"id": e["id"], "raw": tokenizer.decode(body, skip_special_tokens=True).strip(),
                       "seconds": dt, "new_tokens": len(body), "truncated": end is None}
                done[e["id"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (start // batch_size) % 10 == 0:
            log.info("generated %d/%d", start + len(batch), len(todo))
    return [done[e["id"]] for e in examples]


def load_outputs(path, examples):
    rows = {r["id"]: r for r in read_jsonl(path)}
    missing = [e["id"] for e in examples if e["id"] not in rows]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} examples, e.g. {missing[:3]}; rerun generation")
    return [rows[e["id"]] for e in examples]
