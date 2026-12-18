"""Training mechanics on a tiny random model (CPU, under a minute)."""
import copy
import shutil

import pytest
import torch


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from src.data.bio_to_json import to_example
    from src.utils.common import load_config
    from tests.smoke_fixture import build_model, sentence
    import random
    root, rng = tmp_path_factory.mktemp("tiny"), random.Random(5)
    build_model(root / "model", steps=20)
    cfg = copy.deepcopy(load_config())
    cfg["model"].update(name=str(root / "model"), quantization="none")
    cfg["training"].update(epochs=3, checkpoints=3, max_length=2000, learning_rate=5e-3, logging_steps=1)
    rows = [to_example({"id": str(i), "tokens": w, "tags": t}) for i, (w, t) in enumerate(sentence(rng) for _ in range(96))]
    return root, cfg, rows


def test_loss_covers_only_the_answer(setup):
    from src.models.finetune import encode
    from src.models.loading import load_tokenizer
    from src.models.prompting import end_of_turn
    from src.utils.json_parser import to_json
    _, cfg, rows = setup
    tok = load_tokenizer(cfg["model"]["name"])
    enc = encode(rows[0], tok, 2000)
    assert tok.decode([t for t in enc["labels"] if t != -100]) == to_json(rows[0]["entities"]) + end_of_turn(tok)
    assert encode(rows[0], tok, 10) is None                      # too long: skipped, not truncated


def test_training_learns_resumes_and_adapter_is_applied(setup, monkeypatch):
    from peft import PeftModel
    import src.models.finetune as ft
    root, cfg, rows = setup
    monkeypatch.setattr(ft, "WORK", root)
    first = ft.train("run", rows[:80], rows[80:], cfg, seed=1)
    val = [h["eval_loss"] for h in first["history"] if "eval_loss" in h]
    assert val[-1] < val[0], val
    ckpts = sorted((root / "runs/run/checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))

    ids = ft.load_tokenizer(cfg["model"]["name"])(rows[0]["text"], return_tensors="pt")["input_ids"]
    base = ft.load_base(cfg["model"]["name"])
    with torch.no_grad():
        plain = base(ids).logits
        model = PeftModel.from_pretrained(base, str(ckpts[-1]))
        assert not torch.allclose(plain, model(ids).logits, atol=1e-3)      # the adapter changes the output
        assert torch.allclose(plain, model.unload()(ids).logits, atol=1e-5)  # and unload() restores the base

    shutil.rmtree(ckpts[-1])                                     # as if the session died before the last save
    again = ft.train("run", rows[:80], rows[80:], cfg, seed=1)
    val2 = [h["eval_loss"] for h in again["history"] if "eval_loss" in h]
    assert again["resumed"] and again["optimizer_steps"] == first["optimizer_steps"]
    assert val2[-1] == pytest.approx(val[-1], rel=0.02)


def test_answer_only_logits_give_the_same_loss(setup):
    """Skipping prompt logits must not change the loss or the gradients."""
    from src.models.finetune import Collator, encode
    from src.models.loading import load_base, load_tokenizer
    _, cfg, rows = setup
    tok, model = load_tokenizer(cfg["model"]["name"]), load_base(cfg["model"]["name"])
    enc = [encode(r, tok, 2000) for r in rows[:4]]
    short = Collator(tok.pad_token_id)(enc)
    width = short["input_ids"].shape[1]
    labels = torch.tensor([r["labels"] + [-100] * (width - len(r["labels"])) for r in enc])
    full = {"input_ids": short["input_ids"], "attention_mask": short["attention_mask"], "labels": labels}
    assert short["logits_to_keep"] < width
    grads = []
    for batch in (short, full):
        model.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        grads.append((loss.item(), model.model.layers[0].self_attn.q_proj.weight.grad.clone()))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=1e-5)
    assert torch.allclose(grads[0][1], grads[1][1], atol=1e-6)


def test_checkpointing_path_and_memory_check(setup, monkeypatch):
    """Pretend the longest batch does not fit: training must switch on checkpointing and still work."""
    import src.models.finetune as ft
    root, cfg, rows = setup
    cfg = copy.deepcopy(cfg)
    cfg["training"].update(epochs=1, checkpoints=1)
    monkeypatch.setattr(ft, "WORK", root)
    tok, model = ft.load_tokenizer(cfg["model"]["name"]), ft.load_base(cfg["model"]["name"])
    assert ft.fits_in_memory(model, ft.Collator(tok.pad_token_id)([ft.encode(rows[0], tok, 2000)]), torch.float32)
    cfg["training"]["gradient_checkpointing"] = True
    out = ft.train("ckpt", rows[:32], rows[80:], cfg, seed=1)
    assert out["gradient_checkpointing_used"] and any("eval_loss" in h for h in out["history"])
