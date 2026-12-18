"""Synthetic inputs for checking that the code runs. NOT Naamapadam, and its scores mean nothing.

Writes a zip in Naamapadam's layout with planted noise, plus a tiny randomly initialised Qwen3-style
model trained for a minute so that some of its answers are valid JSON.
   python -m tests.smoke_fixture OUT_DIR
"""
import json
import random
import sys
import zipfile
from pathlib import Path

PER = ["राम कुमार", "सीता देवी", "अमित शर्मा", "नेहा वर्मा", "रवि सिंह", "गीता"]
LOC = ["दिल्ली", "लखनऊ", "मुंबई", "नई दिल्ली", "जयपुर"]
ORG = ["दिल्ली विश्वविद्यालय", "भारतीय रेल", "राज्य सभा", "किसान संघ"]
TEMPLATES = ["{P} ने {L} में बैठक की ।", "{P} {O} के सदस्य हैं ।", "{O} का कार्यालय {L} में है ।", "{L} से {P} कल लौटे ।",
             "आज मौसम बहुत अच्छा है ।", "{P} और {Q} {L} गए ।"]


def sentence(rng):
    words, tags = [], []
    for part in rng.choice(TEMPLATES).split():
        pool = {"{P}": (PER, "PER"), "{Q}": (PER, "PER"), "{L}": (LOC, "LOC"), "{O}": (ORG, "ORG")}.get(part)
        if pool is None:
            words.append(part); tags.append("O")
        else:
            for i, w in enumerate(rng.choice(pool[0]).split()):
                words.append(w); tags.append(("B-" if i == 0 else "I-") + pool[1])
    at = len(words) - 1
    words[at:at] = [f"क्रमांक{rng.randrange(10**6)}"]; tags[at:at] = ["O"]       # makes sentences distinct
    return words, tags


def build_zip(path, n_train=1500, seed=0):
    rng = random.Random(seed)
    test, val, train = ([sentence(rng) for _ in range(n)] for n in (40, 120, n_train))
    for i, (w, t) in enumerate(train):                                            # planted silver noise
        tagged = [k for k, x in enumerate(t) if x != "O"]
        if i % 25 == 0 and tagged:
            t[tagged[0]:tagged[-1] + 1] = ["O"] * (tagged[-1] + 1 - tagged[0])     # missing entity
        elif i % 25 == 1 and tagged and tagged[-1] + 1 < len(t):
            t[tagged[-1] + 1] = "I-" + t[tagged[-1]][2:]                           # boundary runs on
        elif i % 25 == 2 and tagged:
            t[tagged[0]] = "I-" + t[tagged[0]][2:]                                 # invalid BIO
    train += [train[5], train[6], test[0], val[0]] + [([], [])]                   # repeats, leaks, empty row
    val += [test[1], val[3]]
    test[7] = test[20] = ([], [])                                                # the real test split has empty rows
    with zipfile.ZipFile(path, "w") as z:
        for name, rows in (("train", train), ("val", val), ("test", test)):
            z.writestr(f"hi/hi_{name}.json", "".join(json.dumps({"words": w, "ner": t}, ensure_ascii=False) + "\n" for w, t in rows))


def build_model(path, seed=0, steps=350):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from src.data.bio_to_json import to_example
    from src.models.finetune import Collator, encode
    rng = random.Random(seed + 1)
    examples = []
    for i in range(1500):
        w, t = sentence(rng)
        examples.append(to_example({"id": str(i), "tokens": w, "tags": t}))
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    texts = [e["text"] + json.dumps({"entities": e["entities"]}, ensure_ascii=False) for e in examples]
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                           special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                         "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=32, max_position_embeddings=2048, tie_word_embeddings=True,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None))
    data, collate = [encode(e, tok, 2000) for e in examples], Collator(tok.pad_token_id)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(steps):
        loss = model(**collate(rng.sample(data, 8))).loss
        loss.backward(); opt.step(); opt.zero_grad()
    print("tiny model final loss", round(loss.item(), 3))
    model.save_pretrained(path); tok.save_pretrained(path)


if __name__ == "__main__":
    import yaml
    from src.utils.common import ROOT
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True)
    build_zip(out / "naamapadam_synthetic.zip")
    build_model(out / "tiny_model")
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg["cleaning"].update(lexicon_min_count=20, pool_size=400, val_loss_size=40, val_select_size=20)
    cfg["model"].update(name=str(out / "tiny_model"), candidates=[str(out / "tiny_model")], probe_size=8)
    cfg["generation"].update(max_new_tokens=120)
    cfg["training"].update(sizes=[64, 128], epochs=1, checkpoints=2, max_length=2000, logging_steps=2)
    cfg["evaluation"].update(bootstrap_resamples=1000)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
