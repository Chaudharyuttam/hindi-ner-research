"""Unit tests for everything a reported number depends on."""
import numpy as np
import pytest

from src.data.bio_to_json import bio_to_spans, bio_violations, to_example
from src.data.clean_dataset import Ledger, clean, safe_pool
from src.data.leakage_check import leakage_report, normal_key
from src.data.load_dataset import _to_tags, malformed_reason, read_split
from src.data.noise import Lexicon, boundary_edge, row_flags
from src.evaluation.bootstrap import bootstrap
from src.evaluation.error_analysis import errors_in
from src.evaluation.scorer import aggregate, score, sentence_counts
from src.utils.common import load_config
from src.utils.json_parser import recover_entities, strict_problems, to_json

CFG = {"min_tokens": 1, "max_tokens": 60, "lexicon_max_ngram": 3, "lexicon_min_count": 10,
       "strong_label_rate": 0.9, "weak_label_rate": 0.05, "type_majority": 0.95}


def row(text, tags, i="x"):
    return {"id": i, "tokens": text.split(), "tags": tags.split()}


def ent(*pairs):
    return [{"text": t, "type": k} for t, k in pairs]


@pytest.mark.parametrize("tags,spans", [
    ("O O", []),
    ("B-PER I-PER O B-LOC", [(0, 2, "PER"), (3, 4, "LOC")]),
    ("B-PER B-PER", [(0, 1, "PER"), (1, 2, "PER")]),           # neighbours stay apart
    ("O I-ORG I-ORG", [(1, 3, "ORG")]),                        # orphan I- opens an entity
    ("B-PER I-LOC", [(0, 1, "PER"), (1, 2, "LOC")]),           # type change splits
    ("O B-ORG I-ORG", [(1, 3, "ORG")]),                        # entity at the end of the sentence
])
def test_spans(tags, spans):
    assert bio_to_spans(tags.split()) == spans


def test_violations():
    assert bio_violations("I-PER O B-PER I-LOC I-LOC".split()) == [0, 3]


def test_conversion_is_verbatim():
    e = to_example(row("नरेंद्र मोदी नई दिल्ली में", "B-PER I-PER B-LOC I-LOC O"))
    assert e["entities"] == ent(("नरेंद्र मोदी", "PER"), ("नई दिल्ली", "LOC"))
    assert all(x["text"] in e["text"] for x in e["entities"])


def test_label_ids_follow_loading_script():
    assert _to_tags([0, 1, 2, 3, 4, 5, 6]) == "O B-PER I-PER B-ORG I-ORG B-LOC I-LOC".split()
    assert _to_tags(["B-LOC"]) == ["B-LOC"]


def test_malformed():
    assert malformed_reason(row("", "")) == "empty"
    assert malformed_reason(row("क ख", "O")) == "length_mismatch"
    assert malformed_reason(row("क", "B-MISC")) == "unknown_tag"


@pytest.mark.parametrize("raw,problem", [
    ('{"entities": []}', None), ('{"entities": [{"text": "क", "type": "PER"}]}', None),
    ("```json\n{\"entities\": []}\n```", "invalid_json_syntax"), ("[]", "top_level_not_object"),
    ("{}", "missing_entities_key"), ('{"entities": {}}', "entities_not_array"),
    ('{"entities": [], "x": 1}', "extra_top_level_field"), ('{"entities": ["क"]}', "entity_not_object"),
    ('{"entities": [{"text": "क"}]}', "missing_entity_field"),
    ('{"entities": [{"text": "क", "type": "PER", "start": 0}]}', "extra_entity_field"),
    ('{"entities": [{"text": " ", "type": "PER"}]}', "empty_or_nonstring_text"),
    ('{"entities": [{"text": "क", "type": "MISC"}]}', "invalid_entity_type"),
    ('{"entities": [{"text": "क", "type": ["PER"]}]}', "invalid_entity_type"),
])
def test_strict(raw, problem):
    assert strict_problems(raw) == ([] if problem is None else [problem])


def test_recovery():
    assert recover_entities('उत्तर:\n```json\n{"entities": [{"text": "क", "type": "PER"}]}\n```') == ent(("क", "PER"))
    assert recover_entities('{"entities": [{"text": "क", "type": "PER"}, {"text": "ख", "ty') == []
    assert recover_entities("कुछ नहीं") == []
    assert recover_entities('{"entities": [{"text": "क", "type": "MISC"}, {"text": "ख", "type": "LOC"}]}') == ent(("ख", "LOC"))


def test_scoring_counts():
    gold = ent(("दिल्ली", "LOC"), ("दिल्ली", "LOC"), ("राम", "PER"))
    c = sentence_counts(gold, ent(("दिल्ली", "LOC"), ("राम", "ORG")))
    assert c == {"PER": [0, 0, 1], "ORG": [0, 1, 0], "LOC": [1, 0, 1]}
    m = aggregate([c])["overall"]
    assert (m["precision"], m["recall"], m["f1"]) == (0.5, 0.3333, 0.4)


def test_malformed_output_is_penalised_not_skipped():
    ex = [{"id": "1", "text": "राम", "entities": ent(("राम", "PER"))}] * 2
    r, preds, _ = score(ex, ["garbage", to_json(ent(("राम", "PER")))])
    assert r["metrics"]["overall"]["recall"] == 0.5 and r["json_validity"]["invalid_pct"] == 50.0
    assert len(preds) == 2
    fenced = "```" + to_json(ent(("राम", "PER"))) + "```"
    r, _, _ = score(ex, [fenced, fenced])
    assert r["metrics"]["overall"]["f1"] == 1.0 and r["strict_metrics"]["overall"]["f1"] == 0.0


def test_matches_span_level_reference():
    """Agrees with an independent count when no text repeats inside a sentence."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        g = {(f"e{i}", "PER" if i % 2 else "LOC") for i in rng.choice(8, 4, replace=False)}
        p = {(f"e{i}", "PER" if i % 2 else "LOC") for i in rng.choice(8, 3, replace=False)}
        m = aggregate([sentence_counts(ent(*g), ent(*p))])["overall"]
        assert (m["tp"], m["fp"], m["fn"]) == (len(g & p), len(p - g), len(g - p))


def test_bootstrap():
    good = [{"PER": [1, 0, 0], "ORG": [0, 0, 0], "LOC": [0, 0, 0]}] * 50
    bad = [{"PER": [0, 1, 1], "ORG": [0, 0, 0], "LOC": [0, 0, 0]}] * 50
    d = bootstrap({"a": bad, "b": good}, [("a", "b")], 1000)["differences"]["b - a"]["overall"]
    assert d["delta_f1"] == 1.0 and d["ci_excludes_zero"]
    same = bootstrap({"a": good, "b": good}, [("a", "b")], 1000)["differences"]["b - a"]["overall"]
    assert same["delta_f1"] == 0 and not same["ci_excludes_zero"]


def test_normal_key():
    assert normal_key({"tokens": ["राम", "ने", "।"]}) == normal_key({"tokens": ["राम", "ने"]})
    assert normal_key({"tokens": ["क\u200dष"]}) == normal_key({"tokens": ["कष"]})
    assert normal_key({"tokens": ["की"]}) != normal_key({"tokens": ["का"]})      # vowel signs survive


def test_leakage_counts():
    a, b = row("राम गया ।", "B-PER O O"), row("राम गया", "B-PER O")
    r = leakage_report({"train": [a, a], "test": [b]})
    assert r["exact"]["cross"]["train|test"]["shared_sentences"] == 0
    assert r["normalized"]["cross"]["train|test"] == {"shared_sentences": 1, "train_rows": 2, "test_rows": 1}
    assert r["exact"]["within"]["train"]["redundant_rows"] == 1


def test_boundary():
    assert boundary_edge("राम ने".split(), [(0, 2, "PER")])
    assert not boundary_edge("बैंक ऑफ इंडिया".split(), [(0, 3, "ORG")])
    assert not boundary_edge("पार्टी ( भाजपा )".split(), [(0, 4, "ORG")])


def noisy_rows():
    rows = [row(f"दिल्ली शहर अंक{i}", "B-LOC O O", f"a{i}") for i in range(30)]
    rows += [row(f"दिल्ली विश्वविद्यालय पद{i}", "B-ORG I-ORG O", f"n{i}") for i in range(3)]
    return rows + [row("दिल्ली शहर बड़ा", "O O O", "missing"), row("दिल्ली शहर पुराना", "B-ORG O O", "type")]


def test_lexicon_detectors():
    rows = noisy_rows()
    lex = Lexicon(rows, CFG)
    by_id = {r["id"]: row_flags(r, lex) for r in rows}
    assert "missing_entity" in by_id["missing"] and "type_inconsistent" in by_id["type"]
    assert by_id["n0"] == {} and by_id["a0"] == {}          # nested "दिल्ली" in a university is legitimate


def test_cleaning_removes_leaks_and_keeps_the_ledger_consistent():
    train = noisy_rows() + [row("परीक्षा वाक्य", "O O", "leak"), row("दिल्ली शहर अंक0", "B-LOC O O", "dup")]
    ledger = Ledger(train)
    safe = safe_pool(train, [row("दिल्ली शहर अंक1", "B-LOC O O", "v")], [row("परीक्षा वाक्य ।", "O O O", "t")], CFG, ledger)
    ids = {r["id"] for r in clean(safe, CFG, ledger)[0]}
    assert not ids & {"leak", "dup", "missing", "type", "a1"} and {"a0", "n0"} <= ids
    n = ledger.start
    for r in ledger.rules:
        n -= r["removed"]
        assert n == r["remaining"]
    assert n == len(ids)


def test_error_categories():
    ex = {"id": "1", "text": "राम कुमार ज़फ़र दिल्ली संघ गए", "entities": ent(("राम कुमार", "PER"), ("दिल्ली", "LOC"), ("ज़फ़र", "PER"))}
    pred = ent(("राम", "PER"), ("दिल्ली", "ORG"), ("जफर", "PER"), ("गए", "LOC"))
    got = {c for c, _, _ in errors_in(ex, to_json(pred), pred, set())}
    assert {"boundary", "type_confusion", "false_positive"} <= got
    assert errors_in(ex, "x", [], set())[0][0] == "json_generation"
    assert ("ambiguous_name") in {c for c, _, _ in errors_in(ex, to_json(pred), pred, {"दिल्ली"})}


def test_loader_reads_synthetic_zip(tmp_path):
    from tests.smoke_fixture import build_zip
    build_zip(tmp_path / "z.zip", n_train=30)
    rows, schema = read_split(tmp_path / "z.zip", "hi", "test")
    assert len(rows) == 40 and schema == {"words": "list[str]", "ner": "list[str]"}


def test_empty_rows_do_not_dilute_validity():
    ex = [{"id": "1", "text": "राम", "entities": []}, {"id": "2", "text": "", "entities": []}]
    r, preds, _ = score(ex, ["garbage", to_json([])])
    assert r["json_validity"]["invalid_pct"] == 100.0 and len(preds) == 2


def test_config_respects_constraints():
    cfg = load_config()
    assert cfg["training"]["second_seed"] != cfg["seed"]
    assert max(cfg["training"]["sizes"]) <= cfg["cleaning"]["pool_size"]
