"""Strict validation and lenient recovery of model output.

Strict validity answers "did the model obey the format?". Recovery answers "what did it extract?".
Both are reported, so a fenced but otherwise correct answer is a format failure, not an NER failure.
"""
import json
import re

TYPES = ("PER", "ORG", "LOC")


def strict_problems(raw):
    """Every way `raw` departs from the required JSON. An empty list means valid."""
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, RecursionError):
        return ["invalid_json_syntax"]
    if not isinstance(obj, dict):
        return ["top_level_not_object"]
    problems = []
    if "entities" not in obj:
        return ["missing_entities_key"]
    if set(obj) != {"entities"}:
        problems.append("extra_top_level_field")
    if not isinstance(obj["entities"], list):
        return problems + ["entities_not_array"]
    for e in obj["entities"]:
        if not isinstance(e, dict):
            problems.append("entity_not_object")
            continue
        if not {"text", "type"} <= set(e):
            problems.append("missing_entity_field")
        if set(e) - {"text", "type"}:
            problems.append("extra_entity_field")
        if "text" in e and not (isinstance(e["text"], str) and e["text"].strip()):
            problems.append("empty_or_nonstring_text")
        if "type" in e and e["type"] not in TYPES:
            problems.append("invalid_entity_type")
    return sorted(set(problems))


def recover_entities(raw):
    """Entities from the first JSON object holding an `entities` array; [] when there is none.

    Surrounding prose and markdown fences are skipped. Unusable items are dropped. Nothing is
    guessed: unknown types are not mapped and truncated JSON is not repaired.
    """
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw, m.start())
        except (json.JSONDecodeError, RecursionError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("entities"), list):
            return [{"text": e["text"], "type": e["type"]} for e in obj["entities"]
                    if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip()
                    and e.get("type") in TYPES]
    return []


def to_json(entities):
    return json.dumps({"entities": entities}, ensure_ascii=False)
