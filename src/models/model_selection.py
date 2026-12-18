"""Measure candidate models: size, context, licence, tokens per Hindi sentence."""
import statistics

from transformers import AutoConfig

from src.models.loading import load_tokenizer
from src.utils.common import log


def token_stats(tokenizer, sentences):
    """Sentence text only, without the prompt."""
    counts = [len(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in sentences]
    words = sum(len(s.split()) for s in sentences)
    return {"tokens_per_sentence": round(statistics.mean(counts), 2), "tokens_per_word": round(sum(counts) / words, 2),
            "max_tokens": max(counts)}


def describe(name, sentences):
    try:
        info = {}
        try:
            from huggingface_hub import HfApi
            mi = HfApi().model_info(name)
            info = {"licence": getattr(mi.card_data, "license", None), "gated": mi.gated,
                    "parameters": getattr(mi.safetensors, "total", None)}
        except Exception as e:                        # e.g. a local path: size is then counted at load
            info = {"hub_info": f"unavailable ({type(e).__name__})"}
        config = AutoConfig.from_pretrained(name).get_text_config()
        params = info.get("parameters")
        return {"model": name, **info, "context_length": config.max_position_embeddings, "vocab": config.vocab_size,
                "weights_gb_fp16": round(params * 2 / 2**30, 2) if params else None,
                **token_stats(load_tokenizer(name), sentences)}
    except Exception as e:
        log.warning("%s could not be inspected: %s", name, e)
        return {"model": name, "error": str(e).splitlines()[0][:200]}
