"""Model loading that adapts to the GPU actually present."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.common import hardware, log


def compute_dtype(name):
    """bf16 where native (Ampere and later). Otherwise fp16, except Gemma 3, whose activations can
    overflow fp16, so it gets fp32. CPU uses fp32."""
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float32 if "gemma-3" in name.lower() else torch.float16


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(name, quantization="none"):
    dtype = compute_dtype(name)
    kwargs = {"dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    log.info("loaded %s: %.2fB parameters, %s, quantization=%s, hardware=%s", name,
             count_parameters(model) / 1e9, dtype, quantization, hardware())
    return model


def count_parameters(model):
    """True count: bitsandbytes packs two 4-bit weights per stored element."""
    return sum(p.numel() * (2 if p.__class__.__name__ == "Params4bit" else 1) for p in model.parameters())


def estimate_memory_gb(n_params, quantization, dtype, batch, length, layers, hidden, vocab):
    """Rough training estimate, printed before training next to the measured peak afterwards.
    Activations: about 12 hidden-size tensors per layer are kept for backward, plus one fp32 input for
    each of the 7 LoRA layers. Logits: about 14 bytes per value (fp16, fp32, log-probabilities, gradient). Optimiser state covers LoRA weights only and is negligible."""
    width = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}[dtype]
    weights = n_params * (0.55 if quantization == "4bit" else width)
    activations = layers * batch * length * hidden * (12 * width + 7 * 4)
    logits = batch * length * vocab * 14
    return {k: round(v / 2**30, 2) for k, v in
            {"weights": weights, "activations": activations, "logits": logits,
             "total": weights + activations + logits}.items()}
