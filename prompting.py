"""One prompt, shared by the baseline, training and evaluation."""
from src.utils.json_parser import to_json

SYSTEM = ("You extract named entities from Hindi sentences. Entity types: PER (person), ORG (organisation), "
          "LOC (location). Copy each entity exactly as written in the sentence, in order of appearance. "
          'Reply with JSON only: {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]}. '
          'If there are no entities, reply {"entities": []}.')


def user_message(sentence):
    return f'Extract named entities from this Hindi sentence:\n"{sentence}"'


def build_prompt(tokenizer, sentence, shots=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        messages += [{"role": "user", "content": user_message(s["text"])},
                     {"role": "assistant", "content": to_json(s["entities"])}]
    messages.append({"role": "user", "content": user_message(sentence)})
    # enable_thinking matters only to Qwen3's template; other templates ignore it
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def end_of_turn(tokenizer):
    """Token that closes an assistant turn. Gemma's eos_token is not the one its chat format uses."""
    for t in ("<|im_end|>", "<end_of_turn>"):
        i = tokenizer.convert_tokens_to_ids(t)
        if i is not None and i != tokenizer.unk_token_id:
            return t
    return tokenizer.eos_token
