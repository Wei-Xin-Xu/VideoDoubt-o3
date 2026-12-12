"""Install the assistant-mask chat template used for recurrent training."""

from pathlib import Path

_SUPPORTED_TOKENIZERS = {"Qwen2TokenizerFast"}
_TEMPLATE_DIR = Path(__file__).parent


def set_chat_template(tokenizer):
    """Attach the local template that marks generated assistant tokens."""
    name = type(tokenizer).__name__
    if name not in _SUPPORTED_TOKENIZERS:
        raise ValueError(f"Unsupported tokenizer class: {name}")
    tokenizer.chat_template = (_TEMPLATE_DIR / f"{name}.j2").read_text(encoding="utf-8")
    return tokenizer
