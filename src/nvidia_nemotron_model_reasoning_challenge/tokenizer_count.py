from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol

DEFAULT_NEMOTRON_TOKENIZER = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
DEFAULT_CONTEXT_LIMIT = 7680
REPLACEMENT_CHARACTER = "\ufffd"


class TokenizerLike(Protocol):
    """token 数集計に必要な tokenizer の最小 protocol。"""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """text を token id に変換する。"""

    def decode(
        self,
        token_ids: list[int],
        *,
        clean_up_tokenization_spaces: bool,
        skip_special_tokens: bool,
    ) -> str:
        """token id を表示用 piece に戻す。"""


@lru_cache(maxsize=4)
def _load_tokenizer(model_name: str = DEFAULT_NEMOTRON_TOKENIZER) -> TokenizerLike:
    """Nemotron tokenizer を遅延ロードする。"""

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ImportError("transformers が見つかりません。`uv sync` で依存関係を更新してください。") from error

    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def tokenize_text(
    text: str,
    *,
    tokenizer: TokenizerLike | None = None,
    model_name: str = DEFAULT_NEMOTRON_TOKENIZER,
    context_limit: int = DEFAULT_CONTEXT_LIMIT,
) -> dict[str, object]:
    """Nemotron tokenizer で text の token 数と token piece を返す。"""

    active_tokenizer = tokenizer if tokenizer is not None else _load_tokenizer(model_name)
    token_ids = [int(token_id) for token_id in active_tokenizer.encode(text, add_special_tokens=False)]
    token_rows = [
        {
            "index": index,
            "token_id": token_id,
            "text": _decode_token_text(active_tokenizer, token_id),
        }
        for index, token_id in enumerate(token_ids)
    ]
    return {
        "model_name": model_name,
        "token_count": len(token_ids),
        "character_count": len(text),
        "context_limit": context_limit,
        "context_usage_ratio": _compute_context_usage_ratio(len(token_ids), context_limit),
        "tokens": token_rows,
        "display_tokens": _build_display_tokens(active_tokenizer, token_ids, token_rows, text),
    }


def count_text_tokens(
    text: str,
    *,
    tokenizer: TokenizerLike | None = None,
    model_name: str = DEFAULT_NEMOTRON_TOKENIZER,
) -> int:
    """Nemotron tokenizer で text の token 数だけを返す。"""

    active_tokenizer = tokenizer if tokenizer is not None else _load_tokenizer(model_name)
    return len(active_tokenizer.encode(text, add_special_tokens=False))


def _compute_context_usage_ratio(token_count: int, context_limit: int) -> float:
    if context_limit <= 0:
        return 0.0
    return token_count / context_limit


def _decode_token_text(tokenizer: TokenizerLike, token_id: int) -> str:
    try:
        return tokenizer.decode(
            [token_id],
            clean_up_tokenization_spaces=False,
            skip_special_tokens=False,
        )
    except Exception:
        converter = getattr(tokenizer, "convert_ids_to_tokens", None)
        if callable(converter):
            return str(converter(token_id))
        return str(token_id)


def _build_display_tokens(
    tokenizer: TokenizerLike,
    token_ids: list[int],
    token_rows: list[dict[str, object]],
    source_text: str,
) -> list[dict[str, object]]:
    """表示用に、UTF-8 途中で割れた token piece を結合する。"""

    if not token_ids:
        return []

    raw_tokens = _convert_ids_to_token_strings(tokenizer, token_ids)
    decoder = _get_backend_decoder(tokenizer)
    if raw_tokens is None or decoder is None:
        return token_rows

    display_rows: list[dict[str, object]] = []
    pending_raw_tokens: list[str] = []
    pending_token_ids: list[int] = []
    pending_start_index = 0

    for index, (token_id, raw_token) in enumerate(zip(token_ids, raw_tokens, strict=True)):
        if not pending_raw_tokens:
            pending_start_index = index
        pending_raw_tokens.append(raw_token)
        pending_token_ids.append(token_id)

        decoded_text = _decode_raw_token_group(decoder, pending_raw_tokens)
        if REPLACEMENT_CHARACTER in decoded_text and index < len(token_ids) - 1:
            continue

        display_rows.append(
            _build_display_token_row(
                start_index=pending_start_index,
                end_index=index,
                token_ids=pending_token_ids,
                text=decoded_text,
            )
        )
        pending_raw_tokens = []
        pending_token_ids = []

    if "".join(str(row["text"]) for row in display_rows) != source_text:
        return [
            {
                "index": 0,
                "end_index": max(0, len(token_ids) - 1),
                "token_id": token_ids[0],
                "token_ids": token_ids,
                "text": source_text,
            }
        ]

    return display_rows


def _convert_ids_to_token_strings(tokenizer: TokenizerLike, token_ids: list[int]) -> list[str] | None:
    converter = getattr(tokenizer, "convert_ids_to_tokens", None)
    if not callable(converter):
        return None
    raw_tokens = [converter(token_id) for token_id in token_ids]
    if not all(isinstance(raw_token, str) for raw_token in raw_tokens):
        return None
    return raw_tokens


def _get_backend_decoder(tokenizer: TokenizerLike) -> Any | None:
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend_tokenizer, "decoder", None)
    if decoder is not None and callable(getattr(decoder, "decode", None)):
        return decoder
    return None


def _decode_raw_token_group(decoder: Any, raw_tokens: list[str]) -> str:
    try:
        return str(decoder.decode(raw_tokens))
    except Exception:
        return REPLACEMENT_CHARACTER


def _build_display_token_row(
    *,
    start_index: int,
    end_index: int,
    token_ids: list[int],
    text: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "index": start_index,
        "token_id": token_ids[0],
        "text": text,
    }
    if end_index != start_index:
        row["end_index"] = end_index
        row["token_ids"] = list(token_ids)
    return row
