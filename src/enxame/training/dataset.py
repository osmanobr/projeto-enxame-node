"""Preparação de dataset real do SQLite para o piloto de treinamento (P-04).

Funções puras, sem dependência de PyTorch/Transformers, para:
- carregar textos reais da tabela ``datasets`` do SQLite;
- tokenizar com um tokenizer compatível (``encode`` ou chamável);
- dividir o fluxo de tokens de forma determinística em treino e validação;
- montar janelas de tamanho ``seq_length`` com padding e máscara de loss.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class TokenWindow:
    """Janela fixa de tokens; posições após ``length`` são padding."""

    input_ids: tuple[int, ...]
    length: int

    def labels(self) -> list[int]:
        return list(self.input_ids[: self.length]) + [-100] * (
            len(self.input_ids) - self.length
        )

    def attention_mask(self) -> list[int]:
        return [1] * self.length + [0] * (len(self.input_ids) - self.length)


@dataclass(frozen=True)
class PreparedDataset:
    train_windows: list[TokenWindow]
    validation_windows: list[TokenWindow]
    train_tokens: int
    validation_tokens: int
    total_tokens: int
    pad_token_id: int
    seq_length: int
    validation_fraction: float


def load_dataset_texts(dataset_db: str | Path, dataset_id: str = "") -> list[str]:
    """Lê o(s) texto(s) real(is) da tabela ``datasets`` no SQLite."""

    path = Path(dataset_db)
    if not path.is_file():
        raise FileNotFoundError(f"banco SQLite do dataset não encontrado: {path}")
    connection = sqlite3.connect(path)
    try:
        try:
            if dataset_id:
                rows = connection.execute(
                    "SELECT text FROM datasets WHERE dataset_id=?", (dataset_id,)
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT text FROM datasets ORDER BY created_at, dataset_id"
                ).fetchall()
        except sqlite3.OperationalError as error:
            raise ValueError(
                f"não foi possível ler a tabela datasets em {path}: {error}"
            ) from error
    finally:
        connection.close()

    if not rows:
        target = f"dataset_id={dataset_id}" if dataset_id else "datasets"
        raise ValueError(f"nenhum dataset real encontrado no SQLite ({target})")
    texts = [
        str(row[0])
        for row in rows
        if row[0] is not None and str(row[0]).strip()
    ]
    if not texts:
        raise ValueError("dataset real sem texto no SQLite")
    return texts


def _encode_text(text: str, tokenizer: Any) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            encoded = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            encoded = tokenizer.encode(text)
    else:
        encoded = tokenizer(text, add_special_tokens=False)
        if isinstance(encoded, dict):
            encoded = encoded.get("input_ids", [])
    if encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(token) for token in encoded]


def tokenize_texts(
    texts: Sequence[str],
    tokenizer: Any,
    *,
    eos_token_id: int | None = None,
) -> list[int]:
    """Tokeniza textos reais e concatena o fluxo de tokens."""

    token_ids: list[int] = []
    for text in texts:
        piece = _encode_text(str(text), tokenizer)
        token_ids.extend(piece)
        if eos_token_id is not None:
            token_ids.append(int(eos_token_id))
    if not token_ids:
        raise ValueError("a tokenização do dataset real retornou vazio")
    return token_ids


def split_token_stream(
    token_ids: Sequence[int], validation_fraction: float = 0.1
) -> tuple[list[int], list[int]]:
    """Divide o fluxo de tokens deterministicamente em treino e validação.

    Garante pelo menos 2 tokens em cada parte (mínimo para uma loss causal)
    quando o dataset tem tamanho suficiente.
    """

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction deve estar entre 0 e 1")
    total = len(token_ids)
    if total < 4:
        raise ValueError(
            "dataset real curto demais para split treino/validação "
            f"({total} tokens; mínimo 4)"
        )
    validation_count = max(2, int(total * validation_fraction))
    validation_count = min(validation_count, total - 2)
    cut = total - validation_count
    return list(token_ids[:cut]), list(token_ids[cut:])


def build_windows(
    token_ids: Sequence[int], seq_length: int, pad_token_id: int
) -> list[TokenWindow]:
    """Quebra o fluxo em janelas de até ``seq_length`` com padding à direita."""

    if seq_length < 1:
        raise ValueError("seq_length deve ser maior ou igual a 1")
    windows: list[TokenWindow] = []
    for start in range(0, len(token_ids), seq_length):
        chunk = [int(token) for token in token_ids[start : start + seq_length]]
        if len(chunk) < 2:
            # Uma janela de 1 token não produz alvo de loss causal.
            continue
        length = len(chunk)
        padded = chunk + [int(pad_token_id)] * (seq_length - length)
        windows.append(TokenWindow(input_ids=tuple(padded), length=length))
    return windows


def prepare_dataset(
    texts: Sequence[str],
    tokenizer: Any,
    seq_length: int,
    *,
    validation_fraction: float = 0.1,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
) -> PreparedDataset:
    """Carrega, tokeniza, divide e monta janelas treino/validação do dataset real."""

    if seq_length < 1:
        raise ValueError("seq_length deve ser maior ou igual a 1")
    eos = eos_token_id
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    pad = pad_token_id
    if pad is None:
        pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = eos if eos is not None else 0
    pad = int(pad)

    token_ids = tokenize_texts(texts, tokenizer, eos_token_id=eos)
    train_tokens, validation_tokens = split_token_stream(
        token_ids, validation_fraction
    )
    train_windows = build_windows(train_tokens, seq_length, pad)
    validation_windows = build_windows(validation_tokens, seq_length, pad)
    if not train_windows or not validation_windows:
        raise ValueError(
            "não foi possível montar janelas de treino e validação "
            f"(seq_length={seq_length}, treino={len(train_tokens)}, "
            f"validação={len(validation_tokens)})"
        )
    return PreparedDataset(
        train_windows=train_windows,
        validation_windows=validation_windows,
        train_tokens=len(train_tokens),
        validation_tokens=len(validation_tokens),
        total_tokens=len(token_ids),
        pad_token_id=pad,
        seq_length=seq_length,
        validation_fraction=validation_fraction,
    )
