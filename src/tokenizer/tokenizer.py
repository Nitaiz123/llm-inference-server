"""
Tokenizer wrapper for the inference server.

Provides a unified interface for:
  - BPE tokenization (GPT-2 style via tiktoken)
  - SentencePiece tokenization (LLaMA style)
  - Simple whitespace tokenizer for testing

In production, this would wrap HuggingFace tokenizers or tiktoken.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


class BaseTokenizer(ABC):
    """Abstract tokenizer interface."""

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs."""
        ...

    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text."""
        ...

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @property
    @abstractmethod
    def eos_token_id(self) -> int:
        ...

    @property
    @abstractmethod
    def bos_token_id(self) -> int:
        ...

    @property
    @abstractmethod
    def pad_token_id(self) -> int:
        ...


class SimpleTokenizer(BaseTokenizer):
    """
    Simple character-level tokenizer for testing and development.

    Maps each printable ASCII character to a token ID.
    Not suitable for production — use tiktoken or SentencePiece instead.
    """

    SPECIAL_TOKENS = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
    }

    def __init__(self):
        # Build vocabulary: special tokens + printable ASCII
        self._vocab: Dict[str, int] = dict(self.SPECIAL_TOKENS)
        self._id_to_token: Dict[int, str] = {v: k for k, v in self._vocab.items()}

        # Add printable ASCII characters (32-126)
        for i, char in enumerate(range(32, 127)):
            token_id = i + len(self.SPECIAL_TOKENS)
            ch = chr(char)
            self._vocab[ch] = token_id
            self._id_to_token[token_id] = ch

    def encode(self, text: str) -> List[int]:
        return [self._vocab.get(ch, self.SPECIAL_TOKENS["<unk>"]) for ch in text]

    def decode(self, token_ids: List[int]) -> str:
        result = []
        for tid in token_ids:
            token = self._id_to_token.get(tid, "")
            if token in self.SPECIAL_TOKENS:
                if token == "<eos>":
                    break
                continue
            result.append(token)
        return "".join(result)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def eos_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<eos>"]

    @property
    def bos_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<bos>"]

    @property
    def pad_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<pad>"]


class WordTokenizer(BaseTokenizer):
    """
    Simple word-level tokenizer for testing.

    Splits on whitespace and punctuation, builds a vocabulary
    from the provided corpus or uses a default small vocab.
    """

    SPECIAL_TOKENS = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}

    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        if vocab is not None:
            self._vocab = vocab
        else:
            # Default small vocabulary
            words = [
                "the", "a", "an", "is", "are", "was", "were", "be", "been",
                "have", "has", "do", "does", "will", "would", "can", "could",
                "should", "may", "might", "shall", "must", "to", "of", "in",
                "for", "on", "with", "at", "by", "from", "as", "into", "through",
                "during", "before", "after", "above", "below", "between", "out",
                "off", "over", "under", "again", "further", "then", "once",
                "hello", "world", "how", "what", "when", "where", "who", "why",
                "this", "that", "these", "those", "i", "you", "he", "she", "it",
                "we", "they", "me", "him", "her", "us", "them", "my", "your",
                "his", "its", "our", "their", "not", "no", "yes", "and", "or",
                "but", "if", "because", "while", "although", "however", "therefore",
            ]
            self._vocab = dict(self.SPECIAL_TOKENS)
            for i, w in enumerate(words):
                self._vocab[w] = i + len(self.SPECIAL_TOKENS)

        self._id_to_token = {v: k for k, v in self._vocab.items()}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def encode(self, text: str) -> List[int]:
        tokens = self._tokenize(text)
        return [self._vocab.get(t, self.SPECIAL_TOKENS["<unk>"]) for t in tokens]

    def decode(self, token_ids: List[int]) -> str:
        tokens = []
        for tid in token_ids:
            token = self._id_to_token.get(tid, "<unk>")
            if token == "<eos>":
                break
            if token not in self.SPECIAL_TOKENS:
                tokens.append(token)
        return " ".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def eos_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<eos>"]

    @property
    def bos_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<bos>"]

    @property
    def pad_token_id(self) -> int:
        return self.SPECIAL_TOKENS["<pad>"]
