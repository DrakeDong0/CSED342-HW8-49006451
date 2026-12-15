"""Problem 3 configuration; the required baseline keeps its own configuration."""
from dataclasses import dataclass

@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1
    positional_encoding: str = "learned"

    def __post_init__(self):
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) < 1 or self.n_embd % self.n_head:
            raise ValueError("Invalid model dimensions.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if self.positional_encoding not in ("learned", "rotary"):
            raise ValueError("Unknown positional encoding.")
        if self.positional_encoding == "rotary" and (self.n_embd // self.n_head) % 2:
            raise ValueError("Rotary attention requires an even head dimension.")
