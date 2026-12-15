"""Experiment 1: pre-normalization with learned positional embeddings.

The wrapper fixes the first experiment's configuration for reproducibility.
"""
from dataclasses import dataclass
from model_refined_config import GPTConfig as RefinedConfig
from model_refined import GPT, causal_lm_loss, train_step, generate


@dataclass(frozen=True)
class GPTConfig(RefinedConfig):
    positional_encoding: str = "learned"
