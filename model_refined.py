"""Problem 3: pre-normalized GPT with rotary positional embeddings.

Pre-LN reference: https://proceedings.mlr.press/v119/xiong20b.html
RoPE reference: https://arxiv.org/abs/2104.09864
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model_refined_config import GPTConfig


def apply_rotary(x, cos, sin):
    """Rotate adjacent feature pairs in each Query or Key head."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin,
                        even * sin + odd * cos), dim=-1).flatten(-2)


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare input token IDs and their correct next-token IDs.
    Example: input = [12, 300, 87], target = [300, 87, 42].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.use_rotary = config.positional_encoding == "rotary"
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )
        if self.use_rotary:
            frequencies = 10000.0 ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim)
            angles = torch.outer(torch.arange(config.block_size).float(), frequencies)
            self.register_buffer("rotary_cos", angles.cos()[None, None], persistent=False)
            self.register_buffer("rotary_sin", angles.sin()[None, None], persistent=False)

    def forward(self, x):
        """2a: Masked multi-head attention.
        Compute scaled dot-product attention for each head. Future tokens
        must have zero attention weight. The code prepares Q, K, V and joins the heads.
        """
        batch_size, length, embedding_size = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        if self.use_rotary:
            cos = self.rotary_cos[:, :, :length].to(q.dtype)
            sin = self.rotary_sin[:, :, :length].to(q.dtype)
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        # Inputs: q, k, v, mask, self.head_dim, self.attn_dropout.
        # Compute scaled dot-product scores, mask future positions before
        # softmax, apply attention dropout, and aggregate the Value vectors.
        # Output: out (same shape as v). Do not use prebuilt attention.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        """Pre-LN block; normalization is inside each residual branch."""
        # Inputs: x, self.attn, self.mlp, self.ln_1, self.ln_2.
        # Normalize inside each residual branch, before attention and the MLP.
        # Output: return updated embeddings (same shape as x).
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = (nn.Embedding(config.block_size, config.n_embd)
                    if config.positional_encoding == "learned" else None)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=1e-5)
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """2c: Predict next-token logits of shape (B, T, V), where V=512."""
        positions = torch.arange(idx.shape[1], device=idx.device)
        token_embeddings = self.wte(idx)
        position_embeddings = self.wpe(positions) if self.wpe is not None else 0
        # Inputs: token_embeddings, position_embeddings, self.drop,
        # self.blocks, self.lm_head.
        # Combine the embeddings, apply dropout, pass through the blocks,
        # and obtain the raw vocabulary scores using the final linear layer.
        # Output: return logits (B, T, V); do not apply softmax here.
        x = self.drop(token_embeddings + position_embeddings)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """2d: Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    # Inputs: scores, correct_tokens (already aligned).
    # Output: return the mean cross-entropy loss as a scalar tensor.
    # You may use F.cross_entropy.
    return F.cross_entropy(scores, correct_tokens)


def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """2e: Generate one token at a time starting from the given prompt."""
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -model.config.block_size:]
            # Inputs: model, idx, context, select_next_token (provided above),
            # temperature, top_k, generator.
            # Predict the next token from the last position of context,
            # choose it with the helper, and append it to the full idx.
            # Output: update idx by adding one token per sequence.
            scores = model(context)[:, -1, :]
            next_token = select_next_token(
                scores, temperature, top_k, generator
            )
            idx = torch.cat((idx, next_token), dim=1)
        return idx
    finally:
        model.train(was_training)
