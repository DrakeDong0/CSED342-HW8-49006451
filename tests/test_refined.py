"""Checks for the optional architecture, independent of the baseline checks."""
import unittest
import torch
from torch import nn
from model_config import check_model_rules
from model_refined import GPT, Block, CausalSelfAttention, apply_rotary, causal_lm_loss, generate
from model_refined_config import GPTConfig
from model_prenorm import GPTConfig as PreNormConfig


class RefinedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_parameter_limits_and_tied_weights(self):
        for cfg in (PreNormConfig(), GPTConfig()):
            model = GPT(cfg)
            self.assertLessEqual(check_model_rules(model, cfg, "model_refined")[1], 5_000_000)
            self.assertIs(model.wte.weight, model.lm_head.weight)

    def test_identity_residual_path(self):
        class Zero(nn.Module):
            def forward(self, x):
                return torch.zeros_like(x)
        block = Block(PreNormConfig(n_layer=1, n_embd=8, n_head=2))
        block.attn = Zero()
        block.mlp = Zero()
        x = torch.randn(2, 5, 8) * 3 + 2
        torch.testing.assert_close(block(x), x)

    def test_causality_and_gradients(self):
        for positions in ("learned", "rotary"):
            model = GPT(GPTConfig(n_layer=2, n_embd=16, n_head=2,
                                  dropout=0.0, positional_encoding=positions)).eval()
            x = torch.randint(512, (2, 8))
            other = x.clone()
            other[:, 4:] = (other[:, 4:] + 1) % 512
            logits = model(x)
            self.assertEqual(tuple(logits.shape), (2, 8, 512))
            torch.testing.assert_close(logits[:, :4], model(other)[:, :4])
            causal_lm_loss(logits, torch.randint(512, (2, 8))).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_generation_past_context(self):
        model = GPT(GPTConfig(n_layer=1, n_embd=16, n_head=2, block_size=8))
        prompt = torch.randint(512, (2, 12))
        result = generate(model, prompt, 3)
        self.assertEqual(tuple(result.shape), (2, 15))
        torch.testing.assert_close(result[:, :12], prompt)
        self.assertTrue(model.training)

    def test_rotary_values(self):
        attention = CausalSelfAttention(GPTConfig(n_embd=8, n_head=2))
        x = torch.tensor([[[[1., 0., 1., 0.]]]])
        output = apply_rotary(x, attention.rotary_cos[:, :, 1:2], attention.rotary_sin[:, :, 1:2])
        angles = torch.tensor([1., 0.01])
        expected = torch.stack((angles.cos(), angles.sin()), dim=-1).reshape_as(x)
        torch.testing.assert_close(output, expected)

    def test_rotary_relative_positions(self):
        attention = CausalSelfAttention(GPTConfig(n_embd=16, n_head=2))
        q, k = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
        def rotate(x, position):
            return apply_rotary(x, attention.rotary_cos[:, :, position:position+1],
                                attention.rotary_sin[:, :, position:position+1])
        torch.testing.assert_close(rotate(q, 2).norm(dim=-1), q.norm(dim=-1))
        a = (rotate(q, 2) * rotate(k, 7)).sum(-1)
        b = (rotate(q, 5) * rotate(k, 10)).sum(-1)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        self.assertIsNone(GPT(GPTConfig(n_layer=1)).wpe)


if __name__ == "__main__":
    unittest.main()
