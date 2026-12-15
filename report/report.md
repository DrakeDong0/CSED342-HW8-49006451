# Implementing a GPT Language Model

CSED342 Assignment 8 | Student ID 49006451 | Problems 1 and 2

This report explains the Transformer components, documents the five model implementations, and evaluates a baseline trained from scratch on the supplied TinyStories subset. The baseline has 4,902,400 parameters. After the required 5,000 steps, its selected checkpoint achieves validation PPL 8.1726 and test PPL 8.0198.

## Problem 1a  Self-attention

For each input token representation x, learned linear projections form a Query q, a Key k, and a Value v. A Query describes the information that the current token seeks. Each Key describes what its token can be matched against, and its Value contains information that can be passed to other positions. Query and Key vectors determine relevance; Value vectors supply the content of the resulting representation.

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

First, take the dot product of each Query with each Key. A row of QK^T contains one query's compatibility scores for the available keys. Divide by sqrt(d_k), where d_k is the Key dimension. This controls the growth of score magnitudes with vector dimension and helps avoid excessively concentrated softmax distributions. Apply softmax across the key positions in each row. The resulting nonnegative attention weights sum to one. Finally, multiply the weights by V to obtain a weighted sum of Value vectors for each query.

For example, permitted scaled scores [2, 1, 0] give weights approximately [0.665, 0.245, 0.090]. For Values [1, 0], [0, 1], and [1, 1], the output is approximately [0.755, 0.335]. The first Value contributes most because its Key has the highest compatibility with the Query.

## Problem 1b  Multiple heads and causal masking

Different attention heads have separate learned projections and can represent different relationships or feature subspaces at the same time. For example, one head might emphasize nearby words while another relates a pronoun to an earlier character. Such roles are learned, rather than assigned to individual heads. Head outputs are concatenated and projected back to the embedding dimension. In this baseline, eight heads each use dimension 256 / 8 = 32.

| Query token | Tokens it may attend to |
| --- | --- |
| I | I |
| like | I, like |
| cats | I, like, cats |

The decoder predicts the following token using only the prefix available at generation time. Allowing future tokens during training would reveal information about the target that is unavailable during generation. The causal mask therefore permits the current position and all earlier positions. Disallowed scores become negative infinity before softmax, so their attention weights are zero. Masking before softmax also normalizes the permitted positions correctly.

<!-- pagebreak -->

## Problem 1c  Positions and autoregressive generation

Self-attention without positional information does not directly distinguish the order of the input representations: permuting them permutes its outputs. Word order changes meaning, as in 'the dog chased the cat' versus 'the cat chased the dog.' Positional embeddings give the model an explicit representation of each token's location. This baseline learns a 256-dimensional vector for each of the 128 context positions and adds it to the token embedding.

Generation begins by encoding a prompt using the supplied BPE tokenizer. The model combines token and position embeddings and processes them through six causal Transformer blocks. The final linear layer, also called unembedding, maps each 256-dimensional representation to 512 raw vocabulary scores, or logits. A softmax can turn these scores into next-token probabilities; logits themselves are used for training loss.

To extend the prompt, generation uses the logits at the last context position. It either chooses the highest-scoring token or samples from the distribution, appends that token, and repeats with the updated prefix. Each appended token becomes input for the next prediction. Once the prefix exceeds 128 tokens, only its most recent 128 tokens are fed to the model, while the returned sequence retains the full prompt and continuation. The final token IDs are decoded back into text. The baseline shares the unembedding weight matrix with its token embedding matrix.

## Problem 2 Part A  Implementation

Only the five designated BEGIN_YOUR_CODE / END_YOUR_CODE regions in model.py were changed. All supplied layers, architecture and training configuration, tokenizer, dataset, training loop, and evaluation scripts were retained. No pretrained weights, prebuilt attention functions, or Transformer modules were used.

## 2a  Masked multi-head attention

The provided code projects and reshapes Q, K, and V to [B, H, T, 32]. The implementation computes Q @ K.transpose(-2, -1), divides by sqrt(32), and replaces future scores with negative infinity using the sliced causal mask. Softmax is applied along the key dimension, followed by the supplied attention dropout. Multiplying these weights by V produces [B, H, T, 32]. The supplied code rejoins heads and applies the output projection and dropout.

```text
A = softmax(mask(QK^T / sqrt(32)))
head_output = dropout(A) V
```

## 2b  Transformer block

The block uses the lecture's Add & Norm order: attention is added to its input, and LayerNorm is applied to that sum. The MLP then processes this normalized representation; its output is added back, followed by the second LayerNorm. Normalization thus occurs after each residual addition, as required by the baseline.

```text
u = LayerNorm_1(x + Attention(x))
y = LayerNorm_2(u + MLP(u))
```

<!-- pagebreak -->

## 2c  GPT forward pass

Token embeddings have shape [B, T, 256], and position embeddings have shape [T, 256]. Adding them broadcasts positions across the batch. After embedding dropout, the combined representations pass through all six blocks. The final linear layer yields logits with shape [B, T, 512]. No softmax or additional normalization layer is inserted into this forward pass.

## 2d  Next-token cross-entropy

The provided data loader already aligns each input token with the following token. For example, input [12, 300, 87] is paired with targets [300, 87, 42]. The implementation does not shift targets again. The prepared logits and targets are flattened to [B*T, 512] and [B*T], then F.cross_entropy returns a scalar mean negative log-likelihood.

```text
L = -(1 / N) sum_i log p(target_i | prefix_i)
PPL = exp(L)
```

Cross-entropy accepts raw logits and handles probability normalization internally. With uniform predictions across 512 tokens, the expected loss is ln(512), approximately 6.2383, and PPL is 512. Lower PPL means the model assigns higher geometric-mean probability to the correct next tokens under the same dataset, tokenizer, and evaluation procedure.

## 2e  Text generation

At each iteration, the model predicts from the cropped context and extracts logits at the last position. The supplied select_next_token helper implements greedy selection for temperature zero, or temperature-scaled sampling with optional top-k filtering otherwise. The selected token is concatenated to the full sequence. The surrounding supplied code disables gradients and dropout for generation and restores the model's original training mode afterward.

## Verification

All eight provided unittest tests passed: attention shape and causal masking, the Transformer block, GPT forward shape and causality, next-token loss and its gradient, generation, batch target alignment, baseline parameter count and tied weights, and tokenizer round-trip behavior. The exact test output is retained in report/test_results.txt.

Additional checks compared attention against an independent calculation that loops over individual queries and heads, and verified finite gradients through every parameter and a successful optimizer update on a small test model. Generation checks covered a prompt longer than its context, preservation of the full prompt, zero requested tokens, restoration of training mode, and repeatable sampling with an explicitly seeded CPU generator. All passed.

<!-- pagebreak -->

## Problem 2 Part B  Training and evaluation

The model was trained from scratch using the supplied TinyStories data and fixed 512-token byte-level BPE tokenizer. The splits contain 3,457,246 training tokens, 112,494 validation tokens, and 112,084 test tokens. Data and tokenizer integrity checks in the provided loader passed. Training updates used the training split; checkpoint selection used validation loss. The test split was evaluated after training.

Training used batch size 16, 5,000 steps, and seed 2026. AdamW used betas (0.9, 0.95), peak learning rate 0.0003, and weight decay 0.1. Gradient clipping used maximum norm 1.0. Warmup lasted 50 steps, and the learning-rate floor was 10% of the peak. Validation was evaluated initially and every 100 steps with evaluation batch size 16. Model dropout was 0.1, and the supplied two-layer MLP used GELU.

After linear warmup, the supplied learning-rate schedule decays with a cosine curve. Weight decay is applied to parameters with at least two dimensions, as configured by the provided trainer. No baseline hyperparameters were overridden. The run processed 10,240,000 target tokens in total. It used Python 3.12.15 and PyTorch 2.15.0 on an Apple M2 via MPS. Measured training wall time was 7.35 minutes.

| Model | Validation PPL | Test PPL | Parameters |
| --- | --- | --- | --- |
| Baseline (Problem 2) | 8.1726 | 8.0198 | 4,902,400 |

The best checkpoint was selected at step 5,000, with validation mean cross-entropy 2.100783; test mean cross-entropy was 2.081913. Validation PPL fell from 563.1898 before training to 8.1726 at the selected checkpoint. The same checkpoint was used for both evaluations.

Test PPL is slightly lower than validation PPL. Both splits therefore show similar prediction performance in this run, but the difference alone does not establish statistical significance. Only one training seed was used, and the model was not selected using test performance.

![Validation perplexity](training_curve.png)

Figure 1. Validation perplexity over all scheduled evaluations. The logarithmic vertical axis makes later changes visible alongside the large initial decrease.

The evaluator scores each target token after the first exactly once, using consecutive blocks of up to 128 tokens and resetting context at block boundaries. It sums token losses before dividing by the total number of targets, including the final partial block. Consequently, these PPL values describe this supplied evaluation protocol; they are not directly comparable with results using a different tokenizer or context procedure.

<!-- pagebreak -->

## Generated text and discussion

The following is the unedited output of sample.py, including the prompt. Generation used 128 new BPE tokens, temperature 0.8, top-k 40, and seed 2026 on the same MPS device.

> Once upon a time there was a boy named Timmy. Timmy loved to play outside and play with his friends. One day, Timmy asked if he could play in the park. Timmy wanted to play with his toys toy car, but Timmy asked to have a first. He thought about him that he was just wrong and bruilding his bad.
>
> Once upon a time, there was a little boy named Timmy. Timmy loved to play with his toys and One

The opening follows a recognizable children's-story pattern, introduces Timmy, and maintains the topic of playing with friends and toys for several sentences. Common phrases and the initial sentences are mostly grammatical. However, "his toys toy car" repeats a noun awkwardly, "asked to have a first" lacks a clear meaning, and "bruilding" is malformed. The continuation restarts with "Once upon a time" and introduces Timmy again instead of developing the existing event. Its final "and One" is unfinished at the token limit. This example shows that the baseline has learned frequent local story patterns, while consistent grammar and narrative progression remain unreliable.

One generated example does not establish reliable long-range coherence. The 128-token context limits accessible story history, and the fixed generation budget can end mid-story.

## Reproduction

Install requirements.txt in a Python 3.12 environment and run from the repository root. The fresh baseline_reproduction directory preserves the submitted checkpoint. The reported run used the defaults on MPS. Results can vary across devices or PyTorch versions.

```text
python -m unittest discover -s tests -v
python train.py --out runs/baseline_reproduction --device auto
python evaluate.py \
  --checkpoint runs/baseline_reproduction/best.pt --split val
python evaluate.py \
  --checkpoint runs/baseline_reproduction/best.pt --split test
python sample.py --checkpoint runs/baseline_reproduction/best.pt \
  --prompt "Once upon a time"
```

The submitted checkpoint is runs/baseline/best.pt. Measured metrics, validation history, generated output, and test results are retained under report/.

## References and tools

[1] CSED342. Assignment 8: Implementing a GPT Language Model. Course handout, assign8.pdf, Fall 2026. Source of the problem statements, attention equation, baseline, and evaluation requirements.

[2] CSED342-Postech. HW8 starter repository and README. https://github.com/CSED342-Postech/HW8. Supplied model scaffolding, data, tokenizer, training loop, tests, and evaluation procedure.

OpenAI Codex assisted with implementation, explanatory text, verification, and report preparation. All reported training and evaluation measurements were produced by executing the supplied scripts with the completed baseline. Matplotlib and ReportLab were used for the figure and PDF.
