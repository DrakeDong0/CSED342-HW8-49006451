# Assignment 8  GPT Language Model

CSED342 | Student ID 49006451

GitHub: [https://github.com/DrakeDong0/CSED342-HW8-49006451](https://github.com/DrakeDong0/CSED342-HW8-49006451)

## 1a  Self-attention

Query, Key, and Value are three learned projections of a token's representation. The Query is used to look for relevant information, the Key is used to decide how well another token matches that Query, and the Value is the information taken from that token.

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
```

For each Query, the model takes its dot product with every Key. A larger dot product gives that token a higher score. These scores are divided by sqrt(d_k), where d_k is the Key dimension, so that increasing the vector size does not make the scores too large. Softmax is then applied across the Key positions to turn the scores into weights that sum to one. The output is the weighted sum of the Value vectors. A token with a larger weight contributes more of its Value to the result.

For example, if two tokens receive weights 0.8 and 0.2, the attention output is 0.8v_1 + 0.2v_2. The Query and Key determine these weights; the Values determine what information is combined.

## 1b  Multi-head attention and masking

A single attention head produces one set of attention weights at each position. Multiple heads let the model use several sets of weights, based on different learned projections. One head could focus on nearby words while another connects a pronoun to a name earlier in the sentence. The heads are not assigned these roles in advance. Their outputs are concatenated and passed through a linear projection. The baseline has eight heads, each with dimension 256 / 8 = 32.

For the three tokens 'I', 'like', and 'cats', the allowed attention positions are:

| Token | Can attend to |
| --- | --- |
| I | I |
| like | I, like |
| cats | I, like, cats |

Future tokens must be masked because the model is predicting the next token from the prefix. For example, when predicting 'cats' after 'I like', it must not see 'cats' in the input at a later position. Otherwise, training would give it information that it will not have during generation. Setting future attention scores to negative infinity before softmax gives those positions zero weight.

<!-- pagebreak -->

## 1c  Positional encoding and generation

Self-attention alone has no explicit representation of a token's position. Word order matters: 'the dog chased the cat' and 'the cat chased the dog' use the same words but mean different things. Positional embeddings supply this missing information. In the baseline, each position has a learned 256-dimensional vector that is added to the token embedding.

To generate text, the prompt is first converted to token IDs. The model adds token and position embeddings, then passes them through the Transformer blocks. The final linear layer, or unembedding, converts each 256-dimensional output into 512 vocabulary scores. The scores at the last position are used to choose the next token, either by taking the largest score or by sampling from the softmax distribution. That token is appended to the prompt, and the process repeats. Once the sequence exceeds 128 tokens, only the last 128 are used as input for the next prediction.

## 2A  Implementation

I completed the five TODO regions in model.py and kept the supplied model and training settings.

2a. I computed the attention scores as Q @ K.transpose(-2, -1), divided by the square root of the head dimension, and masked future positions before softmax. After attention dropout, multiplying the weights by V gives the output for each head. The supplied code handles splitting and joining the heads and the output projection.

2b. The block applies attention, adds the residual, and then applies LayerNorm. It repeats the same order for the MLP, matching the Add & Norm arrangement in the assignment.

```text
u = LayerNorm_1(x + Attention(x))
y = LayerNorm_2(u + MLP(u))
```

2c. The forward pass adds the token and position embeddings, applies dropout, and runs the result through all six blocks. The final linear layer returns logits of shape [B, T, 512]. There is no softmax in this step.

2d. The data loader already supplies the next-token targets, so I used F.cross_entropy on the flattened logits and targets without shifting them again. This returns the mean negative log-likelihood over the batch.

2e. Generation takes the logits from the last context position, calls the supplied select_next_token helper, and appends the chosen token to the full sequence. The surrounding code handles the context limit and switches the model to evaluation mode.

All eight provided tests passed. Extra checks also passed for attention against a per-head calculation, finite gradients, and generation with a long prompt. The full test output is in report/test_results.txt.

<!-- pagebreak -->

## 2B  Training and results

I trained the baseline from scratch on the provided TinyStories subset with the fixed 512-token BPE tokenizer. The training, validation, and test splits contain 3,457,246, 112,494, and 112,084 tokens respectively. The model has six blocks, embedding size 256, eight attention heads, and context length 128.

The run used the default batch size of 16, 5,000 steps, and seed 2026. AdamW used a peak learning rate of 0.0003, weight decay 0.1, and betas (0.9, 0.95). The learning rate warmed up for 50 steps and then followed the supplied cosine schedule. Dropout was 0.1 and the gradient clipping norm was 1.0. No settings were changed.

Training ran on the Apple M2 GPU through MPS, using Python 3.12.15 and PyTorch 2.15.0. It took 7.35 minutes and processed 10,240,000 target tokens. Validation was evaluated before training and every 100 steps. The checkpoint with the lowest validation loss was used for both final evaluations.

| Model | Validation PPL | Test PPL | Parameters |
| --- | --- | --- | --- |
| Baseline | 8.1726 | 8.0198 | 4,902,400 |

The best checkpoint was at step 5,000. Its validation cross-entropy was 2.100783, and its test cross-entropy was 2.081913. Perplexity is exp(cross-entropy), so lower values mean the model assigned higher probabilities to the correct next tokens.

![Validation perplexity](training_curve.png)

Figure 1. Validation perplexity during training, shown on a log scale.

Validation PPL dropped quickly early in training, from 563.19 before training to 16.76 at step 1,000. The later decrease was slower, reaching 8.1726 at step 5,000. Test PPL was slightly lower than validation PPL. The test split was evaluated after training and was not used to choose the checkpoint.

The provided evaluator scores each token after the first once, using blocks of up to 128 tokens and resetting the context between blocks. The reported PPL values use this procedure.

<!-- pagebreak -->

## 3  Further improvements

I tried three changes in sequence: pre-normalization, rotary positional embeddings, and a larger learning rate. Each run started from scratch and used the same dataset, tokenizer, context length 128, batch size 16, seed 2026, and 5,000 training steps. The required baseline and its checkpoint were kept unchanged.

## Pre-normalization

The first experiment moves LayerNorm before attention and before the MLP, leaving the residual stream outside the normalization. A final LayerNorm is applied before the vocabulary projection. I chose this arrangement because Xiong et al. [3] describe better-behaved gradients at initialization with pre-normalization. I kept the original warmup and all optimizer settings to compare the architecture change.

```text
u = x + Attention(LayerNorm_1(x))
y = u + MLP(LayerNorm_2(u))
```

## Rotary positional embeddings

The second experiment replaces the learned position table with RoPE [4]. It rotates adjacent pairs of Query and Key features by a position-dependent angle before computing attention. Values are unchanged. For pair i at position t, the angle is t * 10000^(-2i/d), where d = 32. Relative distance then appears in the Query-Key dot product. I wanted to test whether this helped more than adding a separate embedding for each position. Removing the position table saves 32,768 parameters.

## Learning rate

The third experiment uses the same pre-normalized RoPE model and doubles the peak learning rate from 0.0003 to 0.0006. The warmup, decay ratio, dropout, optimizer, and training budget are unchanged. This tests whether the model learns more within the fixed 5,000 steps when the learning-rate schedule is scaled up.

| Method | Validation PPL | Parameters |
| --- | --- | --- |
| Baseline | 8.1726 | 4,902,400 |
| Pre-LN | 6.8652 | 4,902,912 |
| Pre-LN + RoPE | 6.0927 | 4,870,144 |
| Pre-LN + RoPE, LR 0.0006 | 5.5166 | 4,870,144 |

All variants stay below 5M parameters. All 14 tests passed, including checks for causal attention, the identity residual path, gradients, rotary values, and invariance of rotary dot products to a common position shift.

<!-- pagebreak -->

## 3  Results and comparison

![Validation perplexity](experiments/comparison.png)

Figure 2. Validation PPL for the baseline and the three optional experiments.

Each change lowered validation PPL in these runs. Pre-normalization reduced it from 8.1726 to 6.8652. Replacing the learned position table with RoPE brought it down to 6.0927 while using fewer parameters. Doubling the learning rate reduced it further to 5.5166, a 32.5% reduction from the baseline. The higher-rate rotary model also learned faster early on: at step 1,000 its PPL was 9.30, compared with 10.71 for the standard-rate rotary model. All three runs used the same number of steps and training tokens.

The selected model is Pre-LN + RoPE, LR 0.0006, with validation PPL 5.5166 and test PPL 5.4616. Selection used validation PPL only; the optional test evaluation was run after all three experiments finished. These are single-seed comparisons, so small differences may depend on initialization or training noise.

## Sample from the selected model

The prompt and sampling settings are the same as for the baseline: 'Once upon a time', 128 new tokens, temperature 0.8, top-k 40, and seed 2026.

> Once upon a time there was a boy. They were two friends, Jack and Jack. They liked to play all day long. One day, Jill was walking around his house when he saw a big lake. She asked Mommy what it did. Jack thought about how quarrel it would happen it.
>
> Her mommy said, "Let's go look yummy our toys in a big surprise!"
>
> Mommy rep

The lower PPL did not solve the story problems. "Jack and Jack" repeats the name, and the story switches between a boy, Jill, and Mommy without clear connections. "how quarrel it would happen it" is ungrammatical. Unlike the baseline sample, this one does not restart with "Once upon a time", but it still lacks a clear plot. It ends at "Mommy rep" when it reaches the token limit. This example gives little evidence of better story coherence despite the improvement in next-token prediction.

Reproduction commands, checkpoint paths, and full configurations are listed in report/experiments/README.md. The same directory contains the logs and metrics.

<!-- pagebreak -->

## Baseline generated text

Prompt: 'Once upon a time'. The sample below uses 128 new tokens, temperature 0.8, top-k 40, and seed 2026. It is copied directly from sample.py.

> Once upon a time there was a boy named Timmy. Timmy loved to play outside and play with his friends. One day, Timmy asked if he could play in the park. Timmy wanted to play with his toys toy car, but Timmy asked to have a first. He thought about him that he was just wrong and bruilding his bad.
>
> Once upon a time, there was a little boy named Timmy. Timmy loved to play with his toys and One

The first few sentences read like a children's story: they introduce Timmy and describe him playing outside. After that, the writing becomes harder to follow. "His toys toy car" repeats a word, "asked to have a first" does not make sense, and "bruilding" is misspelled. The model then starts the story again with "Once upon a time" instead of continuing what Timmy was doing. It seems to have learned common story openings and short phrases better than how to develop a story. The output also ends at "and One" because it reaches the 128-token generation limit.

## Commands

The following commands reproduce the run. A new output directory is used because runs/baseline/best.pt already contains the submitted checkpoint. The original run used --device auto, which selected MPS on this machine.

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

## References

[1] CSED342, Assignment 8: Implementing a GPT Language Model, Fall 2026. Course handout included as assign8.pdf.

[2] CSED342-Postech, HW8 starter code and README. https://github.com/CSED342-Postech/HW8.

[3] R. Xiong et al., On Layer Normalization in the Transformer Architecture, ICML 2020. https://proceedings.mlr.press/v119/xiong20b.html.

[4] J. Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding, 2021. https://arxiv.org/abs/2104.09864.
