# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

Complete this table after training the baseline model (Problem 2). Include the same table in your report.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1726 | 8.0198 | 4,902,400 |

Problems 1 and 2 are complete. All eight provided tests passed. The baseline was trained from scratch for the full 5,000 steps with batch size 16 and the unchanged supplied settings. Validation selected the checkpoint at step 5,000. This run used Python 3.12.15, PyTorch 2.15.0, and the Apple M2 GPU through MPS; training wall time was 440.85 seconds. Problem 3 is also complete; its separate experiment results are listed below.

Measured results and supporting artifacts: [metrics](report/metrics.json), [validation history](report/training_history.csv), [generated example](report/generated.txt), and [test output](report/test_results.txt). The [editable report](report/report.md) covers the written answers, implementation, results, and generation discussion.

**Report:** [Final report PDF](report/final_report.pdf), covering Problems 1, 2, and 3.

**Best checkpoint:** [best.pt](runs/baseline/best.pt)

**Best optional checkpoint:** [rotary_lr/best.pt](runs/rotary_lr/best.pt), selected by validation PPL. Validation PPL is **5.5166**, test PPL is **5.4616**, and the model has **4,870,144 parameters**.

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

Open the [course repository](https://github.com/CSED342-Postech/HW8), click **Use this template**, and create your own public repository named `CSED342-HW8-STUDENT_ID`. Replace `STUDENT_ID` with your student ID and `YOUR_USERNAME` with your GitHub username in the following commands:

```bash
git clone https://github.com/YOUR_USERNAME/CSED342-HW8-STUDENT_ID.git
cd CSED342-HW8-STUDENT_ID
```

Run the remaining commands from your repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed. Do not change the data or tokenizer.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. This specifies the CUDA 11.8 environment. Request a GPU through the cluster before training. 

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

Tests may fail before all the related TODOs are implemented. Commit your implementation as you work.

## 3. Train, evaluate, and generate (Problem 2 Part B)

```bash
python train.py --out runs/baseline --device auto
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

`--device auto` selects an available CUDA, MPS, or CPU device. Use `--device cuda:0` for a specific GPU. Default training uses batch size 16, 5,000 steps, and the provided model and training settings.

The commands above record the completed baseline run. The submitted checkpoint can be evaluated and sampled directly. To train again after cloning, use a fresh output directory because `runs/baseline/` already contains the submitted checkpoint:

```bash
python train.py --out runs/baseline_reproduction --device auto
python evaluate.py --checkpoint runs/baseline_reproduction/best.pt --split val
python evaluate.py --checkpoint runs/baseline_reproduction/best.pt --split test
python sample.py --checkpoint runs/baseline_reproduction/best.pt --prompt "Once upon a time"
```

To rebuild the report from the retained run outputs, install the optional report tools with `python -m pip install -r report/requirements.txt`, then run `python report/build_report.py`. These tools are not needed to run the model. The submitted PDF and editable report are already included. A copy of the run summary and evaluation results is retained in `report/metrics.json`, and the report builder also accepts the retained validation history in `report/training_history.csv`.

Training saves `best.pt`, `last.pt`, and `summary.json` in the output directory. The best checkpoint is selected using the validation loss. Evaluation saves `val_metrics.json` or `test_metrics.json` next to the checkpoint. The sample command prints generated text. Record your full-run results in the table above and include a generated example and a short discussion in your report. Use the provided settings for Problem 2. A separate experiment log is not required.

## 4. Further improvements (Problem 3 — optional, up to 20 points)

Explore ways to improve model performance. You may try different model architectures or training methods, including ideas from the lecture (e.g., activation functions, positional encoding, attention heads, learning rate, or dropout). You may focus on one idea or try several; there is no required method or minimum number of experiments. Problems 1 and 2 alone are worth 100 points.

For Problem 3, use `model_refined.py` to implement your improved model and `model_refined_config.py` to change model settings. You may reuse, modify, or replace your implementations from `model.py` and add new functions or classes. Use `GPTConfig` from `model_refined_config.py`. For training changes, use a custom training configuration (`--config`) or command-line arguments such as `--lr`.

Keep your completed Problem 2 implementation in `model.py` unchanged so that you can compare it with your improved model.

```bash
python train.py --module model_refined --out runs/refinement --device auto
python evaluate.py --module model_refined --checkpoint runs/refinement/best.pt --split val
```

Keep the optional model within 5M parameters and use the same dataset and evaluation procedure, including the fixed BPE tokenizer with vocabulary size 512 and context length 128. If you attempt Problem 3, briefly explain each method you tried, why you chose it, and what the results show. Compare measured validation PPL and parameter counts with the baseline model (Problem 2), and cite any resources used. Optional results do not replace the required result table.

Three controlled experiments were completed. Each trained from scratch for 5,000 steps using batch size 16, seed 2026, the supplied dataset and tokenizer, and context length 128. The required baseline code and checkpoint are unchanged. All 14 tests passed, including six checks for the optional architecture.

| Method | Validation PPL ↓ | Parameters | Checkpoint |
| :--- | ---: | ---: | :--- |
| Baseline (Problem 2) | 8.1726 | 4,902,400 | [baseline](runs/baseline/best.pt) |
| Pre-LN | 6.8652 | 4,902,912 | [prenorm](runs/prenorm/best.pt) |
| Pre-LN + RoPE | 6.0927 | 4,870,144 | [rotary](runs/rotary/best.pt) |
| Pre-LN + RoPE, peak LR 0.0006 | **5.5166** | 4,870,144 | [rotary_lr](runs/rotary_lr/best.pt) |

Pre-normalization moves LayerNorm inside each residual branch and adds a final LayerNorm. RoPE replaces the learned position table with rotations of Query and Key vectors. The last experiment changes only the learning-rate schedule's scale, doubling the peak from 0.0003 to 0.0006. These changes reduced validation PPL by **32.5%** overall. The optional model was selected using validation PPL only, then evaluated once on the test split, giving test PPL **5.4616**. The generated example still has problems with grammar and character consistency, which are discussed in the report.

The ideas follow Xiong et al., [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html), and Su et al., [RoFormer](https://arxiv.org/abs/2104.09864). Implementations and experiment results have separate commits.

Full configurations, logs, validation histories, and reproduction commands are in [the experiment notes](report/experiments/README.md). The [results](report/experiments/results.json), [selected model's metrics](report/experiments/best.json), [generated text](report/experiments/best_generated.txt), and [optional test output](report/experiments/test_results.txt) are retained alongside them.

Reproduce the experiments in fresh directories, preserving the submitted checkpoints:

```bash
python run_bonus.py --out-root runs/bonus_reproduction --artifacts report/experiments_reproduction
```

Evaluate and sample the submitted winning checkpoint directly:

```bash
python evaluate.py --checkpoint runs/rotary_lr/best.pt --split val
python evaluate.py --checkpoint runs/rotary_lr/best.pt --split test
python sample.py --checkpoint runs/rotary_lr/best.pt --prompt "Once upon a time"
```

**Evaluation:** Up to 20 additional points will be awarded based on a qualitative assessment of your work, considering the improvement in validation PPL, the variety and depth of the methods attempted, the quality of implementation, and the explanation and analysis of results. A lower PPL alone does not guarantee full credit. Meaningful attempts that do not improve PPL will also be considered.

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
