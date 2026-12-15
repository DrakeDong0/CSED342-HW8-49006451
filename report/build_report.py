"""Build the HW8 report from the measured baseline results.

Run from the repository root with reportlab and matplotlib installed:
    python report/build_report.py
The model, data, training, and evaluation code are not modified by this script.
"""
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RUN = ROOT / "runs" / "baseline"
retained_path = REPORT / "metrics.json"
retained = json.loads(retained_path.read_text()) if retained_path.exists() else {}
def run_record(filename, key):
    path = RUN / filename
    return json.loads(path.read_text()) if path.exists() else retained[key]

summary = run_record("summary.json", "summary")
val = run_record("val_metrics.json", "validation")
test = run_record("test_metrics.json", "test")
if (RUN / "history.json").exists():
    history = json.loads((RUN / "history.json").read_text())
else:
    with (REPORT / "training_history.csv").open(newline="") as stream:
        history = [{"step": int(row["step"]), "nll": float(row["nll"]),
                    "perplexity": float(row["perplexity"])} for row in csv.DictReader(stream)]
sample = (REPORT / "generated.txt").read_text().strip()
assert summary["steps"] == 5000 and summary["batch_size"] == 16
assert val["checkpoint_step"] == test["checkpoint_step"] == summary["best_step"]
assert val["parameters"] == test["parameters"] == 4_902_400
assert abs(val["perplexity"] - summary["best_validation"]["perplexity"]) < 0.001

results = {"summary": summary, "validation": val, "test": test}
(REPORT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
with (REPORT / "training_history.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["step", "nll", "perplexity"], lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: row[key] for key in writer.fieldnames} for row in history)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.0, 2.7), layout="constrained")
ax.plot([row["step"] for row in history],
        [row["perplexity"] for row in history], color="#254765", linewidth=1.8)
ax.scatter([summary["best_step"]], [val["perplexity"]],
           color="#9b3c2b", s=28, zorder=3, label=f'Best checkpoint: step {summary["best_step"]:,}')
ax.set(xlabel="Training step", ylabel="Validation perplexity (log scale)", yscale="log")
ax.grid(axis="y", which="both", alpha=0.18)
ax.legend(frameon=False, loc="upper right")
fig.savefig(REPORT / "training_curve.png", dpi=220)
plt.close(fig)

# Each tuple becomes both an editable Markdown block and a PDF flowable.
blocks = []
def title(text): blocks.append(("title", text))
def h(text): blocks.append(("heading", text))
def p(text): blocks.append(("paragraph", text))
def equation(text): blocks.append(("equation", text))
def table(rows, widths): blocks.append(("table", (rows, widths)))
def code(text): blocks.append(("code", text))
def page(): blocks.append(("page", None))

title("Implementing a GPT Language Model")
p("CSED342 Assignment 8 | Student ID 49006451 | Problems 1 and 2")
p("This report explains the Transformer components, documents the five model implementations, "
  "and evaluates a baseline trained from scratch on the supplied TinyStories subset. The baseline "
  f"has {val['parameters']:,} parameters. After the required 5,000 steps, its selected checkpoint "
  f"achieves validation PPL {val['perplexity']:.4f} and test PPL {test['perplexity']:.4f}.")
h("Problem 1a  Self-attention")
p("For each input token representation x, learned linear projections form a Query q, a Key k, "
  "and a Value v. A Query describes the information that the current token seeks. Each Key "
  "describes what its token can be matched against, and its Value contains information that can "
  "be passed to other positions. Query and Key vectors determine relevance; Value vectors "
  "supply the content of the resulting representation.")
equation("Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V")
p("First, take the dot product of each Query with each Key. A row of QK^T contains one query's "
  "compatibility scores for the available keys. Divide by sqrt(d_k), where d_k is the Key "
  "dimension. This controls the growth of score magnitudes with vector dimension and helps "
  "avoid excessively concentrated softmax distributions. Apply softmax across the key positions "
  "in each row. The resulting nonnegative attention weights sum to one. Finally, multiply the "
  "weights by V to obtain a weighted sum of Value vectors for each query.")
p("For example, permitted scaled scores [2, 1, 0] give weights approximately [0.665, 0.245, "
  "0.090]. For Values [1, 0], [0, 1], and [1, 1], the output is approximately [0.755, 0.335]. "
  "The first Value contributes most because its Key has the highest compatibility with the Query.")
h("Problem 1b  Multiple heads and causal masking")
p("Different attention heads have separate learned projections and can represent different "
  "relationships or feature subspaces at the same time. For example, one head might emphasize "
  "nearby words while another relates a pronoun to an earlier character. Such roles are learned, "
  "rather than assigned to individual heads. Head outputs are concatenated and projected back "
  "to the embedding dimension. In this baseline, eight heads each use dimension 256 / 8 = 32.")
table([["Query token", "Tokens it may attend to"],
       ["I", "I"], ["like", "I, like"], ["cats", "I, like, cats"]], [105, 395])
p("The decoder predicts the following token using only the prefix available at generation time. "
  "Allowing future tokens during training would reveal information about the target that is "
  "unavailable during generation. The causal mask therefore permits the current position and "
  "all earlier positions. Disallowed scores become negative infinity before softmax, so their "
  "attention weights are zero. Masking before softmax also normalizes the permitted positions correctly.")

page()
h("Problem 1c  Positions and autoregressive generation")
p("Self-attention without positional information does not directly distinguish the order of "
  "the input representations: permuting them permutes its outputs. Word order changes meaning, "
  "as in 'the dog chased the cat' versus 'the cat chased the dog.' Positional embeddings give "
  "the model an explicit representation of each token's location. This baseline learns a "
  "256-dimensional vector for each of the 128 context positions and adds it to the token embedding.")
p("Generation begins by encoding a prompt using the supplied BPE tokenizer. The model combines "
  "token and position embeddings and processes them through six causal Transformer blocks. "
  "The final linear layer, also called unembedding, maps each 256-dimensional representation "
  "to 512 raw vocabulary scores, or logits. A softmax can turn these scores into next-token "
  "probabilities; logits themselves are used for training loss.")
p("To extend the prompt, generation uses the logits at the last context position. It either "
  "chooses the highest-scoring token or samples from the distribution, appends that token, "
  "and repeats with the updated prefix. Each appended token becomes input for the next "
  "prediction. Once the prefix exceeds 128 tokens, only its most recent 128 tokens are fed "
  "to the model, while the returned sequence retains the full prompt and continuation. "
  "The final token IDs are decoded back into text. The baseline shares the unembedding "
  "weight matrix with its token embedding matrix.")
h("Problem 2 Part A  Implementation")
p("Only the five designated BEGIN_YOUR_CODE / END_YOUR_CODE regions in model.py were changed. "
  "All supplied layers, architecture and training configuration, tokenizer, dataset, training "
  "loop, and evaluation scripts were retained. No pretrained weights, prebuilt attention "
  "functions, or Transformer modules were used.")
h("2a  Masked multi-head attention")
p("The provided code projects and reshapes Q, K, and V to [B, H, T, 32]. The implementation "
  "computes Q @ K.transpose(-2, -1), divides by sqrt(32), and replaces future scores with "
  "negative infinity using the sliced causal mask. Softmax is applied along the key dimension, "
  "followed by the supplied attention dropout. Multiplying these weights by V produces "
  "[B, H, T, 32]. The supplied code rejoins heads and applies the output projection and dropout.")
equation("A = softmax(mask(QK^T / sqrt(32)))\nhead_output = dropout(A) V")
h("2b  Transformer block")
p("The block uses the lecture's Add & Norm order: attention is added to its input, and "
  "LayerNorm is applied to that sum. The MLP then processes this normalized representation; "
  "its output is added back, followed by the second LayerNorm. Normalization thus occurs "
  "after each residual addition, as required by the baseline.")
equation("u = LayerNorm_1(x + Attention(x))\ny = LayerNorm_2(u + MLP(u))")

page()
h("2c  GPT forward pass")
p("Token embeddings have shape [B, T, 256], and position embeddings have shape [T, 256]. "
  "Adding them broadcasts positions across the batch. After embedding dropout, the combined "
  "representations pass through all six blocks. The final linear layer yields logits with "
  "shape [B, T, 512]. No softmax or additional normalization layer is inserted into this forward pass.")
h("2d  Next-token cross-entropy")
p("The provided data loader already aligns each input token with the following token. For "
  "example, input [12, 300, 87] is paired with targets [300, 87, 42]. The implementation "
  "does not shift targets again. The prepared logits and targets are flattened to [B*T, 512] "
  "and [B*T], then F.cross_entropy returns a scalar mean negative log-likelihood.")
equation("L = -(1 / N) sum_i log p(target_i | prefix_i)\nPPL = exp(L)")
p("Cross-entropy accepts raw logits and handles probability normalization internally. With "
  "uniform predictions across 512 tokens, the expected loss is ln(512), approximately 6.2383, "
  "and PPL is 512. Lower PPL means the model assigns higher geometric-mean probability to "
  "the correct next tokens under the same dataset, tokenizer, and evaluation procedure.")
h("2e  Text generation")
p("At each iteration, the model predicts from the cropped context and extracts logits at "
  "the last position. The supplied select_next_token helper implements greedy selection for "
  "temperature zero, or temperature-scaled sampling with optional top-k filtering otherwise. "
  "The selected token is concatenated to the full sequence. The surrounding supplied code "
  "disables gradients and dropout for generation and restores the model's original training "
  "mode afterward.")
h("Verification")
p("All eight provided unittest tests passed: attention shape and causal masking, the "
  "Transformer block, GPT forward shape and causality, next-token loss and its gradient, "
  "generation, batch target alignment, baseline parameter count and tied weights, and "
  "tokenizer round-trip behavior. The exact test output is retained in report/test_results.txt.")
p("Additional checks compared attention against an independent calculation that loops over "
  "individual queries and heads, and verified finite gradients through every parameter and "
  "a successful optimizer update on a small test model. Generation checks covered a prompt "
  "longer than its context, preservation of the full prompt, zero requested tokens, restoration "
  "of training mode, and repeatable sampling with an explicitly seeded CPU generator. All passed.")

page()
h("Problem 2 Part B  Training and evaluation")
p("The model was trained from scratch using the supplied TinyStories data and fixed "
  "512-token byte-level BPE tokenizer. The splits contain 3,457,246 training tokens, "
  "112,494 validation tokens, and 112,084 test tokens. Data and tokenizer integrity checks "
  "in the provided loader passed. Training updates used the training split; checkpoint "
  "selection used validation loss. The test split was evaluated after training.")
p("Training used batch size 16, 5,000 steps, and seed 2026. AdamW used betas (0.9, 0.95), "
  "peak learning rate 0.0003, and weight decay 0.1. Gradient clipping used maximum norm 1.0. "
  "Warmup lasted 50 steps, and the learning-rate floor was 10% of the peak. Validation "
  "was evaluated initially and every 100 steps with evaluation batch size 16. Model dropout was 0.1, "
  "and the supplied two-layer MLP used GELU.")
p("After linear warmup, the supplied learning-rate schedule decays with a cosine curve. "
  "Weight decay is applied to parameters with at least two dimensions, as configured by "
  "the provided trainer. No baseline hyperparameters were overridden. The run processed "
  f"{summary['tokens_seen']:,} target tokens in total. It used Python 3.12.15 and "
  f"PyTorch {summary['environment']['torch']} on an Apple M2 via MPS. "
  f"Measured training wall time was {summary['wall_seconds']/60:.2f} minutes.")
table([["Model", "Validation PPL", "Test PPL", "Parameters"],
       ["Baseline (Problem 2)", f"{val['perplexity']:.4f}", f"{test['perplexity']:.4f}", f"{val['parameters']:,}"]],
      [190, 110, 100, 100])
p(f"The best checkpoint was selected at step {summary['best_step']:,}, with validation "
  f"mean cross-entropy {val['nll']:.6f}; test mean cross-entropy was {test['nll']:.6f}. "
  f"Validation PPL fell from {history[0]['perplexity']:.4f} before training to "
  f"{val['perplexity']:.4f} at the selected checkpoint. The same checkpoint was used for both evaluations.")
p("Test PPL is slightly lower than validation PPL. Both splits therefore show similar prediction "
  "performance in this run, but the difference alone does not establish statistical significance. "
  "Only one training seed was used, and the model was not selected using test performance.")
blocks.append(("image", "training_curve.png"))
p("Figure 1. Validation perplexity over all scheduled evaluations. The logarithmic vertical "
  "axis makes later changes visible alongside the large initial decrease.")
p("The evaluator scores each target token after the first exactly once, using consecutive "
  "blocks of up to 128 tokens and resetting context at block boundaries. It sums token "
  "losses before dividing by the total number of targets, including the final partial block. "
  "Consequently, these PPL values describe this supplied evaluation protocol; they are not "
  "directly comparable with results using a different tokenizer or context procedure.")

page()
h("Generated text and discussion")
p("The following is the unedited output of sample.py, including the prompt. Generation used "
  "128 new BPE tokens, temperature 0.8, top-k 40, and seed 2026 on the same MPS device.")
blocks.append(("sample", sample))
# This short analysis is written after inspecting the actual generated text.
p((REPORT / "sample_discussion.txt").read_text().strip())
p("One generated example does not establish reliable long-range coherence. The 128-token "
  "context limits accessible story history, and the fixed generation budget can end mid-story.")
h("Reproduction")
p("Install requirements.txt in a Python 3.12 environment and run from the repository root. "
  "The fresh baseline_reproduction directory preserves the submitted checkpoint. The reported "
  "run used the defaults on MPS. Results can vary across devices or PyTorch versions.")
code('python -m unittest discover -s tests -v\n'
     'python train.py --out runs/baseline_reproduction --device auto\n'
     'python evaluate.py \\\n'
     '  --checkpoint runs/baseline_reproduction/best.pt --split val\n'
     'python evaluate.py \\\n'
     '  --checkpoint runs/baseline_reproduction/best.pt --split test\n'
     'python sample.py --checkpoint runs/baseline_reproduction/best.pt \\\n'
     '  --prompt "Once upon a time"')
p("The submitted checkpoint is runs/baseline/best.pt. Measured metrics, validation history, "
  "generated output, and test results are retained under report/.")
h("References and tools")
p("[1] CSED342. Assignment 8: Implementing a GPT Language Model. Course handout, assign8.pdf, "
  "Fall 2026. Source of the problem statements, attention equation, baseline, and evaluation requirements.")
p("[2] CSED342-Postech. HW8 starter repository and README. "
  "https://github.com/CSED342-Postech/HW8. Supplied model scaffolding, data, tokenizer, training loop, "
  "tests, and evaluation procedure.")
p("OpenAI Codex assisted with implementation, explanatory text, verification, and report preparation. "
  "All reported training and evaluation measurements were produced by executing the supplied "
  "scripts with the completed baseline. Matplotlib and ReportLab were used for the figure and PDF.")


# Markdown is an editable companion to the submitted PDF.
markdown = []
for kind, value in blocks:
    if kind == "title": markdown.append("# " + value)
    elif kind == "heading": markdown.append("## " + value)
    elif kind == "page": markdown.append("<!-- pagebreak -->")
    elif kind in ("code", "equation"): markdown.append("```text\n" + value + "\n```")
    elif kind == "sample": markdown.append("\n".join("> " + line if line else ">" for line in value.splitlines()))
    elif kind == "image": markdown.append("![Validation perplexity](" + value + ")")
    elif kind == "table":
        rows = value[0]
        markdown.append("\n".join(["| " + " | ".join(rows[0]) + " |",
                                  "| " + " | ".join(["---"] * len(rows[0])) + " |"] +
                                 ["| " + " | ".join(row) + " |" for row in rows[1:]]))
    else: markdown.append(value)
(REPORT / "report.md").write_text("\n\n".join(markdown) + "\n")

font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, filename in [("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                       ("DejaVu-Mono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
styles = {
    "title": ParagraphStyle("Title", fontName="DejaVu-Bold", fontSize=19, leading=23, spaceAfter=12),
    "heading": ParagraphStyle("Heading", fontName="DejaVu-Bold", fontSize=12, leading=16,
                              spaceBefore=11, spaceAfter=7, keepWithNext=True),
    "paragraph": ParagraphStyle("Body", fontName="DejaVu", fontSize=9.3, leading=13.6, spaceAfter=8),
    "sample": ParagraphStyle("Sample", fontName="DejaVu", fontSize=9.3, leading=13.6,
                             leftIndent=12, rightIndent=12, spaceAfter=12),
    "equation": ParagraphStyle("Equation", fontName="DejaVu-Mono", fontSize=9, leading=14,
                               alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    "code": ParagraphStyle("Code", fontName="DejaVu-Mono", fontSize=7.6, leading=11.5,
                           spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("Cell", fontName="DejaVu", fontSize=8.5, leading=12),
    "header": ParagraphStyle("HeaderCell", fontName="DejaVu-Bold", fontSize=8.5, leading=12),
}
story = []
for kind, value in blocks:
    if kind == "page": story.append(PageBreak())
    elif kind == "image":
        story.append(Image(str(REPORT / value), width=500, height=193))
    elif kind == "table":
        rows, widths = value
        cells = [[Paragraph(escape(cell), styles["header" if i == 0 else "cell"])
                  for cell in row] for i, row in enumerate(rows)]
        t = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9edf0")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9d9d9")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([Spacer(1, 3), t, Spacer(1, 11)])
    else:
        story.append(Paragraph(escape(value).replace("\n", "<br/>"), styles[kind]))

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(56, 28, "CSED342 HW8  |  49006451")
    canvas.drawRightString(556, 28, str(doc.page))
    canvas.restoreState()

doc = SimpleDocTemplate(str(REPORT / "final_report.pdf"), pagesize=(612, 792),
                        leftMargin=56, rightMargin=56, topMargin=42, bottomMargin=46,
                        title="CSED342 HW8 Implementing a GPT Language Model", author="49006451")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"Wrote {REPORT / 'final_report.pdf'}")
