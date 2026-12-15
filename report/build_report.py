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

bonus_path = REPORT / "experiments" / "best.json"
bonus = json.loads(bonus_path.read_text()) if bonus_path.exists() else None
if bonus:
    experiments = json.loads((REPORT / "experiments" / "results.json").read_text())
    fig, ax = plt.subplots(figsize=(7.0, 2.7), layout="constrained")
    ax.plot([row["step"] for row in history], [row["perplexity"] for row in history],
            label="Baseline", color="#777777", linewidth=1.5)
    for experiment, color in zip(experiments, ("#254765", "#9b3c2b", "#426c3b")):
        run_history = json.loads((REPORT / "experiments" / experiment["id"] / "history.json").read_text())
        ax.plot([row["step"] for row in run_history], [row["perplexity"] for row in run_history],
                label=experiment["label"], color=color, linewidth=1.5)
    ax.set(xlabel="Training step", ylabel="Validation perplexity (log scale)", yscale="log")
    ax.grid(axis="y", which="both", alpha=0.18)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(REPORT / "experiments" / "comparison.png", dpi=220)
    plt.close(fig)

# Each tuple becomes both an editable Markdown block and a PDF flowable.
blocks = []
def title(text): blocks.append(("title", text))
def h(text): blocks.append(("heading", text))
def p(text): blocks.append(("paragraph", text))
def link(label, url): blocks.append(("link", (label, url)))
def equation(text): blocks.append(("equation", text))
def table(rows, widths): blocks.append(("table", (rows, widths)))
def code(text): blocks.append(("code", text))
def page(): blocks.append(("page", None))

title("Assignment 8  GPT Language Model")
p("CSED342 | Student ID 49006451")
link("GitHub", "https://github.com/DrakeDong0/CSED342-HW8-49006451")
h("1a  Self-attention")
p("Query, Key, and Value are three learned projections of a token's representation. The Query "
  "is used to look for relevant information, the Key is used to decide how well another token "
  "matches that Query, and the Value is the information taken from that token.")
equation("Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V")
p("For each Query, the model takes its dot product with every Key. A larger dot product gives "
  "that token a higher score. These scores are divided by sqrt(d_k), where d_k is the Key "
  "dimension, so that increasing the vector size does not make the scores too large. "
  "Softmax is then applied across the Key positions to turn the scores into weights that sum "
  "to one. The output is the weighted sum of the Value vectors. A token with a larger weight "
  "contributes more of its Value to the result.")
p("For example, if two tokens receive weights 0.8 and 0.2, the attention output is "
  "0.8v_1 + 0.2v_2. The Query and Key determine these weights; the Values determine what "
  "information is combined.")
h("1b  Multi-head attention and masking")
p("A single attention head produces one set of attention weights at each position. Multiple "
  "heads let the model use several sets of weights, based on different learned projections. "
  "One head could focus on nearby words while another connects a pronoun to a name earlier "
  "in the sentence. The heads are not assigned these roles in advance. Their outputs are "
  "concatenated and passed through a linear projection. The baseline has eight heads, each "
  "with dimension 256 / 8 = 32.")
p("For the three tokens 'I', 'like', and 'cats', the allowed attention positions are:")
table([["Token", "Can attend to"], ["I", "I"], ["like", "I, like"],
       ["cats", "I, like, cats"]], [105, 395])
p("Future tokens must be masked because the model is predicting the next token from the "
  "prefix. For example, when predicting 'cats' after 'I like', it must not see 'cats' in the "
  "input at a later position. Otherwise, training would give it information that it will not "
  "have during generation. Setting future attention scores to negative infinity before "
  "softmax gives those positions zero weight.")

page()
h("1c  Positional encoding and generation")
p("Self-attention alone has no explicit representation of a token's position. Word order "
  "matters: 'the dog chased the cat' and 'the cat chased the dog' use the same words but "
  "mean different things. Positional embeddings supply this missing information. In the "
  "baseline, each position has a learned 256-dimensional vector that is added to the token embedding.")
p("To generate text, the prompt is first converted to token IDs. The model adds token and "
  "position embeddings, then passes them through the Transformer blocks. The final linear "
  "layer, or unembedding, converts each 256-dimensional output into 512 vocabulary scores. "
  "The scores at the last position are used to choose the next token, either by taking the "
  "largest score or by sampling from the softmax distribution. That token is appended to "
  "the prompt, and the process repeats. Once the sequence exceeds 128 tokens, only the "
  "last 128 are used as input for the next prediction.")
h("2A  Implementation")
p("I completed the five TODO regions in model.py and kept the supplied model and training settings.")
p("2a. I computed the attention scores as Q @ K.transpose(-2, -1), divided by the square "
  "root of the head dimension, and masked future positions before softmax. After attention "
  "dropout, multiplying the weights by V gives the output for each head. The supplied code "
  "handles splitting and joining the heads and the output projection.")
p("2b. The block applies attention, adds the residual, and then applies LayerNorm. It "
  "repeats the same order for the MLP, matching the Add & Norm arrangement in the assignment.")
equation("u = LayerNorm_1(x + Attention(x))\ny = LayerNorm_2(u + MLP(u))")
p("2c. The forward pass adds the token and position embeddings, applies dropout, and runs "
  "the result through all six blocks. The final linear layer returns logits of shape "
  "[B, T, 512]. There is no softmax in this step.")
p("2d. The data loader already supplies the next-token targets, so I used F.cross_entropy "
  "on the flattened logits and targets without shifting them again. This returns the mean "
  "negative log-likelihood over the batch.")
p("2e. Generation takes the logits from the last context position, calls the supplied "
  "select_next_token helper, and appends the chosen token to the full sequence. The "
  "surrounding code handles the context limit and switches the model to evaluation mode.")
p("All eight provided tests passed. Extra checks also passed for attention against a "
  "per-head calculation, finite gradients, and generation with a long prompt. The full "
  "test output is in report/test_results.txt.")

page()
h("2B  Training and results")
p("I trained the baseline from scratch on the provided TinyStories subset with the fixed "
  "512-token BPE tokenizer. The training, validation, and test splits contain 3,457,246, "
  "112,494, and 112,084 tokens respectively. The model has six blocks, embedding size "
  "256, eight attention heads, and context length 128.")
p("The run used the default batch size of 16, 5,000 steps, and seed 2026. AdamW used a "
  "peak learning rate of 0.0003, weight decay 0.1, and betas (0.9, 0.95). The learning "
  "rate warmed up for 50 steps and then followed the supplied cosine schedule. Dropout "
  "was 0.1 and the gradient clipping norm was 1.0. No settings were changed.")
p(f"Training ran on the Apple M2 GPU through MPS, using Python 3.12.15 and PyTorch "
  f"{summary['environment']['torch']}. It took {summary['wall_seconds']/60:.2f} minutes "
  f"and processed {summary['tokens_seen']:,} target tokens. Validation was evaluated "
  "before training and every 100 steps. The checkpoint with the lowest validation loss "
  "was used for both final evaluations.")
table([["Model", "Validation PPL", "Test PPL", "Parameters"],
       ["Baseline", f"{val['perplexity']:.4f}", f"{test['perplexity']:.4f}", f"{val['parameters']:,}"]],
      [170, 120, 100, 110])
p(f"The best checkpoint was at step {summary['best_step']:,}. Its validation cross-entropy "
  f"was {val['nll']:.6f}, and its test cross-entropy was {test['nll']:.6f}. Perplexity "
  "is exp(cross-entropy), so lower values mean the model assigned higher probabilities "
  "to the correct next tokens.")
blocks.append(("image", "training_curve.png"))
p("Figure 1. Validation perplexity during training, shown on a log scale.")
p(f"Validation PPL dropped quickly early in training, from {history[0]['perplexity']:.2f} "
  f"before training to {history[10]['perplexity']:.2f} at step 1,000. The later decrease "
  f"was slower, reaching {val['perplexity']:.4f} at step 5,000. Test PPL was slightly "
  "lower than validation PPL. The test split was evaluated after training and was not "
  "used to choose the checkpoint.")
p("The provided evaluator scores each token after the first once, using blocks of up to "
  "128 tokens and resetting the context between blocks. The reported PPL values use this procedure.")

if bonus:
    page()
    h("3  Further improvements")
    p("I tried three changes in sequence: pre-normalization, rotary positional embeddings, "
      "and a larger learning rate. Each run started from scratch and used the same dataset, "
      "tokenizer, context length 128, batch size 16, seed 2026, and 5,000 training steps. "
      "The required baseline and its checkpoint were kept unchanged.")
    h("Pre-normalization")
    p("The first experiment moves LayerNorm before attention and before the MLP, leaving "
      "the residual stream outside the normalization. A final LayerNorm is applied before "
      "the vocabulary projection. I chose this arrangement because Xiong et al. [3] "
      "describe better-behaved gradients at initialization with pre-normalization. I kept "
      "the original warmup and all optimizer settings to compare the architecture change.")
    equation("u = x + Attention(LayerNorm_1(x))\ny = u + MLP(LayerNorm_2(u))")
    h("Rotary positional embeddings")
    p("The second experiment replaces the learned position table with RoPE [4]. It rotates "
      "adjacent pairs of Query and Key features by a position-dependent angle before "
      "computing attention. Values are unchanged. For pair i at position t, the angle is "
      "t * 10000^(-2i/d), where d = 32. Relative distance then appears in the Query-Key "
      "dot product. I wanted to test whether this helped more than adding a separate "
      "embedding for each position. Removing the position table saves 32,768 parameters.")
    h("Learning rate")
    p("The third experiment uses the same pre-normalized RoPE model and doubles the peak "
      "learning rate from 0.0003 to 0.0006. The warmup, decay ratio, dropout, optimizer, "
      "and training budget are unchanged. This tests whether the model learns more within "
      "the fixed 5,000 steps when the learning-rate schedule is scaled up.")
    rows = [["Method", "Validation PPL", "Parameters"],
            ["Baseline", f"{val['perplexity']:.4f}", f"{val['parameters']:,}"]]
    rows.extend([[row["label"], f"{row['validation']['perplexity']:.4f}",
                  f"{row['validation']['parameters']:,}"] for row in experiments])
    table(rows, [265, 125, 110])
    p("All variants stay below 5M parameters. All 14 tests passed, including checks for "
      "causal attention, the identity residual path, gradients, rotary values, and "
      "invariance of rotary dot products to a common position shift.")

    page()
    h("3  Results and comparison")
    blocks.append(("image", "experiments/comparison.png"))
    p("Figure 2. Validation PPL for the baseline and the three optional experiments.")
    p((REPORT / "experiments" / "discussion.txt").read_text().strip())
    p(f"The selected model is {bonus['label']}, with validation PPL "
      f"{bonus['validation']['perplexity']:.4f} and test PPL {bonus['test']['perplexity']:.4f}. "
      "Selection used validation PPL only; the optional test evaluation was run after "
      "all three experiments finished. These are single-seed comparisons, so small "
      "differences may depend on initialization or training noise.")
    h("Sample from the selected model")
    p("The prompt and sampling settings are the same as for the baseline: 'Once upon a "
      "time', 128 new tokens, temperature 0.8, top-k 40, and seed 2026.")
    blocks.append(("sample", (REPORT / "experiments" / "best_generated.txt").read_text().strip()))
    p((REPORT / "experiments" / "sample_discussion.txt").read_text().strip())
    p("Reproduction commands, checkpoint paths, and full configurations are listed in "
      "report/experiments/README.md. The same directory contains the logs and metrics.")

page()
h("Baseline generated text")
p("Prompt: 'Once upon a time'. The sample below uses 128 new tokens, temperature 0.8, "
  "top-k 40, and seed 2026. It is copied directly from sample.py.")
blocks.append(("sample", sample))
p((REPORT / "sample_discussion.txt").read_text().strip())
h("Commands")
p("The following commands reproduce the run. A new output directory is used because "
  "runs/baseline/best.pt already contains the submitted checkpoint. The original run "
  "used --device auto, which selected MPS on this machine.")
code('python -m unittest discover -s tests -v\n'
     'python train.py --out runs/baseline_reproduction --device auto\n'
     'python evaluate.py \\\n'
     '  --checkpoint runs/baseline_reproduction/best.pt --split val\n'
     'python evaluate.py \\\n'
     '  --checkpoint runs/baseline_reproduction/best.pt --split test\n'
     'python sample.py --checkpoint runs/baseline_reproduction/best.pt \\\n'
     '  --prompt "Once upon a time"')
h("References")
p("[1] CSED342, Assignment 8: Implementing a GPT Language Model, Fall 2026. "
  "Course handout included as assign8.pdf.")
p("[2] CSED342-Postech, HW8 starter code and README. "
  "https://github.com/CSED342-Postech/HW8.")
if bonus:
    p("[3] R. Xiong et al., On Layer Normalization in the Transformer Architecture, ICML 2020. "
      "https://proceedings.mlr.press/v119/xiong20b.html.")
    p("[4] J. Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding, 2021. "
      "https://arxiv.org/abs/2104.09864.")


# Markdown is an editable companion to the submitted PDF.
markdown = []
for kind, value in blocks:
    if kind == "title": markdown.append("# " + value)
    elif kind == "heading": markdown.append("## " + value)
    elif kind == "page": markdown.append("<!-- pagebreak -->")
    elif kind in ("code", "equation"): markdown.append("```text\n" + value + "\n```")
    elif kind == "sample": markdown.append("\n".join("> " + line if line else ">" for line in value.splitlines()))
    elif kind == "image": markdown.append("![Validation perplexity](" + value + ")")
    elif kind == "link":
        label, url = value
        markdown.append(f"{label}: [{url}]({url})")
    elif kind == "table":
        rows = value[0]
        markdown.append("\n".join(["| " + " | ".join(rows[0]) + " |",
                                  "| " + " | ".join(["---"] * len(rows[0])) + " |"] +
                                 ["| " + " | ".join(row) + " |" for row in rows[1:]]))
    else: markdown.append(value)
(REPORT / "report.md").write_text("\n\n".join(markdown) + "\n")

font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, filename in [("DejaVu", "DejaVuSerif.ttf"), ("DejaVu-Bold", "DejaVuSerif-Bold.ttf"),
                       ("DejaVu-Mono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
styles = {
    "title": ParagraphStyle("Title", fontName="DejaVu-Bold", fontSize=18, leading=22, spaceAfter=12),
    "heading": ParagraphStyle("Heading", fontName="DejaVu-Bold", fontSize=12, leading=16,
                              spaceBefore=10, spaceAfter=6, keepWithNext=True),
    "paragraph": ParagraphStyle("Body", fontName="DejaVu", fontSize=10, leading=14, spaceAfter=7),
    "sample": ParagraphStyle("Sample", fontName="DejaVu", fontSize=10, leading=14,
                             leftIndent=12, rightIndent=12, spaceAfter=12),
    "equation": ParagraphStyle("Equation", fontName="DejaVu-Mono", fontSize=9, leading=14,
                               alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    "code": ParagraphStyle("Code", fontName="DejaVu-Mono", fontSize=7.6, leading=11.5,
                           spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("Cell", fontName="DejaVu", fontSize=9, leading=12),
    "header": ParagraphStyle("HeaderCell", fontName="DejaVu-Bold", fontSize=9, leading=12),
}
story = []
for kind, value in blocks:
    if kind == "page": story.append(PageBreak())
    elif kind == "image":
        story.append(Image(str(REPORT / value), width=500, height=193))
    elif kind == "link":
        label, url = value
        story.append(Paragraph(
            f'{escape(label)}: <link href="{escape(url, quote=True)}">{escape(url)}</link>',
            styles["paragraph"]))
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

doc = SimpleDocTemplate(str(REPORT / "final_report.pdf"), pagesize=(612, 792),
                        leftMargin=56, rightMargin=56, topMargin=42, bottomMargin=46,
                        title="CSED342 HW8 Implementing a GPT Language Model", author="49006451")
doc.build(story)
print(f"Wrote {REPORT / 'final_report.pdf'}")
