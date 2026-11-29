"""
AgentRubric Dashboard — Generate self-contained HTML report.

Creates a single HTML file with embedded charts (no server needed).
Opens directly in any browser.
"""

import json
import os
import base64
import io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from agentrubric.paths import EVALUATION_DIR, FINAL_CHECKPOINT, REPORT_HTML


def safe_load_json(path: str) -> dict | None:
    """Safely load JSON file. Returns None if missing or parse error."""
    try:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return None


def fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def make_loss_chart(trainer_state_path: str) -> str | None:
    """Generate loss curve chart from trainer_state.json."""
    if not trainer_state_path or not os.path.exists(trainer_state_path):
        return None

    state = safe_load_json(trainer_state_path)
    if not state:
        return None

    try:
        from ..training.monitor import extract_metrics

        metrics = extract_metrics(state)
    except Exception:
        return None

    train_steps = metrics.get("train_steps", [])
    train_loss = metrics.get("train_loss", [])
    eval_steps = metrics.get("eval_steps", [])
    eval_loss = metrics.get("eval_loss", [])

    if not train_loss and not eval_loss:
        return None

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 4))

    if train_loss:
        ax.plot(
            train_steps,
            train_loss,
            color="#E05C3A",
            linewidth=2,
            marker="o",
            markersize=4,
            label="Train loss",
        )
    if eval_loss:
        ax.plot(
            eval_steps,
            eval_loss,
            color="#1D9E75",
            linewidth=2,
            linestyle="--",
            marker="s",
            markersize=5,
            label="Eval loss",
        )
        ax.axhline(
            y=eval_loss[-1],
            color="gray",
            linestyle=":",
            alpha=0.5,
            label=f"Final eval: {eval_loss[-1]:.4f}",
        )

    ax.set_title("Training and evaluation loss", fontsize=13)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    return fig_to_base64(fig)


def make_accuracy_chart(results: dict) -> str | None:
    """Bar chart of pairwise accuracy (with 95% CI) per split: model vs baselines."""
    splits = results.get("splits", {})
    if not splits:
        return None
    names = list(splits)
    series = [("reward_model", "reward model", "#E05C3A"),
              ("random_baseline", "random", "#999999"),
              ("prefer_longer_baseline", "prefer longer", "#534AB7")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.25
    for k, (key, label, color) in enumerate(series):
        xs = [i + (k - 1) * width for i in range(len(names))]
        acc = [splits[n][key]["accuracy"] for n in names]
        lo = [splits[n][key]["accuracy"] - splits[n][key]["ci95"][0] for n in names]
        hi = [splits[n][key]["ci95"][1] - splits[n][key]["accuracy"] for n in names]
        ax.bar(xs, acc, width, label=label, color=color, yerr=[lo, hi], capsize=3)
    ax.axhline(0.5, color="#444", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{n}\n({'in-dist' if splits[n]['in_distribution'] else 'OOD transfer'})" for n in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("pairwise accuracy")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig_to_base64(fig)


def _acc(m: dict) -> str:
    return f"{m['accuracy']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] (n={m['n']})"


def generate_report(
    checkpoint_dir: str | Path = FINAL_CHECKPOINT,
    results_dir: str | Path = EVALUATION_DIR,
    output_path: str | Path = REPORT_HTML,
) -> str:
    """Generate a self-contained HTML report from training + eval outputs."""
    checkpoint_dir, results_dir, output_path = Path(checkpoint_dir), Path(results_dir), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    trainer_state_path = checkpoint_dir / "trainer_state.json"
    loss_chart = make_loss_chart(str(trainer_state_path)) if trainer_state_path.exists() else None
    results = safe_load_json(str(results_dir / "eval_results.json")) or {}
    acc_chart = make_accuracy_chart(results)
    train_cfg = safe_load_json(str(checkpoint_dir / "training_config.json")) or {}
    train_cfg.pop("log_history", None)

    def chart_html(b64, title):
        if b64:
            return f'<img src="data:image/png;base64,{b64}" alt="{title}">'
        return f'<div class="unavailable">{title}: not available yet</div>'

    rows = []
    for name, sp in results.get("splits", {}).items():
        d = sp["model_minus_prefer_longer"]
        rows.append(
            f"<tr><td>{name}<br><small>{sp['label']}</small></td>"
            f"<td>{_acc(sp['reward_model'])}</td><td>{_acc(sp['random_baseline'])}</td>"
            f"<td>{_acc(sp['prefer_longer_baseline'])}</td>"
            f"<td>{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]</td></tr>"
        )
    table = (
        "<table><thead><tr><th>Eval set</th><th>Reward model</th><th>Random</th>"
        "<th>Prefer longer</th><th>Model − longer</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
        if rows else '<div class="unavailable">Run experiments/run_experiment.py first</div>'
    )
    mock_banner = (
        '<div class="mock">MOCK RUN: fake word-count scorer. Numbers are not results.</div>'
        if results.get("mock") else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>AgentRubric results</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 40px auto; padding: 0 24px; color: #1a1a1a; line-height: 1.5; }}
  h1 {{ font-size: 22px; font-weight: 500; border-bottom: 1px solid #e8e8e8; padding-bottom: 10px; }}
  h2 {{ font-size: 15px; font-weight: 500; margin-top: 2rem; }}
  img {{ width: 100%; border: 1px solid #f0f0f0; border-radius: 8px; }}
  .unavailable {{ border: 1px dashed #ddd; border-radius: 8px; padding: 20px; text-align: center; color: #999; font-size: 13px; }}
  .mock {{ background: #fff3cd; border: 1px solid #e0c36a; padding: 10px 14px; border-radius: 8px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #f0f0f0; padding: 8px; text-align: left; font-weight: 500; }}
  td {{ padding: 8px; border-top: 1px solid #eee; vertical-align: top; }}
  pre {{ background: #f5f5f5; border-radius: 8px; padding: 14px; font-size: 12px; overflow-x: auto; }}
</style></head><body>
<h1>AgentRubric: reward model evaluation</h1>
{mock_banner}
<p>Pairwise accuracy = fraction of held-out pairs where the reward model scores the chosen
completion above the rejected one (ties count ½). Brackets are bootstrap 95% CIs.
The benchmark is an out-of-distribution transfer test (response pairs, while the model was
trained on rubric pairs).</p>
<h2>Pairwise accuracy</h2>
{table}
{chart_html(acc_chart, "Accuracy chart")}
<h2>Training loss</h2>
{chart_html(loss_chart, "Loss curve")}
<h2>Training record</h2>
<pre>{json.dumps(train_cfg, indent=2) if train_cfg else "training_config.json not found"}</pre>
</body></html>"""
    output_path.write_text(html, encoding="utf-8")
    print(f"Report saved: {output_path}")
    return str(output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate AgentRubric HTML report")
    parser.add_argument("--checkpoint", default=str(FINAL_CHECKPOINT), help="Checkpoint dir")
    parser.add_argument("--results", default=str(EVALUATION_DIR), help="Evaluation results dir")
    parser.add_argument("--output", default=str(REPORT_HTML), help="Output HTML path")
    args = parser.parse_args()
    generate_report(args.checkpoint, args.results, args.output)
