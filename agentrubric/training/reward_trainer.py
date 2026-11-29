"""
Phase 4 reward model training (LoRA, fp32) with TRL RewardTrainer.

What actually runs: Qwen2-1.5B with a scalar sequence-classification head,
LoRA adapters (r=8, alpha=16) on q/k/v/o projections, weights in float32.
There is NO 4-bit quantization (ModelConfig.load_in_4bit is not used), so this
is LoRA, not QLoRA.

Safety checks added in fix/paths-and-eval (see docs/AUDIT.md):
  * Splits must come from the current preference export (split_manifest.json);
    stale splits are refused.
  * Every pair is tokenized up front. TRL silently DROPS pairs longer than
    max_length; here any over-long pair is an error unless --allow-truncation-drop.
    (The legacy run lost 28 of 31 training pairs and all 8 eval pairs this way.)
  * training_config.json records what really happened: steps run, pairs used,
    quantization "none", seed, device, etc.
"""

# Fix Windows TRL encoding issue before any TRL imports
import pathlib
_original_read_text = pathlib.Path.read_text
def _patched_read_text(self, encoding=None, errors=None, newline=None):
    if encoding is None:
        encoding = 'utf-8'
    return _original_read_text(self, encoding=encoding, errors=errors, newline=newline)
pathlib.Path.read_text = _patched_read_text

import os
import json
import torch
from dataclasses import dataclass, field
from pathlib import Path
from datasets import Dataset
from trl import RewardTrainer, RewardConfig
from .model_loader import load_base_model, apply_lora
from .lora_config import ModelConfig, get_lora_config
from agentrubric.paths import DATA_DIR, CHECKPOINTS_DIR, PREFERENCE_PAIRS_JSONL, TRAINING_LOGS_DIR
from agentrubric.logger import get_logger
logger = get_logger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for reward model training."""

    output_dir: str = field(default_factory=lambda: str(CHECKPOINTS_DIR))

    # Batch settings — CRITICAL for 4GB VRAM
    per_device_train_batch_size: int = 1  # batch=1 is mandatory for 4GB VRAM
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    # effective batch size = 1 * 8 = 8
    # increase to 16 on Colab T4 for faster convergence

    # Training duration
    num_train_epochs: int = 3
    max_steps: int = -1  # -1 = use num_train_epochs; set to 50 for quick test

    # Learning rate
    learning_rate: float = 2e-5
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1

    # Memory optimizations for 4GB VRAM
    gradient_checkpointing: bool = True
    # trades compute for memory — essential for 4GB
    fp16: bool = False
    # mixed precision disabled due to Windows bfloat16 issues
    bf16: bool = False
    optim: str = "adamw_torch"
    # Use standard AdamW (8-bit requires GPU which may not be available)

    # Logging + saving
    logging_steps: int = 5
    eval_steps: int = 20
    save_steps: int = 20
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    eval_strategy: str = "steps"
    save_strategy: str = "steps"

    # Sequence length (tokens of prompt + rubric + EOS). Legacy value 512 made
    # TRL drop 90% of pairs. Longest legacy pair was 1687 tokens.
    max_length: int = 2048
    allow_truncation_drop: bool = False

    # Reproducibility
    seed: int = 42

    # Quick test mode
    quick_test: bool = False
    # If True, sets max_steps=10 and disables most logging


def build_reward_config(train_cfg: TrainingConfig) -> RewardConfig:
    """Build RewardConfig from TrainingConfig.

    Args:
        train_cfg: TrainingConfig instance

    Returns:
        RewardConfig for TRL RewardTrainer
    """
    if train_cfg.quick_test:
        max_steps = 10
        logging_steps = 1
        eval_steps = 5
    else:
        max_steps = train_cfg.max_steps
        logging_steps = train_cfg.logging_steps
        eval_steps = train_cfg.eval_steps

    return RewardConfig(
        output_dir=train_cfg.output_dir,
        per_device_train_batch_size=train_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=train_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=train_cfg.gradient_accumulation_steps,
        num_train_epochs=train_cfg.num_train_epochs,
        max_steps=max_steps,
        learning_rate=train_cfg.learning_rate,
        lr_scheduler_type=train_cfg.lr_scheduler_type,
        warmup_steps=train_cfg.warmup_ratio,  # transformers 5.x: a float in [0,1) is a ratio
        gradient_checkpointing=train_cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=train_cfg.fp16,
        bf16=train_cfg.bf16,
        optim=train_cfg.optim,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_strategy=train_cfg.save_strategy,
        save_steps=train_cfg.save_steps,
        save_total_limit=train_cfg.save_total_limit,
        load_best_model_at_end=False,
        max_length=train_cfg.max_length,
        seed=train_cfg.seed,
        report_to="none",  # no W&B or MLflow
        remove_unused_columns=False,
    )


REQUIRED_KEYS = ("prompt", "chosen", "rejected")


def load_jsonl(path) -> list[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def check_splits_fresh(data_path, source_path=PREFERENCE_PAIRS_JSONL) -> dict:
    """Refuse to train on splits that don't match the current export.

    Raises:
        RuntimeError: manifest missing, split files edited after splitting, or
            the preference export changed since the splits were made.
    Returns:
        The manifest dict.
    """
    from .dataset_prep import file_sha256

    data_path = Path(data_path)
    manifest_path = data_path / "split_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(
            f"{manifest_path} not found. Make splits with "
            "`python -m agentrubric.training.dataset_prep` (it writes the manifest)."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split in ("train", "eval"):
        actual = file_sha256(data_path / f"{split}.jsonl")
        if actual != manifest.get(f"{split}_sha256"):
            raise RuntimeError(f"{split}.jsonl changed after it was split (sha mismatch). Re-run dataset_prep.")
    src = Path(manifest["source_path"]) if manifest.get("source_path") else None
    if src is not None and Path(source_path).resolve() == src.resolve() and src.exists():
        if file_sha256(src) != manifest.get("source_sha256"):
            raise RuntimeError(
                f"Stale splits: {src} changed after the splits were made. Re-run dataset_prep."
            )
    return manifest


def check_lengths(rows: list[dict], tokenizer, max_length: int, split: str) -> dict:
    """Tokenize every pair exactly as TRL will (prompt + completion + EOS).

    Returns stats; the caller decides whether over-long pairs are fatal.
    """
    eos = tokenizer.eos_token or ""
    lens = []
    for r in rows:
        lc = len(tokenizer(r["prompt"] + r["chosen"] + eos)["input_ids"])
        lr = len(tokenizer(r["prompt"] + r["rejected"] + eos)["input_ids"])
        lens.append(max(lc, lr))
    too_long = sum(1 for n in lens if n > max_length)
    return {
        "split": split,
        "n": len(rows),
        "n_over_max_length": too_long,
        "max_tokens": max(lens) if lens else 0,
        "max_length": max_length,
    }


def train(
    data_path: str | Path = DATA_DIR,
    model_cfg: ModelConfig = None,
    train_cfg: TrainingConfig = None,
) -> str:
    """Train reward model using TRL RewardTrainer.

    Args:
        data_path: Folder containing train.jsonl, eval.jsonl, split_manifest.json
        model_cfg: ModelConfig instance
        train_cfg: TrainingConfig instance

    Returns:
        Path to final checkpoint directory
    """
    import transformers
    import trl
    import peft

    model_cfg = model_cfg or ModelConfig()
    train_cfg = train_cfg or TrainingConfig()
    data_path = Path(data_path)

    logger.info("=" * 70)
    logger.info("AgentRubric — Phase 4 reward model training (LoRA, fp32)")
    logger.info("=" * 70)
    logger.info("Model     : %s", model_cfg.model_name)
    logger.info("Output dir: %s", train_cfg.output_dir)
    logger.info("Device    : %s", "cuda" if torch.cuda.is_available() else "cpu (slow)")

    # Step 1: Load + validate dataset
    logger.info("Step 1/4: Loading dataset from %s ...", data_path)
    train_jsonl = data_path / "train.jsonl"
    eval_jsonl = data_path / "eval.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(
            f"train.jsonl not found at {train_jsonl}. "
            "Run: python -m agentrubric.training.dataset_prep first."
        )
    manifest = check_splits_fresh(data_path)

    # Keep only the columns TRL needs (sample_id is for traceability only).
    train_rows = [{k: r[k] for k in REQUIRED_KEYS} for r in load_jsonl(train_jsonl)]
    eval_rows = [{k: r[k] for k in REQUIRED_KEYS} for r in load_jsonl(eval_jsonl)]
    if not train_rows:
        raise RuntimeError("train.jsonl is empty")

    # Step 2: Load model + tokenizer, then check lengths BEFORE TRL filters anything
    logger.info("Step 2/4: Loading model and applying LoRA...")
    model, tokenizer = load_base_model(model_cfg)
    length_stats = [
        check_lengths(train_rows, tokenizer, train_cfg.max_length, "train"),
        check_lengths(eval_rows, tokenizer, train_cfg.max_length, "eval"),
    ]
    for st in length_stats:
        logger.info("  %s: %d pairs, longest %d tokens, %d over max_length=%d",
                    st["split"], st["n"], st["max_tokens"], st["n_over_max_length"], st["max_length"])
    n_over = sum(st["n_over_max_length"] for st in length_stats)
    if n_over and not train_cfg.allow_truncation_drop:
        raise RuntimeError(
            f"{n_over} pairs exceed max_length={train_cfg.max_length} and TRL would silently drop "
            "them. Raise --max-length, or pass --allow-truncation-drop to accept the loss."
        )
    model = apply_lora(model, model_cfg)

    train_dataset = Dataset.from_list(train_rows)
    eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None

    # Step 3: Build trainer
    logger.info("Step 3/4: Configuring trainer...")
    reward_config = build_reward_config(train_cfg)
    os.makedirs(train_cfg.output_dir, exist_ok=True)
    trainer = RewardTrainer(
        model=model,
        args=reward_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    n_train_used = len(trainer.train_dataset)
    n_eval_used = len(trainer.eval_dataset) if trainer.eval_dataset is not None else 0
    logger.info("  Pairs after TRL preprocessing: train %d/%d, eval %d/%d",
                n_train_used, len(train_rows), n_eval_used, len(eval_rows))

    # Step 4: Train
    logger.info("Step 4/4: Training...")
    train_output = trainer.train()

    final_dir = os.path.join(train_cfg.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    trainer.state.save_to_json(os.path.join(final_dir, "trainer_state.json"))
    logger.info("Final model saved to: %s", final_dir)

    lora = get_lora_config(model_cfg)
    record = {
        "base_model": model_cfg.model_name,
        "quantization": "none",
        "dtype": "float32",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "lora": {
            "r": lora.r,
            "alpha": lora.lora_alpha,
            "dropout": lora.lora_dropout,
            "target_modules": sorted(lora.target_modules),
        },
        "optimizer": train_cfg.optim,
        "learning_rate": train_cfg.learning_rate,
        "lr_scheduler": train_cfg.lr_scheduler_type,
        "warmup_ratio": train_cfg.warmup_ratio,
        "per_device_batch_size": train_cfg.per_device_train_batch_size,
        "gradient_accumulation": train_cfg.gradient_accumulation_steps,
        "epochs_requested": train_cfg.num_train_epochs,
        "max_steps_requested": reward_config.max_steps,
        "steps_run": trainer.state.global_step,
        "epochs_run": trainer.state.epoch,
        "max_length": train_cfg.max_length,
        "pairs": {
            "train_in_file": len(train_rows),
            "eval_in_file": len(eval_rows),
            "train_used": n_train_used,
            "eval_used": n_eval_used,
        },
        "length_stats": length_stats,
        "train_loss": getattr(train_output, "training_loss", None),
        "train_runtime_s": (getattr(train_output, "metrics", None) or {}).get("train_runtime"),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": train_cfg.seed,
        "quick_test": train_cfg.quick_test,
        "split_manifest": {
            "source_sha256": manifest.get("source_sha256"),
            "train_sha256": manifest.get("train_sha256"),
            "eval_sha256": manifest.get("eval_sha256"),
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
        },
        "log_history": trainer.state.log_history,
    }
    config_path = os.path.join(final_dir, "training_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)
    logger.info("Training record saved to: %s", config_path)
    return final_dir


if __name__ == "__main__":
    import argparse
    from agentrubric.logger import add_file_handler, configure_log_level

    parser = argparse.ArgumentParser(description="Train the AgentRubric reward model (LoRA, fp32)")
    parser.add_argument("--data", default=str(DATA_DIR), help="Folder with train.jsonl, eval.jsonl, split_manifest.json")
    parser.add_argument("--output", default=None, help="Override checkpoint directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max-length", type=int, default=2048, help="Max tokens per (prompt + rubric)")
    parser.add_argument("--allow-truncation-drop", action="store_true",
                        help="Allow TRL to drop pairs longer than --max-length (recorded in training_config.json)")
    parser.add_argument("--quick-test", action="store_true", help="Run 10 steps only (plumbing check, not a result)")
    parser.add_argument("--model", default=None, help="Override MODEL_NAME env var")
    args = parser.parse_args()

    configure_log_level()
    add_file_handler(TRAINING_LOGS_DIR / "training.log")

    model_cfg = ModelConfig()
    if args.model:
        model_cfg.model_name = args.model

    train_cfg = TrainingConfig(
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        quick_test=args.quick_test,
        max_length=args.max_length,
        allow_truncation_drop=args.allow_truncation_drop,
    )
    if args.output:
        train_cfg.output_dir = args.output

    final_dir = train(data_path=args.data, model_cfg=model_cfg, train_cfg=train_cfg)
    print(f"\nDone. Checkpoint at: {final_dir}")
