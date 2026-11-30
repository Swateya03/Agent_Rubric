"""Reward-model training. Importing this package applies the PEFT/torchao fix (see peft_compat)."""

from agentrubric.training.peft_compat import ensure_peft_ignores_old_torchao

ensure_peft_ignores_old_torchao()
