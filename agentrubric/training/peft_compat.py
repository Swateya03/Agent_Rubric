"""
Work around an old torchao breaking PEFT's LoRA dispatch.

PEFT 0.19 checks for torchao while it wraps every Linear layer, and *raises* if
the installed torchao is older than 0.16, even though we never use torchao.
Kaggle's image ships torchao 0.10, so LoRA failed there before training began:

    ImportError: Found an incompatible version of torchao. Found version 0.10.0,
    but only versions above 0.16.0 are supported

When an incompatible torchao is installed, tell PEFT it is absent. Nothing else
changes: LoRA on a plain fp32 model never takes the torchao path.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging

logger = logging.getLogger(__name__)
TORCHAO_MIN = (0, 16)
_applied = False


def _version_tuple(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def ensure_peft_ignores_old_torchao() -> bool:
    """Patch PEFT's torchao check if an incompatible torchao is installed. Returns True if patched."""
    global _applied
    if _applied:
        return True
    if importlib.util.find_spec("torchao") is None:
        return False
    try:
        version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return False
    if _version_tuple(version) >= TORCHAO_MIN:
        return False

    import peft.import_utils
    import peft.tuners.lora.torchao as lora_torchao

    def _absent() -> bool:
        return False

    peft.import_utils.is_torchao_available = _absent
    lora_torchao.is_torchao_available = _absent
    _applied = True
    logger.warning("torchao %s is older than PEFT supports; telling PEFT it is absent (it is not used here)",
                   version)
    return True
