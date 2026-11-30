"""The Kaggle torchao 0.10 + PEFT 0.19 clash, simulated."""

import importlib.metadata
import importlib.util

import pytest

from agentrubric.training import peft_compat


@pytest.fixture
def fresh(monkeypatch):
    import peft.import_utils
    import peft.tuners.lora.torchao as lt

    monkeypatch.setattr(peft_compat, "_applied", False)
    monkeypatch.setattr(peft.import_utils, "is_torchao_available", peft.import_utils.is_torchao_available)
    monkeypatch.setattr(lt, "is_torchao_available", lt.is_torchao_available)
    return lt


def _fake_torchao(monkeypatch, version):
    real_find, real_ver = importlib.util.find_spec, importlib.metadata.version
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "torchao" else real_find(n, *a))
    monkeypatch.setattr(importlib.metadata, "version", lambda n: version if n == "torchao" else real_ver(n))


def test_old_torchao_is_hidden_from_peft(monkeypatch, fresh):
    _fake_torchao(monkeypatch, "0.10.0")
    with pytest.raises(ImportError, match="incompatible version of torchao"):
        fresh.is_torchao_available()          # what Kaggle hit
    assert peft_compat.ensure_peft_ignores_old_torchao() is True
    assert fresh.is_torchao_available() is False


def test_new_or_missing_torchao_is_left_alone(monkeypatch, fresh):
    _fake_torchao(monkeypatch, "0.16.1")
    assert peft_compat.ensure_peft_ignores_old_torchao() is False


def test_lora_wraps_a_model_with_old_torchao(monkeypatch, fresh):
    import torch
    from peft import LoraConfig, get_peft_model

    _fake_torchao(monkeypatch, "0.10.0")
    peft_compat.ensure_peft_ignores_old_torchao()

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)

        def forward(self, x):
            return self.q_proj(x)

    m = get_peft_model(Tiny(), LoraConfig(r=2, target_modules=["q_proj"]))
    assert m(torch.zeros(1, 4)).shape == (1, 4)
