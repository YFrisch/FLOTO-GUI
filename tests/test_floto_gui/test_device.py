import pytest
import torch

from floto_gui.device import (
    CudaOutOfMemoryError,
    DeviceConfigurationError,
    handle_cuda_out_of_memory,
    select_application_device,
)


def test_auto_selects_cuda_when_available(monkeypatch):
    monkeypatch.delenv("FLOTO_GUI_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert select_application_device({}) == torch.device("cuda")


def test_config_can_force_cpu_when_cuda_is_available(monkeypatch):
    monkeypatch.delenv("FLOTO_GUI_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert select_application_device({"device": "cpu"}) == torch.device("cpu")


def test_environment_cpu_override_takes_precedence(monkeypatch):
    monkeypatch.setenv("FLOTO_GUI_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert select_application_device({"device": "cuda"}) == torch.device("cpu")


def test_invalid_device_policy_is_rejected(monkeypatch):
    monkeypatch.setenv("FLOTO_GUI_DEVICE", "gpu")

    with pytest.raises(DeviceConfigurationError, match="expected auto, cpu, or cuda"):
        select_application_device({})


def test_cuda_oom_has_actionable_cpu_fallback(monkeypatch):
    empty_cache_calls = []
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: empty_cache_calls.append(True)
    )

    with (
        pytest.raises(CudaOutOfMemoryError, match="FLOTO_GUI_DEVICE=cpu"),
        handle_cuda_out_of_memory("cuda", "running a test operation"),
    ):
        raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")

    assert empty_cache_calls == [True]


def test_non_cuda_runtime_errors_are_not_rewritten():
    with (
        pytest.raises(RuntimeError, match="unrelated"),
        handle_cuda_out_of_memory("cuda", "running a test operation"),
    ):
        raise RuntimeError("unrelated failure")
