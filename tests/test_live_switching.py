"""CPU tensor checks for version switching; never load a diffusion model."""
import threading
from types import SimpleNamespace, ModuleType
import sys

import pytest

from verifiable_unlearning.live_inference import LiveInference, file_hash


def test_switch_resets_original_weights_and_preserves_artist_prompt(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image
    engine = LiveInference.__new__(LiveInference)
    engine.lock = threading.RLock()
    engine.artists = {"monet": "Claude Monet"}
    engine.adapter_hash = "a"*64
    engine.projections = {"projection": torch.tensor([[2.0]])}
    engine.originals = {"projection": torch.tensor([[2.0]])}
    calls = []
    def pipeline(**kwargs):
        calls.append((engine.projections["projection"].item(), kwargs["prompt"]))
        return SimpleNamespace(images=[Image.new("RGB", (8, 8))])
    engine.pipe = pipeline
    generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda **kwargs: generator(device="cpu"))
    module = ModuleType("safetensors.torch")
    module.load_file = lambda path: {"projection": torch.tensor([[3.0]])}
    monkeypatch.setitem(sys.modules, "safetensors.torch", module)
    artifact = tmp_path / "delta"
    artifact.write_bytes(b"test fixture")
    candidate = {"id": "candidate", "delta_path": str(artifact), "delta_sha256": file_hash(artifact), "adapter_sha256": engine.adapter_hash, "revoked": ["monet"]}
    original = {"id": "original", "revoked": []}
    for version in [original, candidate, candidate, original]:
        engine.generate(version, "monet", "a tree", 42, 4, .55)
    assert [value for value, _ in calls] == [2, 5, 5, 2]
    assert len({prompt for _, prompt in calls}) == 1
    assert "Claude Monet" in calls[-1][1]


def test_bad_second_tensor_never_partially_changes_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    engine = LiveInference.__new__(LiveInference)
    engine.lock = threading.RLock()
    engine.artists = {"monet": "Claude Monet"}
    engine.adapter_hash = "a" * 64
    engine.projections = {"a": torch.tensor([[7.0]]), "b": torch.tensor([[8.0]])}
    engine.originals = {key: torch.tensor([[2.0]]) for key in engine.projections}
    module = ModuleType("safetensors.torch")
    module.load_file = lambda path: {"a": torch.tensor([[3.0]]), "b": torch.tensor([[float('nan')]])}
    monkeypatch.setitem(sys.modules, "safetensors.torch", module)
    artifact = tmp_path / "delta"
    artifact.write_bytes(b"invalid test fixture")
    candidate = {"id": "candidate", "delta_path": str(artifact), "delta_sha256": file_hash(artifact), "adapter_sha256": engine.adapter_hash, "revoked": ["monet"]}
    with pytest.raises(ValueError, match="Invalid delta tensor"):
        engine.generate(candidate, "monet", "a tree", 42, 4, .55)
    assert [tensor.item() for tensor in engine.projections.values()] == [7.0, 8.0]
