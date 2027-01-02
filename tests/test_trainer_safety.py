"""Shared regression checks for optimizer updates and reproducible adapter runs."""

import json
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from blood_bench import dory_train, nemotron_train
from blood_bench.dory_torch import DoryTorchModel
from blood_bench.nemotron_hooks import TinyNemotronMamba2Model


class Tokenizer:
    def encode(self, text):
        return [ord(c) % 128 for c in text[:3]]


def test_dory_snapshot_projects_only_the_final_token_per_chunk(tmp_path):
    model = DoryTorchModel.tiny(seed=7)
    lengths = []
    with model.norm_f.register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1])):
        dory_train.capture_s0_snapshot(
            model, Tokenizer(), skill_text="A short guide", out_path=tmp_path / "snapshot.safetensors",
            passes=1, chunk_size=2,
        )
    assert lengths == [1, 1]


@pytest.fixture(params=["dory", "nemotron"])
def trainer(request, tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({
        "id": f"row-{i}", "split": "train", "target_completion": str(i),
        "student_messages": [{"role": "user", "content": f"Return {i}"}],
    }) + "\n" for i in range(8)))
    options = dict(arm="d", out_path=tmp_path / "trained.safetensors", distill_path=data,
                   epochs=2, loss="ce", max_records=1, lora_rank=2)
    if request.param == "dory":
        cfg = dory_train.DoryTrainConfig(**options, passes=1, grad_checkpoint=False)
        return dory_train.train_dory_adapter, DoryTorchModel.tiny(seed=7), cfg
    cfg = nemotron_train.NemotronTrainConfig(**options)
    return nemotron_train.train_nemotron_adapter, TinyNemotronMamba2Model.create(seed=7), cfg


@pytest.mark.parametrize("arm", ["s0", "d"])
@pytest.mark.parametrize("clip,bad", [(1.0, float("nan")), (0.0, float("inf"))])
def test_nonfinite_gradients_stop_before_update(trainer, monkeypatch, arm, clip, bad):
    train, model, cfg = trainer
    step = torch.optim.AdamW.step
    updates = []

    def poison_next_gradient(optimizer, *args, **kwargs):
        # Let the first-step state checks succeed. Break the second backward.
        assert not updates, "optimizer received a non-finite gradient"
        result = step(optimizer, *args, **kwargs)
        param = optimizer.param_groups[0]["params"][-1]
        param.register_hook(lambda grad: torch.full_like(grad, bad))
        updates.append(1)
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", poison_next_gradient)
    with pytest.raises(ValueError, match="Non-finite gradient"):
        train(model, Tokenizer(), replace(cfg, arm=arm, max_grad_norm=clip))
    assert len(updates) == 1
    assert not cfg.out_path.exists()
    assert not cfg.out_path.with_suffix(".meta.json").exists()


@pytest.mark.parametrize("key", ["p15", "lora.layers.1.mixer.up_proj.lora_B"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1e100])
def test_invalid_f32_weights_never_overwrite_a_checkpoint(tmp_path, key, bad):
    path = tmp_path / "adapter.safetensors"
    path.write_bytes(b"previous checkpoint")
    tensors = {"first": torch.zeros(1), key: torch.tensor([bad], dtype=torch.float64)}
    with pytest.raises(ValueError, match="Non-finite checkpoint tensor") as error:
        dory_train.save_safetensors_f32(path, tensors)
    assert key in str(error.value)
    assert path.read_bytes() == b"previous checkpoint"


def test_per_run_shuffles_and_training_sidecar(trainer, tmp_path, monkeypatch):
    train, model, cfg = trainer
    settings = dict(kl_temp=1.3, ce_weight=0.2, top_k=13, grad_accum=3, warmup_ratio=0.2,
                    weight_decay=0.01, max_grad_norm=0.8, max_seq_len=24, max_records=7)
    cfg = replace(cfg, **settings)
    randperm = torch.randperm
    shuffles = []

    def record(*args, **kwargs):
        perm = randperm(*args, **kwargs)
        shuffles.append(tuple(perm.tolist()))
        return perm

    monkeypatch.setattr(torch, "randperm", record)
    train(model, Tokenizer(), replace(cfg, seed=421))
    direct = json.loads(cfg.out_path.with_suffix(".meta.json").read_text())
    assert direct["model_dir"] is None

    # Run the actual loader entry point with only the external weights/tokenizer stubbed.
    if isinstance(model, DoryTorchModel):
        monkeypatch.setattr(dory_train, "DoryTokenizer", Mock(return_value=Tokenizer()))
        monkeypatch.setattr(DoryTorchModel, "from_folder", Mock(return_value=model))
        load = dory_train.load_and_train_dory
    else:
        hf = Mock()
        hf.AutoTokenizer.from_pretrained.return_value = Tokenizer()
        hf.AutoModelForCausalLM.from_pretrained.return_value = model
        monkeypatch.setitem(sys.modules, "transformers", hf)
        load = nemotron_train.load_and_train_nemotron
    load(tmp_path, replace(cfg, seed=422), device="cpu")
    loaded = json.loads(cfg.out_path.with_suffix(".meta.json").read_text())
    assert loaded["model_dir"] == str(tmp_path)
    for meta in (direct, loaded):
        assert {k: meta[k] for k in settings} == settings

    assert len(shuffles) == 4
    assert set(shuffles[:2]).isdisjoint(shuffles[2:])
    for seed, observed in [(421, shuffles[:2]), (422, shuffles[2:])]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        assert observed == [tuple(randperm(7, generator=generator).tolist()) for _ in range(2)]
