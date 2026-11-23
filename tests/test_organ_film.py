"""A-2 organ FiLM: zero init == baseline, bounds, unknown / inactive organs, dropout, L2, shuffle control."""
import json

import pytest
import torch

from ocelot.models.build import build_model
from ocelot.models.organ_film import (ORGANS, UNKNOWN, OrganFiLM, apply_organ_dropout, organ_ids,
                                      shuffled_organ_map)
from ocelot.utils import load_config, resolve


def _cfgs():
    base = load_config(resolve("configs/cell_r50bt.yaml"), ["model.backbone=imagenet_r50"])
    film = load_config(resolve("configs/cell_r50bt_film.yaml"), ["model.backbone=imagenet_r50"])
    return base, film


def test_config_inherits_and_enables_film():
    base, film = _cfgs()
    assert film["model"]["organ_film"]["enabled"] is True
    assert base["model"].get("organ_film") is None
    assert film["loss"] == base["loss"] and film["train"] == base["train"] and film["data"] == base["data"]


def test_zero_init_film_model_equals_baseline():
    torch.manual_seed(0)
    base_cfg, film_cfg = _cfgs()
    base = build_model(base_cfg, pretrained=False).eval()
    film = build_model(film_cfg, pretrained=False).eval()
    res = film.load_state_dict(base.state_dict(), strict=False)
    assert res.unexpected_keys == [] and all(k.startswith("organ_film.") for k in res.missing_keys)
    x = torch.randn(2, 3, 128, 128)
    organ = torch.tensor([ORGANS.index("kidney"), UNKNOWN])
    with torch.no_grad():
        assert torch.equal(base(x), film(x, organ=organ))


def test_film_requires_organ_and_baseline_rejects_it():
    base_cfg, film_cfg = _cfgs()
    x = torch.randn(1, 3, 64, 64)
    with pytest.raises(ValueError):
        build_model(film_cfg, pretrained=False).eval()(x)
    with pytest.raises(ValueError):
        build_model(base_cfg, pretrained=False).eval()(x, organ=torch.tensor([0]))


def test_scale_bounded_by_eps_and_unknown_uses_shared():
    m = OrganFiLM(8, eps=0.1)
    with torch.no_grad():
        m.g.fill_(0.5)
        m.delta_g[ORGANS.index("stomach")].fill_(100.0)
        m.delta_b[ORGANS.index("stomach")].fill_(3.0)
    s, t = m.scale_shift(torch.tensor([ORGANS.index("stomach"), UNKNOWN, ORGANS.index("kidney")]))
    assert (s <= 1.1 + 1e-6).all() and (s >= 0.9 - 1e-6).all()
    assert torch.allclose(s[1], s[2]) and torch.allclose(t[1], t[2])  # unknown == organ with zero delta
    assert torch.allclose(s[1], torch.full((8,), 1 + 0.1 * torch.tanh(torch.tensor(0.5)).item()))
    assert torch.allclose(t[0], torch.full((8,), 0.3))  # shift is not bounded unless shift_tanh


def test_inactive_organs_use_shared_values_and_skip_l2():
    m = OrganFiLM(4, eps=0.2, organs=["kidney"])
    with torch.no_grad():
        m.delta_g.fill_(1.0)
    s, _ = m.scale_shift(torch.tensor([ORGANS.index("kidney"), ORGANS.index("bladder")]))
    assert not torch.allclose(s[0], s[1]) and torch.allclose(s[1], torch.ones(4))
    assert m.l2_penalty().item() == pytest.approx(0.5)  # mean over kidney's 4 + 4 entries: (4 * 1 + 4 * 0) / 8
    with pytest.raises(ValueError):
        OrganFiLM(4, organs=["liver"])


def test_gradients_reach_only_present_organs():
    m = OrganFiLM(4, eps=0.1)
    f = torch.randn(2, 4, 3, 3)
    out = m(f, torch.tensor([ORGANS.index("prostate"), UNKNOWN]))
    (out * torch.randn_like(out)).sum().backward()
    g = m.delta_g.grad.abs().sum(1)
    assert g[ORGANS.index("prostate")] > 0 and g.sum() == g[ORGANS.index("prostate")]
    assert m.g.grad.abs().sum() > 0


def test_organ_ids_dropout_and_shuffle(tmp_path):
    metas = [{"id": "001", "organ": "kidney"}, {"id": "002", "organ": "stomach"}, {"id": "003", "organ": "liver"}]
    ids = organ_ids(metas)
    assert ids.tolist() == [ORGANS.index("kidney"), ORGANS.index("stomach"), UNKNOWN]
    torch.manual_seed(0)
    assert (apply_organ_dropout(ids.repeat(1000), 1.0) == UNKNOWN).all()
    assert torch.equal(apply_organ_dropout(ids, 0.0), ids)
    pairs = {f"{i:03d}": {"organ": ORGANS[i % 6], "subset": "train" if i < 30 else ("val" if i < 40 else "test")}
             for i in range(45)}
    (tmp_path / "metadata.json").write_text(json.dumps({"sample_pairs": pairs}))
    a, b = shuffled_organ_map(tmp_path, 0), shuffled_organ_map(tmp_path, 0)
    assert a == b and len(a) == 40 and "041" not in a  # deterministic, test split excluded
    assert sorted(a.values()) == sorted(pairs[k]["organ"] for k in a)  # label counts preserved
    assert organ_ids([{"id": "001", "organ": "kidney"}], shuffle_map=a).item() == ORGANS.index(a["001"])
