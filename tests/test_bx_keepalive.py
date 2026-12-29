"""2.25: keep-alive is paid to every eligible registration, including those with small positive main pay."""
import pytest

from sn50 import bx

NOW = 1_800_000_000.0 - (1_800_000_000.0 % bx.BLOCK_S) + 20 * 86400
B = NOW - bx.BLOCK_S


def build(rows):
    """rows: key -> (credit, debt, ramp fraction, presence or None)."""
    regs, credits, pres = {}, {}, {}
    for i, (k, (credit, debt, ramp, presence)) in enumerate(rows.items()):
        key = (k, i)
        regs[key] = bx.Registration(key, i, NOW - bx.RAMP_S * ramp, d0=debt)
        if credit is not None:
            credits[key] = credit
        if presence is not None:
            pres[key] = presence
    return regs, {B: credits}, pres


def run(rows, legacy=False):
    regs, credits, pres = build(rows)
    w, det, _ = bx.bx_weights(regs, credits, NOW, presence=None if legacy else pres)
    return ({k[0]: x for k, x in w.items()}, {k[0]: x for k, x in det.items()})


@pytest.mark.parametrize("extra", [0, 150])
def test_small_positive_credit_does_not_drop_below_keepalive(extra):
    values = []
    for credit in [0.5, 1.0, 1.000461, 1.01, 2.0]:
        rows = {"top": (20.0, 0.0, 1.0, 1.0), "zero": (0.2, 1.0, 1.0, 1.0),
                "miner": (credit, 1.0, 1.0, 1.0)}
        rows.update({f"q{i}": (-0.2, 0.0, 1.0, 1.0) for i in range(extra)})
        w, det = run(rows)
        n = 3 + extra
        ka = min(bx.DUST / n, bx.KEEPALIVE_MAX)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)
        assert w["zero"] == pytest.approx(ka)
        assert w["miner"] >= w["zero"] - 1e-15
        assert det["miner"]["keepalive"] == "trail"
        assert n * ka <= bx.DUST + 1e-15
        values.append(w["miner"])
    assert values[2] > values[1] >= values[0] - 1e-15
    assert values[4] > values[3] > values[2]


def test_exact_additive_allocation_and_tags():
    rows = {
        "top": (3.0, 0.0, 1.0, 1.0),
        "small": (1.000461, 1.0, 1.0, 1.0),
        "debt": (0.2, 1.0, 0.5, 0.0),
        "answer": (-0.2, 0.0, 1.0, bx.KEEPALIVE_PRESENCE),
        "partial": (-0.2, 0.0, 1.0, 0.89),
        "absent": (None, 0.0, 1.0, 1.0),
        "new": (4.0, 0.0, 0.0, 1.0),
        "new2": (-0.2, 0.0, 0.0, 1.0),
    }
    w, det = run(rows)
    ka = bx.KEEPALIVE_MAX
    p = {"top": 3.0, "small": 0.000461}
    tags = {"top": "trail", "small": "trail", "debt": "trail", "answer": "answered"}
    for k in rows:
        expected = (1 - 4 * ka) * p.get(k, 0.0) / sum(p.values()) + (ka if k in tags else 0.0)
        assert w[k] == pytest.approx(expected, abs=1e-15)
        assert det[k]["keepalive"] == tags.get(k)
        assert det[k]["w"] == w[k]
    assert sum(w.values()) == pytest.approx(1.0)

    w25, det25 = run(rows, legacy=True)
    assert w25["answer"] == 0.0 and "keepalive" not in det25["answer"]
    assert w25["small"] == pytest.approx((1 - 3 * ka) * p["small"] / sum(p.values()) + ka)
    assert sum(w25.values()) == pytest.approx(1.0)


def test_empty_and_unpaid_pots():
    assert bx.bx_weights({}, {}, NOW, presence={}) == ({}, {}, None)
    w, det = run({"a": (-0.1, 0.0, 1.0, 1.0), "b": (0.2, 1.0, 1.0, 0.0), "c": (1.0, 0.0, 0.0, 1.0)})
    assert all(x == 0.0 for x in w.values())
    assert all(d["keepalive"] is None for d in det.values())


def test_no_eligible_keys_falls_back_to_pure_main_pay(monkeypatch):
    # Normally p > 0 implies eligibility (debt <= 0). Guard the defensive normalization branch anyway.
    regs, credits, pres = build({"a": (0.0, 0.0, 1.0, 0.0), "b": (0.0, 0.0, 1.0, 0.0)})
    monkeypatch.setattr(bx, "debt_at", lambda regs_, *args, **kw: 3.0 if regs_.uid == 0 else 1.0)
    w, det, _ = bx.bx_weights(regs, credits, NOW, presence=pres)
    assert list(w.values()) == pytest.approx([0.75, 0.25])
    assert all(d["keepalive"] is None for d in det.values())


@pytest.mark.parametrize("n", [1, 99, 100, 101, 256])
def test_budget_and_normalization_boundaries(n):
    rows = {f"k{i}": (float(i + 1), 0.0, 1.0, 1.0) for i in range(n)}
    regs, credits, pres = build(rows)
    credits_by_pot = {"1h": credits, "24h_crypto": {}, "24h_eq": credits}
    w, dets, _, info = bx.pooled_weights(regs, credits_by_pot, NOW, 28.4,
                                         presence={p: pres for p in bx.POTS})
    ka = min(bx.DUST / n, bx.KEEPALIVE_MAX)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)
    assert info["sink"] == pytest.approx(0.0, abs=1e-12)
    for pot in ("1h", "24h_eq"):
        assert sum(d["w"] for d in dets[pot].values()) == pytest.approx(1.0, abs=1e-12)
        assert all(d["w"] >= ka - 1e-15 and d["keepalive"] == "trail" for d in dets[pot].values())
    assert all(d["w"] == 0 and d["keepalive"] is None for d in dets["24h_crypto"].values())
    assert all(x >= ka - 1e-15 for x in w.values())
