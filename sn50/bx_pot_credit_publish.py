"""Read-only export of BX per-uid, per-pot credit to the public bucket.

Does not change scoring, weight setting, or parameters. Reads bx.sqlite and
latest.json (and the scorer's public DVOL inputs: dvol_*.json + feeds/); writes latest/bx_pot_credit.json and
bx_pot_credit/*.parquet.
Never copies raw forecasts, path data, ensemble counts, or coldkeys.
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sn50 import config as C
from sn50.bx_house import DVOL_CCY

SCHEMA = "bx_pot_credit/v1"
POTS = ("1h", "24h_crypto", "24h_eq")
POT_LABEL = {"1h": "crypto_1h", "24h_crypto": "crypto_24h", "24h_eq": "eq_24h"}
BLOCK_S = 12 * 3600
BX_DB = Path(C.ROOT) / "bx" / "data" / "bx.sqlite"
BX_LATEST = Path(C.ROOT) / "bx" / "data" / "latest.json"
BX_DIR_DATA = Path(C.ROOT) / "bx" / "data"   # the scorer's BX_DIR (dvol_*.json backfill + feeds/*.jsonl)
PREFIX = "bx_pot_credit"


def utc(ts=None) -> str:
    if ts is None:
        t = datetime.now(timezone.utc)
    elif isinstance(ts, (int, float)):
        t = datetime.fromtimestamp(float(ts), timezone.utc)
    elif isinstance(ts, str):
        return ts
    else:
        t = ts
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_reg_key(k):
    """'[uid, reg_block]' -> (uid, reg_block). A registration first seen while the chain registration-block map was
    stale is keyed (uid, "seen<unix s>") by the scorer (red-team fix f5fa515); that id is kept as a string."""
    if isinstance(k, str):
        k = json.loads(k)
    rb = k[1]
    try:
        rb = int(rb)
    except (TypeError, ValueError):
        rb = str(rb)
    return int(k[0]), rb


def current_hotkey(hotkeys):
    if not hotkeys:
        return None
    if isinstance(hotkeys, str):
        try:
            hotkeys = json.loads(hotkeys)
        except json.JSONDecodeError:
            return hotkeys if hotkeys.startswith("5") else None
    if isinstance(hotkeys, list) and hotkeys:
        last = hotkeys[-1]
        return last if isinstance(last, str) else None
    return None


def _ro(path: Path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def load_hotkeys(con) -> dict:
    """(uid, reg_block) -> current hotkey. Never reads or returns coldkeys."""
    out = {}
    try:
        rows = con.execute("SELECT key, uid, reg_block, hotkeys FROM regs")
    except sqlite3.Error:
        return out
    for r in rows:
        try:
            uid, reg_block = parse_reg_key(r["key"])
        except (TypeError, ValueError, json.JSONDecodeError, KeyError, IndexError):
            uid, reg_block = int(r["uid"]), int(r["reg_block"])
        out[(uid, reg_block)] = current_hotkey(r["hotkeys"])
    return out


def block_status(final, matured) -> str:
    return "FINAL" if int(final or 0) else "provisional"


def load_carryovers(con) -> dict:
    """2.33: (old uid, old reg block) -> (new uid, pruned block) for applied 2.31 prune carryovers."""
    out = {}
    try:
        rows = con.execute("SELECT k, v FROM meta WHERE k LIKE 'prune_carryover:%'").fetchall()
    except sqlite3.Error:
        return out
    for r in rows:
        d = json.loads(r["v"] if isinstance(r, sqlite3.Row) else r[1])
        out[parse_reg_key(d["old_key"])] = (int(d["uid"]), int(d["pruned_block"]))
    return out


def epoch_rows(detail: dict, weights: dict, at_utc: str, chain_block, unpaid_mode: str,
               ledger_start_utc: str, hotkeys: dict, carryovers: dict | None = None) -> list[dict]:
    pots = detail.get("pots") or {}
    regs = detail.get("regs") or {}
    weights = {str(k): float(v) for k, v in (weights or {}).items()}
    rows = []
    for pot in POTS:
        pst = pots.get(pot) or {}
        eff = float(pst.get("effective_share") or 0.0)
        share = float(pst.get("share") or 0.0)
        paid = bool(pst.get("paid"))
        rin = float(pst.get("redistributed_in") or 0.0)
        rout = float(pst.get("redistributed_out") or 0.0)
        for k, rec in (regs.get(pot) or {}).items():
            uid, reg_block = parse_reg_key(k)
            w = float(rec.get("w") or 0.0)
            contrib = eff * w
            hotkey = hotkeys.get((uid, reg_block))
            carried = (carryovers or {}).get((uid, reg_block))
            # Preserve historical epochs before the prune. reg_block stays the identifier of the original registration.
            if carried is not None and chain_block is not None and int(chain_block) > carried[1]:
                uid = carried[0]
            fw = float(weights.get(str(uid), 0.0))
            rows.append({
                "at_utc": at_utc,
                "chain_block": chain_block,
                "uid": uid,
                "reg_block": reg_block,
                "hotkey": hotkey,
                "pot": pot,
                "pot_label": POT_LABEL[pot],
                "credit_trailing": float(rec.get("trail") or 0.0),
                "debt": float(rec.get("D") or 0.0),
                "v": float(rec.get("v") or 0.0),
                "ramp": float(rec.get("ramp") or 0.0),
                "pot_weight": w,
                "pot_share": share,
                "effective_share": eff,
                "contribution": contrib,
                "makeup_scale": 1.0,
                "final_weight": fw,
                "pot_paid": paid,
                "redistributed_in": rin,
                "redistributed_out": rout,
                "unpaid_mode": unpaid_mode,
                "ledger_start_utc": ledger_start_utc,
            })
    return rows


MAKEUP_POT = "makeup"
MAKEUP_LABEL = "makeup_2.7_backdate"


def load_makeup_uids(con) -> set:
    """uids of registrations in the 2.7 backdate make-up ledger (bx_shadow meta makeup_v27). Empty when none."""
    try:
        r = con.execute("SELECT v FROM meta WHERE k='makeup_v27'").fetchone()
    except sqlite3.Error:
        return set()
    if not r or not r[0]:
        return set()
    try:
        st = json.loads(r[0])
        return {int(json.loads(k)[0]) for k in (st.get("owed") or {})}
    except (TypeError, ValueError, json.JSONDecodeError, IndexError):
        return set()


def apply_makeup(rows: list[dict], weights: dict, makeup_uids: set, atol: float = 1e-12) -> list[dict]:
    """llm.txt 2.8: during the 2.7 backdate make-up the scorer pays share s of the vector to registrations still owed and
    scales every pot weight by (1 - s) (bx_shadow.makeup_step). The epoch detail holds the pot weights before that scaling.
    s is recovered from the uids NOT in the make-up ledger (their final weight is exactly (1 - s) x their pot sum); every
    pot contribution is then scaled by (1 - s) (makeup_scale) and each make-up uid gets one extra row with pot "makeup" and
    contribution = final_weight - (1 - s) x pot sum. Without make-up (s = 0) rows are returned unchanged. check_sums then
    verifies every uid; check_makeup verifies the make-up rows (non-negative, only ledger uids, sum = s)."""
    if not rows or not makeup_uids:
        return rows
    w = {int(k): float(v) for k, v in (weights or {}).items()}
    sums = contribution_sums(rows)
    num = sum(w.get(u, 0.0) for u in sums if u not in makeup_uids)
    den = sum(v for u, v in sums.items() if u not in makeup_uids)
    if den <= 0:
        return rows
    scale = num / den
    if abs(1.0 - scale) <= atol:
        return rows
    for r in rows:
        r["contribution"] = r["contribution"] * scale
        r["makeup_scale"] = scale
    tmpl = rows[0]
    by_uid = {}
    for r in rows:
        by_uid.setdefault(r["uid"], r)
    sums = contribution_sums(rows)
    out = list(rows)
    for u in sorted(set(makeup_uids) | (set(w) - set(sums))):
        if u not in makeup_uids:
            continue
        mk = w.get(u, 0.0) - sums.get(u, 0.0)
        if abs(mk) <= atol:
            continue
        base = by_uid.get(u)
        row = {k: None for k in tmpl}
        row.update({"at_utc": tmpl["at_utc"], "chain_block": tmpl["chain_block"], "uid": u,
                    "reg_block": base["reg_block"] if base else None, "hotkey": base["hotkey"] if base else None,
                    "pot": MAKEUP_POT, "pot_label": MAKEUP_LABEL, "credit_trailing": 0.0, "debt": 0.0, "v": 0.0, "ramp": 0.0,
                    "pot_weight": mk / (1.0 - scale) if scale < 1.0 else 0.0, "pot_share": 1.0 - scale,
                    "effective_share": 1.0 - scale, "contribution": mk, "makeup_scale": scale, "final_weight": w.get(u, 0.0),
                    "pot_paid": True, "redistributed_in": 0.0, "redistributed_out": 0.0,
                    "unpaid_mode": tmpl["unpaid_mode"], "ledger_start_utc": tmpl["ledger_start_utc"]})
        out.append(row)
    return out


def check_makeup(rows: list[dict], makeup_uids: set, atol: float = 1e-9) -> list[str]:
    mk = [r for r in rows if r["pot"] == MAKEUP_POT]
    if not mk:
        return []
    errs = []
    s = 1.0 - mk[0]["makeup_scale"]
    for r in mk:
        if r["uid"] not in makeup_uids:
            errs.append(f"uid {r['uid']}: makeup row but not in the make-up ledger")
        if r["contribution"] < -atol:
            errs.append(f"uid {r['uid']}: negative makeup contribution {r['contribution']}")
    tot = sum(r["contribution"] for r in mk)
    if abs(tot - s) > atol:
        errs.append(f"makeup rows sum {tot} != make-up share {s}")
    return errs


def contribution_sums(rows: list[dict]) -> dict[int, float]:
    out = {}
    for r in rows:
        out[r["uid"]] = out.get(r["uid"], 0.0) + r["contribution"]
    return out


def check_sums(rows: list[dict], weights: dict, atol: float = 1e-12) -> list[str]:
    """Return error strings if pot contributions do not sum to each uid's final weight."""
    weights = {int(k): float(v) for k, v in (weights or {}).items()}
    sums = contribution_sums(rows)
    errs = []
    uids = set(sums) | set(weights)
    for uid in sorted(uids):
        got = sums.get(uid, 0.0)
        exp = weights.get(uid, 0.0)
        # final_weight on each of the uid's rows must also match
        fws = {r["final_weight"] for r in rows if r["uid"] == uid}
        if fws and any(abs(fw - exp) > atol for fw in fws):
            errs.append(f"uid {uid}: row final_weight {fws} != epoch weight {exp}")
        if abs(got - exp) > atol:
            errs.append(f"uid {uid}: sum(contribution)={got} != final_weight={exp}")
    return errs


def _num(v):
    return None if v is None else float(v)


def seed_fields(con, pot: str, start: int, kind) -> dict:
    """Banzhaf seed a block was scored with, for the 'final' and 'post_end' kinds (sn50.bx.block_seed).
    final: hash of the first chain block after block end + SEED_DELAY_S, seed = banzhaf_seed(pot, start, hash).
    post_end (llm.txt 1.15, miner request): hash of the first chain block after block end, seed =
    banzhaf_seed(pot, start, b"post_end|" + hash). Both hashes are cached by the scorer in meta 'seedhash:<t>' and are
    fixed once that chain block exists; every counted forecast of the block arrived before its round start, i.e. before
    block end. None for the 'fallback' kind."""
    from sn50 import bx
    out = {"seed_target_utc": None, "seed_block_hash": None, "seed": None}
    if kind == "final":
        t = bx.seed_target_time(start)
    elif kind == "post_end":
        t = int(start + bx.BLOCK_S)
    else:
        return out
    try:
        row = con.execute("SELECT v FROM meta WHERE k=?", (f"seedhash:{int(t)}",)).fetchone()
    except sqlite3.Error:
        row = None
    if row and row[0]:
        h = bytes.fromhex(row[0])
        msg = h if kind == "final" else b"post_end|" + h
        out.update(seed_target_utc=utc(t), seed_block_hash="0x" + h.hex(), seed=str(bx.banzhaf_seed(pot, start, msg)))
    return out


def dvol_series(bx_dir: Path = BX_DIR_DATA):
    """The DVOL series exactly as the BX scorer loads it (sn50.bx_house.DvolSeries.load_dir: Deribit backfill file plus
    every logged ~5-minute feed snapshot, merged in (ts_ms, value) order; on equal ts_ms the later point wins).
    Returns ({ccy: DvolSeries}, rows) with rows [{ccy, ts_ms, ts_utc, value, source}] in the merged order. Public
    Deribit data only."""
    from sn50.bx_house import DvolSeries
    series, rows = {}, []
    for ccy in ("BTC", "ETH"):
        src = {}
        bf = Path(bx_dir) / f"dvol_{ccy}.json"
        if bf.exists():
            for t, v in json.loads(bf.read_text()):
                src[(int(t), float(v))] = "deribit_backfill"
        feeds = Path(bx_dir) / "feeds"
        for f in sorted(feeds.glob("*.jsonl")) if feeds.exists() else []:
            for line in open(f):
                try:
                    s_ = json.loads(line); d = s_.get(f"dvol_{ccy}", {})
                    if d.get("ok"):
                        src.setdefault((int(s_["ts_ms"]), float(d["v"])), "feed_snapshot")
                except Exception:
                    continue
        ds = DvolSeries.load_dir(bx_dir, ccy)
        series[ccy] = ds
        for t, v in zip(ds.t, ds.v):
            rows.append({"ccy": ccy, "ts_ms": int(t), "ts_utc": utc(t / 1000), "value": float(v),
                         "source": src.get((int(t), float(v)), "unknown")})
    return series, rows


def round_rows(con, dvol=None) -> list[dict]:
    """Per extracted stride round (red-team 2026-11-29, miner request): the sigma its forecasts were binned with (rmeta),
    the extraction status and the number of counted forecasts. Aggregates only: no forecast, bin or blend weight.
    has_forecasts = at least one counted forecast was extracted (the scorer uses this sigma there; elsewhere section 4.1)."""
    try:
        ens = {(c, a, T) for c, a, T in con.execute("SELECT DISTINCT comp, asset, T FROM ens")}
        cur = con.execute("SELECT comp, asset, T, sigma, status FROM rmeta ORDER BY comp, asset, T")
    except sqlite3.Error:
        return []
    from sn50 import bx   # dvol_asof_ms: the same DVOL lookup time the scorer uses (2.11)
    out = []
    for r in cur:
        st = r["status"] or ""
        n = int(st[3:]) if st.startswith("ok:") and st[3:].isdigit() else None
        T = int(r["T"])
        ccy = DVOL_CCY.get(r["asset"])
        dv = dvol[ccy].at(bx.dvol_asof_ms(T)) if (dvol and ccy in dvol) else None
        dv = dv if (dv is not None and dv > 0) else None   # sn50.bx.house_row: None or <= 0 -> dvol_missing = 1
        out.append({"competition": r["comp"], "asset": r["asset"], "start_time": T, "start_utc": utc(T),
                    "sigma": _num(r["sigma"]), "status": st, "n_counted": n,
                    "has_forecasts": (r["comp"], r["asset"], T) in ens,
                    # DVOL the house reads at round start (llm.txt 1.15; 2.11: at or before T - 60 s from SIGMA_PREV_FROM): last point of dvol.parquet at or before T,
                    # at most DVOL_MAX_AGE_S old; dvol_ccy = which index (BTC DVOL for every asset but ETH).
                    "dvol_ccy": ccy, "dvol": dv, "dvol_missing": int(dv is None)})
    return out


def px1m_rows(con) -> list[dict]:
    """Hyperliquid 1-minute closes the scorer used for thin venues (public HL candleSnapshot, which itself serves only
    the latest 5000 candles). Public market data."""
    try:
        cur = con.execute("SELECT asset, minute, price FROM px1m ORDER BY asset, minute")
    except sqlite3.Error:
        return []
    return [{"asset": r["asset"], "minute_ts": int(r["minute"]) * 60, "minute_utc": utc(int(r["minute"]) * 60),
             "close": float(r["price"])} for r in cur]


def pblock_rows(con, hotkeys: dict) -> tuple[list[dict], list[dict]]:
    meta, rows = [], []
    try:
        cur = con.execute(
            "SELECT pot, start, final, computed_at, credits, info, seed, matured FROM pblocks ORDER BY start, pot"
        )
    except sqlite3.Error:
        return meta, rows
    for r in cur:
        info = json.loads(r["info"] or "{}")
        credits = json.loads(r["credits"] or "{}")
        status = block_status(r["final"], r["matured"])
        start = int(r["start"])
        rec_meta = {
            "pot": r["pot"],
            "pot_label": POT_LABEL.get(r["pot"], r["pot"]),
            "block_start": start,
            "block_start_utc": utc(start),
            "block_end_utc": utc(start + BLOCK_S),
            "status": status,
            "matured": int(r["matured"] or 0),
            "seed_kind": info.get("seed_kind") or r["seed"],
            "computed_at_utc": r["computed_at"],
            "players": info.get("players"),
            "cold": info.get("cold"),
            "rows_fit": info.get("rows_fit"),
            "rows_eval": info.get("rows_eval"),
            "skipped": bool(info.get("skipped")),
            "n_credit_rows": len(credits),
            # Block aggregates (red-team 2026-11-29, miner request): v(all) = held-out log-score gain in nats of the blend
            # of all players over the house H on the block's eval rows; v_house_pub = gain of H over the base house H0
            # (what the published columns add); sum_credit = sum of the block's Banzhaf credits (Banzhaf credits do
            # not sum to v(all)). Aggregates only: no per-miner forecast or blend weight.
            "v_all": _num(info.get("v_all")),
            "v_house_pub": _num(info.get("v_house_pub")),
            "sum_credit": float(sum(float(x) for x in credits.values())),
            "pub_cols": info.get("pub_cols"),
            "pub_cols_fit": info.get("pub_cols_fit"),
            "min_fit_share": _num(info.get("min_fit_share")),
            "pub_min_fit_share": _num(info.get("pub_min_fit_share")),
            "spec_sigma": bool(info.get("spec_sigma", False)),
            # llm.txt 1.16: antithetic coalition pairs the stored credits were estimated with (null for blocks scored
            # before the field existed, i.e. 512).
            "nco": info.get("nco"),
            # llm.txt 1.17: recent fit presence share the block was scored with (0 / null before the rule).
            "recent_fit_share": _num(info.get("recent_fit_share")),
            # llm.txt 1.18: ridge of the published-column house step (null before 1.18, i.e. 15).
            "lam_pub": _num(info.get("lam_pub")),
            "value_fn": info.get("value_fn") or "loglinear",   # 2.0: "mixture" (linear-mixture value) or "loglinear" (<= 1.18)
            # 2.0: mixture EM cycles "house+all-player/per-coalition" (e.g. "2000/800"); null on log-linear blocks
            "mix_iters": "/".join(str(int(x)) for x in info["mix_iters"]) if info.get("mix_iters") else None,
            # 2.2: thin eval presence share the block was scored with (0 / null before the rule)
            "thin_eval_share": _num(info.get("thin_eval_share")),
            # 2.7: absent-row rule of the mixture fit: "median" (an absent key's row is the median answering miner's
            # density, capped at the key's own record) or "house" (its row is the house density; every mixture block
            # scored before 2.7); null on log-linear blocks
            "absent_fit": (info.get("absent_fit") or "house") if (info.get("value_fn") == "mixture") else None,
            # 2.2: id of the one-time operator override applied to this FINAL block's stored credits (null otherwise;
            # bx_shadow.FINAL_OVERRIDES)
            "final_override": (info.get("final_override") or {}).get("id"),
            # Banzhaf seed inputs (red-team 2026-11-29, miner request): the chain block hash the block was scored with and
            # the derived seed (sn50.bx.banzhaf_seed). For the 'final' kind (after block end + delay) and, from llm.txt 1.15,
            # the 'post_end' kind (after block end); null for 'fallback'.
            **seed_fields(con, r["pot"], start, info.get("seed_kind") or r["seed"]),
        }
        meta.append(rec_meta)
        for k, credit in credits.items():
            uid, reg_block = parse_reg_key(k)
            rows.append({
                "pot": r["pot"],
                "pot_label": POT_LABEL.get(r["pot"], r["pot"]),
                "block_start": start,
                "block_start_utc": utc(start),
                "block_end_utc": utc(start + BLOCK_S),
                "status": status,
                "matured": int(r["matured"] or 0),
                "seed_kind": rec_meta["seed_kind"],
                "computed_at_utc": r["computed_at"],
                "uid": uid,
                "reg_block": reg_block,
                "hotkey": hotkeys.get((uid, reg_block)),
                "credit": float(credit),
                "players": rec_meta["players"],
                "rows_fit": rec_meta["rows_fit"],
                "rows_eval": rec_meta["rows_eval"],
                "skipped": rec_meta["skipped"],
            })
    return meta, rows


def all_epoch_rows(con, hotkeys: dict, latest: dict | None) -> list[dict]:
    out = []
    ledger = (latest or {}).get("ledger_start_utc") or ""
    unpaid = (latest or {}).get("unpaid_mode") or ""
    makeup_uids = load_makeup_uids(con)
    carryovers = load_carryovers(con)
    try:
        cur = con.execute("SELECT at, mode, chain_block, weights, detail FROM epochs ORDER BY at")
    except sqlite3.Error:
        return out
    for r in cur:
        detail = json.loads(r["detail"] or "{}")
        weights = json.loads(r["weights"] or "{}")
        out.extend(apply_makeup(epoch_rows(detail, weights, r["at"], r["chain_block"], unpaid, ledger, hotkeys, carryovers), weights,
                                makeup_uids))
    return out


def build(con, latest: dict | None = None, dvol_dir: Path = BX_DIR_DATA) -> dict:
    latest = latest or {}
    hotkeys = load_hotkeys(con)
    ledger = latest.get("ledger_start_utc") or ""
    unpaid = latest.get("unpaid_mode") or ""
    row = con.execute("SELECT at, mode, chain_block, weights, detail FROM epochs ORDER BY at DESC LIMIT 1").fetchone()
    if row is None:
        current, weights, at, chain_block, pots, detail = [], {}, None, None, {}, {}
    else:
        detail = json.loads(row["detail"] or "{}")
        weights = json.loads(row["weights"] or "{}")
        at, chain_block = row["at"], row["chain_block"]
        pots = detail.get("pots") or {}
        current = apply_makeup(epoch_rows(detail, weights, at, chain_block, unpaid, ledger, hotkeys, load_carryovers(con)), weights,
                               load_makeup_uids(con))
    epochs = all_epoch_rows(con, hotkeys, latest)
    blocks_meta, blocks = pblock_rows(con, hotkeys)
    try:
        dvol, dvol_rows = dvol_series(dvol_dir)
    except Exception:   # a DVOL read problem must not stop the credit tables
        traceback.print_exc(); dvol, dvol_rows = None, []
    return {
        "current": current,
        "epochs": epochs,
        "blocks": blocks,
        "blocks_meta": blocks_meta,
        "rounds": round_rows(con, dvol),
        "dvol": dvol_rows,
        "px1m": px1m_rows(con),
        "weights": {int(k): float(v) for k, v in weights.items()},
        "at_utc": at,
        "chain_block": chain_block,
        "pots": pots,
        "unpaid_mode": unpaid,
        "unallocated_share": latest.get("unallocated_share"),
        "ledger_start_utc": ledger,
        "latest_weights_by_uid": {int(k): float(v) for k, v in (latest.get("weights_by_uid") or {}).items()},
        "makeup_uids": load_makeup_uids(con),
        "makeup": latest.get("makeup") if latest.get("makeup") and at and (latest.get("at_utc") == at) else None,
    }


FORBIDDEN_KEYS = frozenset({
    "coldkey", "coldkeys", "mnemonic", "secret", "counts", "paths", "path",
    "simulation_output", "forecast", "forecasts", "ensemble", "body", "signature",
})


def assert_public_safe(obj):
    """Raise if a public payload looks like it contains forecasts or secrets."""
    if isinstance(obj, dict):
        lower = {str(k).lower() for k in obj}
        bad = lower & FORBIDDEN_KEYS
        if bad:
            raise ValueError(f"refusing to publish keys {sorted(bad)}")
        for v in obj.values():
            assert_public_safe(v)
    elif isinstance(obj, list):
        for v in obj:
            assert_public_safe(v)


def public_latest_doc(bundle: dict) -> dict:
    doc = {
        "schema": SCHEMA,
        "at_utc": bundle["at_utc"],
        "generated_utc": utc(),
        "chain_block": bundle["chain_block"],
        "ledger_start_utc": bundle["ledger_start_utc"],
        "unpaid_mode": bundle["unpaid_mode"],
        "unallocated_share": bundle["unallocated_share"],
        "pots": {
            pot: {
                "paid": bool((bundle["pots"].get(pot) or {}).get("paid")),
                "share": (bundle["pots"].get(pot) or {}).get("share"),
                "effective_share": (bundle["pots"].get(pot) or {}).get("effective_share"),
                "redistributed_in": (bundle["pots"].get(pot) or {}).get("redistributed_in"),
                "redistributed_out": (bundle["pots"].get(pot) or {}).get("redistributed_out"),
            }
            for pot in POTS
        },
        "note": (
            "Per-uid, per-pot BX credit for the current epoch. "
            "final_weight is the sum over pots of effective_share * pot_weight, "
            "and equals the BX weight from this epoch. "
            "During the 2.7 backdate make-up (llm.txt 2.8) every pot contribution is scaled by makeup_scale = 1 - s and "
            "registrations still owed have one extra row with pot 'makeup' whose contribution is their make-up weight; "
            "final_weight = sum of all of a uid's contributions, make-up row included; `makeup` has the epoch's share and "
            "alpha paid / remaining. "
            "These tables contain credit, debt, ramp and weights only; they do not include raw forecasts. "
            "A 12 h block is provisional until it is fully priced and its final seed exists; then it is FINAL. "
            "Parquet: bx_pot_credit/current.parquet, epochs.parquet, blocks.parquet, blocks_meta.parquet, rounds.parquet, "
            "px1m.parquet, dvol.parquet in this bucket."
        ),
        "makeup": bundle.get("makeup"),
        "rows": bundle["current"],
        "blocks": bundle["blocks_meta"],
    }
    assert_public_safe(doc)
    return doc


def _cell_str(v):
    if v is None:
        return None
    try:
        if v != v:  # NaN
            return None
    except TypeError:
        pass
    return str(v)


def parquet_bytes(rows: list[dict]) -> bytes:
    """Encode rows as parquet. reg_block is stored as a string: it is usually a
    chain block number, but a first-seen registration key is "seen<unix s>"."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    df = pd.DataFrame(rows)
    if "reg_block" in df.columns:
        df["reg_block"] = df["reg_block"].map(_cell_str)
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf, compression="zstd")
    return buf.getvalue()


def _s3():
    if not C.BUCKET:
        return None
    import boto3
    return boto3.client("s3", region_name=C.BUCKET_REGION)


def put_s3(s3, key: str, data: bytes, ctype: str, cache: str):
    if s3 is None:
        return
    s3.put_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + key, Body=data,
                  ContentType=ctype, CacheControl=cache)


def write_outputs(bundle: dict, www: Path | None = None, s3=None):
    doc = public_latest_doc(bundle)
    data = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    tables = {
        f"{PREFIX}/current.parquet": bundle["current"],
        f"{PREFIX}/epochs.parquet": bundle["epochs"],
        f"{PREFIX}/blocks.parquet": bundle["blocks"],
        f"{PREFIX}/blocks_meta.parquet": bundle["blocks_meta"],
        f"{PREFIX}/rounds.parquet": bundle.get("rounds") or [],
        f"{PREFIX}/px1m.parquet": bundle.get("px1m") or [],
        f"{PREFIX}/dvol.parquet": bundle.get("dvol") or [],
    }
    # Build every parquet payload first so a type error cannot leave JSON ahead of parquet.
    payloads = []
    for key, rows in tables.items():
        assert_public_safe(rows)
        payloads.append((key, parquet_bytes(rows)))
    if www is not None:
        C.atomic_write(www / "latest" / "bx_pot_credit.json", data)
    put_s3(s3, "latest/bx_pot_credit.json", data, "application/json", "public, max-age=30")
    for key, payload in payloads:
        put_s3(s3, key, payload, "application/vnd.apache.parquet", "public, max-age=60")
    return doc


def run(db_path: Path = BX_DB, latest_path: Path = BX_LATEST, www: Path | None = None,
        upload: bool = True) -> dict:
    con = _ro(db_path)
    try:
        try:
            latest = json.loads(latest_path.read_text()) if latest_path.is_file() else {}
        except (OSError, json.JSONDecodeError):
            latest = {}
        bundle = build(con, latest)
    finally:
        con.close()
    errs = check_sums(bundle["current"], bundle["weights"])
    # latest.json should match the latest epoch vector (same computation).
    if bundle["latest_weights_by_uid"]:
        errs += check_sums(bundle["current"], bundle["latest_weights_by_uid"])
    errs += check_makeup(bundle["current"], bundle.get("makeup_uids") or set())
    if errs:
        raise SystemExit("sum check failed: " + "; ".join(errs[:8]))
    s3 = _s3() if upload else None
    doc = write_outputs(bundle, www=www, s3=s3)
    n = len(bundle["current"])
    uids = len({r["uid"] for r in bundle["current"]})
    print(
        f"{utc()} {SCHEMA} at={bundle['at_utc']} chain_block={bundle['chain_block']} "
        f"rows={n} uids={uids} blocks={len(bundle['blocks_meta'])} "
        f"www={'yes' if www else 'no'} s3={'yes' if s3 else 'no'}",
        flush=True,
    )
    return doc


def main():
    ap = argparse.ArgumentParser(description="Publish BX per-uid per-pot credit tables (read-only).")
    ap.add_argument("--db", default=str(BX_DB))
    ap.add_argument("--latest", default=str(BX_LATEST))
    ap.add_argument("--www", default=str(C.WWW))
    ap.add_argument("--no-www", action="store_true")
    ap.add_argument("--no-upload", action="store_true", help="do not write to the public bucket")
    ap.add_argument("--check", action="store_true", help="build and sum-check only; write nothing")
    ap.add_argument("--dump", action="store_true", help="print the latest JSON document to stdout")
    a = ap.parse_args()
    www = None if a.no_www or a.check else Path(a.www)
    upload = (not a.no_upload) and (not a.check)
    try:
        if a.check or a.dump:
            con = _ro(Path(a.db))
            try:
                latest = json.loads(Path(a.latest).read_text()) if Path(a.latest).is_file() else {}
                bundle = build(con, latest)
            finally:
                con.close()
            errs = check_sums(bundle["current"], bundle["weights"])
            if bundle["latest_weights_by_uid"]:
                errs += check_sums(bundle["current"], bundle["latest_weights_by_uid"])
            errs += check_makeup(bundle["current"], bundle.get("makeup_uids") or set())
            if errs:
                print("SUM FAIL", file=sys.stderr)
                for e in errs:
                    print("-", e, file=sys.stderr)
                raise SystemExit(1)
            doc = public_latest_doc(bundle)
            if a.dump:
                json.dump(doc, sys.stdout, indent=2)
                sys.stdout.write("\n")
            print(
                f"OK {utc()} at={bundle['at_utc']} uids={len(bundle['weights'])} "
                f"rows={len(bundle['current'])} sum_weights={sum(bundle['weights'].values())}",
                file=sys.stderr,
            )
            return
        run(Path(a.db), Path(a.latest), www=www, upload=upload)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
