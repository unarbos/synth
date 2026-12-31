"""BX launch rule - forward SHADOW scorer (DRY-RUN ONLY). All timestamps UTC.

Never sets weights, never signs or submits anything on chain, never touches the live validator, its config, or the
sn50-r10-shadow service. Reads (read-only): the push endpoint's spool (1h and 24h counted submissions; files are
only opened for reading), the r10 shadow's 200-path forecast table (r10.sqlite, mode=ro; 1h backfill for rounds whose
spool was already pruned), the scorer's realised prices (scores.sqlite, mode=ro), metagraph snapshots (files), and the
chain registration blocks + registration price (read-only RPC queries). Writes only BX_DIR: its own sqlite, feeds, JSON.

Credit: full predictive distribution (sn50.bx_density), three pots matching the Synth split (Crypto 1h, Crypto 24h,
Com/Equ 24h), entry debt per pot d0 = min(BX_D0_CAP, ln(2 K P_pot / T)).
Loop: every 5 min poll the house + logged feeds; every 10 min extract new spool rounds (bin counts per horizon),
sync prices and registrations; every epoch (72 min = one tempo) finalise matured 12 h blocks per pot, recompute open
blocks on the outcomes known so far, and write the BX weights vector.
The pay ledger starts at LEDGER_START (2026-11-27T00:00Z, the first launch window); before that the same rule runs
in preview mode with the ledger starting at the first scored block.

Red-team fixes (2026-11-26; live path = the weights in latest.json): no pay fallbacks (an unpaid pot's share goes
to the pots with earners (BX_UNPAID_MODE=redistribute, default); same-pot carry / burn only if no pot has an earner;
bx.PotCarry, state in meta 'pot_carry'); player-independent grid rows; robust settlement on
Hyperliquid venues from 1-minute candles (table px1m, public HL candleSnapshot, read-only); freshest-publication +
pooled house columns; 1h stride one round per 15 min; Banzhaf seed from the first chain block hash after
block end + publication delay (read-only chain query; blocks are final only with that seed); launch grandfathering
only for registrations that submitted during preview.
SHADOW-ONLY comparisons (never in latest.json weights): significance gate (sn50.bx_gate) on the live credit and on the
widened-house credit (bx_density.WIDE, table pblocks_wide, full-fit-window rule, >= 30 d base fit). Written to
shadow_latest.json and table shadow_epochs.
"""
import json, os, sqlite3, time, traceback, pathlib, datetime as dt
import numpy as np

from sn50 import config
from sn50 import bx, bx_gate, bx_straddle
from sn50 import bx_density as D
from sn50 import bx_data
from sn50.bx_data import DensityPanel, POT_COMP, POT_ASSETS, STRIDE_S, THIN, on_stride
from sn50.bx_house import DVOL_CCY
from sn50.submission_rules import pick_counted
from sn50.bx_house import FeedCollector, DvolSeries, backfill_dvol

BX_DIR = pathlib.Path(os.environ.get("BX_DIR", "/srv/sn50/bx"))
SPOOL = pathlib.Path(os.environ.get("BX_SPOOL", "/srv/sn50/spool"))
R10_DB = os.environ.get("BX_R10_DB", "/srv/sn50/r10/r10.sqlite")
SCORES_DB = os.environ.get("BX_SCORES_DB", "/srv/sn50/db/scores.sqlite")
METAGRAPH_DIR = pathlib.Path(os.environ.get("BX_METAGRAPH_DIR", "/srv/sn50/metagraph"))
TEST_ALLOWLIST = pathlib.Path(os.environ.get("BX_TEST_ALLOWLIST", "/srv/sn50/state/test_allowlist.json"))
CHAIN = os.environ.get("BX_CHAIN", "finney")
NETUID = 50
POT_3D = float(os.environ.get("BX_POT_3D_TAO", "28.4"))     # miner emission per 3 days (R9 chain read); refreshed by hand
def _ledger_start():
    """Unix seconds. Override with BX_LEDGER_START (ISO-8601 UTC or integer). Default 2026-11-27T00:00:00Z."""
    raw = os.environ.get("BX_LEDGER_START", "").strip()
    if not raw:
        return int(dt.datetime(2026, 11, 27, tzinfo=dt.timezone.utc).timestamp())
    if raw.isdigit():
        return int(raw)
    return int(dt.datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp())


LEDGER_START = _ledger_start()
FEED_EVERY, SYNC_EVERY, EPOCH_EVERY = 300, 600, 72 * 60
MATURE_S = {"1h": 2 * 3600, "24h": 26 * 3600}   # a block's outcomes are complete once its last round's longest horizon is priced


def _utc_s(iso):
    return int(dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


# Pay only matured blocks (red-team 2026-11-28). Before this time, or while no 24h pot has a matured block with credit,
# every scored block is paid as before (open blocks included). From then on only matured blocks are paid; a pot with no
# matured earner passes its share on by the usual redistribute rule.
PAY_MATURED_ONLY_FROM = _utc_s("2026-11-28T14:00:00Z")
# Minimum fit presence (red-team 2026-11-28): from this time (ledger start + 3 days) every block that is not final is
# scored with bx_density.MIN_FIT_SHARE; final blocks keep their credit.
MIN_FIT_FROM = _utc_s("2026-11-29T23:35:00Z")
# No launch debt (miner proposal, approved 2026-11-28): blocks starting before this time (all of them went final under the
# pre-minimum-fit scorer) still count in the trailing window, but never enter debt (D1) once they age out of it.
# Red-team 2026-12-01T12:10Z (llm.txt 2.1, released in 2.2): moved 2026-11-28T12:00Z -> 2026-11-30T00:00Z, the first 1h block
# valued by the 2.0 mixture. Every block before it went FINAL under the 1.x log-linear blend, whose credits are 10-60x the
# mixture scale (p90 |credit| per key 1h 4.7-14.5 nats vs 0.07-0.57 under 2.0) and partly blend over-fit; as debt they
# would outlast the 2.0 era (1h 11-28T12Z alone: 23 keys D < -0.5, uid 249 -12.1, from the 2026-12-01T12:13Z epoch).
# The 24h blocks 2026-11-29T12Z (FINAL under 2.0) are exempt too (sum of negative credit -7.8 / -3.0 nats).
NO_DEBT_BEFORE = _utc_s("2026-11-30T00:00:00Z")
# No 1.x entry debt (llm.txt 2.3, miner request #50 2026-12-01T14:38Z). A registration first seen before this time starts
# from D = 0 instead of -d0 in every pot. Its d0 was priced with the 1.x P (TAO per 1.x nat, when credits were 10-60x the
# 2.0 scale), the same unit mismatch 2.1 removed for 1.x blocks. On the 2026-12-01T14:42Z ledger this is the 24h_crypto
# entry debt of 7 registrations (uid 249 1.0, 21 0.6954, 107/109/171 0.5465, 28 0.2185, 241 0.1964 nats); every other
# d0 of a registration first seen before it is 0. Registrations first seen from it on keep their d0. Pay rule only.
NO_ENTRY_DEBT_BEFORE = NO_DEBT_BEFORE
# Pay only 2.0 blocks (llm.txt 2.4, red-team 2026-12-01). A block starting before PAY_FROM[pot] (the pot's first block
# valued by the 2.0 mixture; blocks_meta value_fn) is not paid: it no longer counts in the trailing window (2.1 already
# kept it out of debt). Why: 1.x credits are 10-60x the 2.0 scale, so until the last of them aged out of the window
# (24h pots 2026-12-02T00:13Z, 1h 2026-12-02T12:13Z) they were 78-84% of each pot's pay while the same blocks' losses
# carry no debt. 24h_crypto / 24h_eq 2026-11-29T12:00Z was rescored under 2.0 before it went FINAL, so it is paid.
# A pot left with no positive v is unpaid and its share is redistributed (burn to UID 0 only if no pot has an earner).
PAY_FROM = {"1h": _utc_s("2026-11-30T00:00:00Z"), "24h_crypto": _utc_s("2026-11-29T12:00:00Z"),
            "24h_eq": _utc_s("2026-11-29T12:00:00Z")}
# Entry debt reprice (llm.txt 2.4). P (TAO per nat of positive v) was computed on 1.x-scale credit until 2.4, so the 1h
# d0 of every registration first seen from NO_ENTRY_DEBT_BEFORE (2.3 waives the ones before it) was 0. The first 2.4
# epoch (P on 2.0 credit only) reprices them once: d0 = min(cap, ln(2 K P / T)) per pot with that epoch's P, a pot without
# P at the cap. Recorded in meta d0_reprice_v24 (and latest.json d0_reprice); never repeated. Pay rule only.
REPRICE_D0_FROM = NO_ENTRY_DEBT_BEFORE


def pay_from_filter(credits: dict) -> dict:
    """{pot: {block_start: {key: nats}}} -> same without the blocks before PAY_FROM[pot] (2.4)."""
    return {p: {b: c for b, c in cr.items() if b >= PAY_FROM.get(p, 0)} for p, cr in credits.items()}

# One-time operator override of a FINAL block (llm.txt 2.2, operator decision 2026-12-01). FINAL blocks are never rescored;
# this is the single exception. The 2.2 thin eval presence rule (bx_density.THIN_EVAL_SHARE: eval presence rate < 1/2 of
# fit presence rate -> credit min(0, credit)) is applied to the stored credits of 24h_crypto 2026-11-29T12:00Z, which went
# FINAL under 2.0 before the rule existed. `keys` are every key of that block the rule hits, with presence measured as
# block_credit does (fit / eval rows of the block): uid 9 fit 920/1307, eval 40/240 (credit +3.00 -> 0); 27, 49, 65 and 183
# are thin too but their credit is already negative, so min(0, .) leaves them unchanged. Nothing is rescored; no other
# block or key changes. Applied once by score_blocks (idempotent: the row's info records `final_override` with the before
# and after values); blocks_meta shows `final_override`.
FINAL_OVERRIDES = (
    dict(id="2.2-thin-eval-24h_crypto-2026-11-29T12Z", pot="24h_crypto", start=_utc_s("2026-11-29T12:00:00Z"),
         rule="thin_eval_share 0.5: credit -> min(0, credit)",
         keys=((9, 9532982), (27, 9562960), (49, 9411468), (65, 8850168), (183, 9411476))),
)


def apply_final_overrides(con, now, table="pblocks", overrides=None):
    """Apply each FINAL_OVERRIDES entry once to its stored FINAL row: credit -> min(0, credit) for the listed keys (a key
    whose credit becomes 0 is dropped from the row, as block_credit's output omits zero credits). Records
    info.final_override = {id, rule, at_utc, before, after}. Returns the list of override ids applied now."""
    done = []
    for o in (FINAL_OVERRIDES if overrides is None else overrides):
        row = con.execute(f"SELECT final, credits, info FROM {table} WHERE pot=? AND start=?", (o["pot"], o["start"])).fetchone()
        if row is None or not row[0]:
            continue
        info = json.loads(row[2] or "{}")
        if (info.get("final_override") or {}).get("id") == o["id"]:
            continue
        cr = json.loads(row[1] or "{}"); before, after = {}, {}
        for k in o["keys"]:
            kk = json.dumps(list(k))
            if kk not in cr:
                continue
            before[kk] = cr[kk]; v = min(0.0, float(cr[kk])); after[kk] = v
            if v == 0.0:
                del cr[kk]
            else:
                cr[kk] = v
        info["final_override"] = dict(id=o["id"], rule=o["rule"], at_utc=utc(now), before=before, after=after)
        con.execute(f"UPDATE {table} SET credits=?, info=? WHERE pot=? AND start=? AND final=1",
                    (json.dumps(cr), json.dumps(info), o["pot"], o["start"]))
        con.commit(); done.append(o["id"])
        print(f"{utc(time.time())} FINAL override {o['id']} applied to {o['pot']} {utc(o['start'])}: {before} -> {after}", flush=True)
    return done


# Absent fit rows (llm.txt 2.7, bx_density.ABSENT_FIT; knight's report 2026-12-04, Jacob approved 2026-12-05). The rule is
# backdated: once, at the first 2.7 epoch, every FINAL block from each pot's PAY_FROM that was scored under the old rule
# ("house": info without absent_fit) is marked not final and rescored by the normal loop with the same final chain seed,
# so from that epoch the trailing window and the debt only hold 2.7 credit. The old credits are kept in meta
# absent_fit_v27 (audit and rollback). Emission already paid before that epoch is made up by MAKEUP (below).
ABSENT_FIT_RESCORE_ID = "2.7-absent-fit"


def absent_fit_rescore(con, now, table="pblocks"):
    if table != "pblocks" or not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone():
        return 0
    if meta(con, "absent_fit_v27") is not None:
        return 0
    old = []
    for pot in bx.POTS:
        for s_, cr, inf in con.execute(f"SELECT start, credits, info FROM {table} WHERE pot=? AND final=1 AND start>=?",
                                       (pot, PAY_FROM.get(pot, 0))).fetchall():
            info = json.loads(inf or "{}")
            if info.get("skipped") or (info.get("value_fn") or "loglinear") != "mixture" or (info.get("absent_fit") or "house") == D.ABSENT_FIT:
                continue
            old.append(dict(pot=pot, start=int(s_), start_utc=utc(s_), credits=json.loads(cr or "{}"), v_all=info.get("v_all"),
                            computed_at=info.get("computed_at")))
            con.execute(f"UPDATE {table} SET final=0 WHERE pot=? AND start=?", (pot, s_))
    meta(con, "absent_fit_v27", json.dumps(dict(id=ABSENT_FIT_RESCORE_ID, at_utc=utc(now), rule=D.ABSENT_FIT, blocks=old)))
    con.commit()
    print(f"{utc(time.time())} 2.7 absent fit: {len(old)} FINAL blocks marked for one rescore under the new rule", flush=True)
    return len(old)


# Make-up of the backdate (llm.txt 2.7). A one-time ledger {key: alpha owed} (the counterfactual 2.7 pay of every epoch
# before the first 2.7 epoch minus the pay those epochs made, positive part per registration, all pots) is loaded once from
# BX_DIR/makeup_v27.json into meta makeup_v27. Each epoch a share of at most MAKEUP_SHARE of the weight vector is paid to the
# registrations still owed, pro rata to what each is still owed; every other weight is scaled by (1 - share), so the
# vector still sums to 1 (100% distributed). Alpha per epoch = MAKEUP_ALPHA_PER_DAY (miner emission, public payouts feed)
# x the epoch's interval. Over-paid keys are not clawed back (that would be a debt outside the debt rule and the 1-nat
# entry cap); the make-up comes out of the whole distribution. A registration that is no longer registered is not paid.
MAKEUP_FILE = "makeup_v27.json"
MAKEUP_MAX_SHARE = 0.25        # at most this share of any epoch's weight vector goes to the make-up


def makeup_step(con, regs, w: dict, now: float):
    """Returns (weights with the make-up slice, record for latest.json or None). Mutates meta makeup_v27."""
    st = json.loads(meta(con, "makeup_v27") or "null")
    if st is None:
        f = BX_DIR / MAKEUP_FILE
        if not f.exists():
            return w, None
        led0 = json.loads(f.read_text())
        st = dict(id=led0["id"], loaded_utc=utc(now), share=min(MAKEUP_MAX_SHARE, float(led0["share"])), alpha_per_day=float(led0["alpha_per_day"]),
                  owed={k: float(v) for k, v in led0["owed_alpha"].items()}, paid={}, epochs=0, last=now, done_utc=None)
        meta(con, "makeup_v27", json.dumps(st)); con.commit()
        return w, dict(id=st["id"], share=0.0, paid_alpha=0.0, remaining_alpha=round(sum(st["owed"].values()), 6), loaded=True)
    rem = {k: v - st["paid"].get(k, 0.0) for k, v in st["owed"].items()}
    elig = {k: a for k, a in rem.items() if a > 1e-9 and tuple(json.loads(k)) in regs}
    alpha_ep = st["alpha_per_day"] * min(2 * EPOCH_EVERY, max(0.0, now - st["last"])) / 86400.0
    st["last"] = now
    if not elig or alpha_ep <= 0:
        if not any(a > 1e-9 for a in rem.values()) and st.get("done_utc") is None:
            st["done_utc"] = utc(now)
        meta(con, "makeup_v27", json.dumps(st)); con.commit()
        return w, dict(id=st["id"], share=0.0, paid_alpha=0.0, remaining_alpha=round(sum(max(0.0, a) for a in rem.values()), 6),
                       done_utc=st.get("done_utc"))
    tot = sum(elig.values()); budget = min(st["share"] * alpha_ep, tot); sh = budget / alpha_ep
    out = {k: (1.0 - sh) * x for k, x in w.items()}
    for k, a in elig.items():
        pay = budget * a / tot; kk = tuple(json.loads(k))
        out[kk] = out.get(kk, 0.0) + pay / alpha_ep
        st["paid"][k] = st["paid"].get(k, 0.0) + pay
    st["epochs"] += 1
    left = sum(max(0.0, v - st["paid"].get(k, 0.0)) for k, v in st["owed"].items())
    if left <= 1e-6 and st.get("done_utc") is None:
        st["done_utc"] = utc(now)
    meta(con, "makeup_v27", json.dumps(st)); con.commit()
    return out, dict(id=st["id"], share=round(sh, 6), paid_alpha=round(budget, 6), remaining_alpha=round(left, 6),
                     keys_paid=len(elig), done_utc=st.get("done_utc"))


# Published-column fit presence (red-team 2026-11-29, miner question on the 1h pot): from this time every block that is not
# final is scored with bx_density.PUB_MIN_FIT_SHARE; final blocks keep their credit (llm.txt 1.13, approved 2026-11-29).
PUB_MIN_FIT_FROM = _utc_s("2026-11-29T03:45:00Z")


# Spec sigma on rows without extracted forecasts (red-team 2026-11-29, miner repro of bx_pot_credit): rmeta keeps the
# sigma a round was extracted with, and the scorer used it for every rmeta round. On Hyperliquid rows (HYPE + eq_24h)
# extracted before the robust-settlement deploy (2026-11-26 ~18:39Z) that sigma is the old raw-grid value, 1.5-1.8x the
# section 4.1 value, and those rows stay in fit windows until the 2026-11-29T12:00Z blocks. From this time every block
# that is not final uses rmeta sigma only on rounds with extracted forecasts (their bins were made with it) and the
# section 4.1 sigma from the stored prices elsewhere; final blocks keep their credit (llm.txt 1.14, approved 2026-11-29,
# option A: open blocks only).
SPEC_SIGMA_FROM = _utc_s(os.environ.get("BX_SPEC_SIGMA_FROM") or "2026-11-29T18:20:00Z")


# Recent fit presence (red-team 2026-11-30, miner report gumen0391 on the 1h pot): from this time every block that is not
# final is scored with bx_density.RECENT_FIT_SHARE (a key's presence rate on the last 24 h of fit rows must be at
# least 1/2 of its rate on the whole fit window); final blocks keep their credit. llm.txt 1.17, approved by Jacob 2026-11-30.
RECENT_FIT_FROM = _utc_s(os.environ.get("BX_RECENT_FIT_FROM") or "2026-11-30T14:05:00Z")


def recent_fit_share(now: float) -> float:
    return D.RECENT_FIT_SHARE if RECENT_FIT_FROM is not None and now >= RECENT_FIT_FROM else 0.0


def spec_sigma(now: float) -> bool:
    return SPEC_SIGMA_FROM is not None and now >= SPEC_SIGMA_FROM


def min_fit_share(now: float) -> float:
    return D.MIN_FIT_SHARE if now >= MIN_FIT_FROM else 0.0


def pub_min_fit_share(now: float) -> float:
    return D.PUB_MIN_FIT_SHARE if now >= PUB_MIN_FIT_FROM else 0.0
WIDE = os.environ.get("BX_SHADOW_WIDE", "1") == "1"          # compute the widened-house shadow credit
BASE_FIT_S = 30 * 86400                                      # shadow house base fit window (>= 30 d, as available)
FIT_EVAL_MIN = 4.8                                           # shadow full-fit-window rule
HL_INFO = "https://api.hyperliquid.xyz/info"
HL_COIN = {"HYPE": "@107", "XAU": "xyz:GOLD", "NVDAX": "xyz:NVDA", "TSLAX": "xyz:TSLA", "AAPLX": "xyz:AAPL",   # = synth
           "GOOGLX": "xyz:GOOGL", "SP500": "xyz:SP500", "SPCX": "xyz:SPCX", "WTIOIL": "xyz:CL"}         # PriceDataProvider map


def utc(t): return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


DB_BUSY_TIMEOUT_S = 60
SYNC_PRICES_ATTEMPTS = 2


def db_locked(e):
    if not isinstance(e, sqlite3.OperationalError):
        return False
    code = getattr(e, "sqlite_errorcode", None)
    if code is not None and (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return True
    s = str(e).lower()
    return "database is locked" in s or "database table is locked" in s or "database schema is locked" in s


def rollback_pending(con):
    """Discard only uncommitted writes, releasing the writer lock before waiting or retrying."""
    con.rollback()


def db():
    BX_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(BX_DIR / "bx.sqlite", timeout=DB_BUSY_TIMEOUT_S)
    con.execute(f"PRAGMA busy_timeout = {int(DB_BUSY_TIMEOUT_S * 1000)}")   # journal mode is changed only by an explicit migration
    con.executescript("""
    CREATE TABLE IF NOT EXISTS rounds(asset TEXT, T INTEGER, uid INTEGER, hotkey TEXT, mu REAL, PRIMARY KEY(asset, T, uid));
    CREATE TABLE IF NOT EXISTS px(asset TEXT, minute INTEGER, price REAL, PRIMARY KEY(asset, minute));
    CREATE TABLE IF NOT EXISTS regs(key TEXT PRIMARY KEY, uid INTEGER, born REAL, d0 REAL, hotkeys TEXT, coldkey TEXT, reg_block INTEGER);
    CREATE TABLE IF NOT EXISTS swaps(at REAL, uid INTEGER, old TEXT, new TEXT);
    CREATE TABLE IF NOT EXISTS blocks(start INTEGER PRIMARY KEY, final INTEGER, computed_at TEXT, credits TEXT, info TEXT);
    CREATE TABLE IF NOT EXISTS epochs(at TEXT PRIMARY KEY, mode TEXT, chain_block INTEGER, weights TEXT, detail TEXT, P REAL, T_reg REAL);
    CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
    CREATE TABLE IF NOT EXISTS ens(comp TEXT, asset TEXT, T INTEGER, uid INTEGER, hotkey TEXT, n INTEGER, counts BLOB,
                                   src TEXT, PRIMARY KEY(comp, asset, T, uid));
    CREATE TABLE IF NOT EXISTS rmeta(comp TEXT, asset TEXT, T INTEGER, sigma REAL, status TEXT, PRIMARY KEY(comp, asset, T));
    CREATE TABLE IF NOT EXISTS pblocks(pot TEXT, start INTEGER, final INTEGER, computed_at TEXT, credits TEXT, info TEXT,
                                       PRIMARY KEY(pot, start));
    CREATE TABLE IF NOT EXISTS pblocks_wide(pot TEXT, start INTEGER, final INTEGER, computed_at TEXT, credits TEXT, info TEXT,
                                       PRIMARY KEY(pot, start));
    CREATE TABLE IF NOT EXISTS px1m(asset TEXT, minute INTEGER, price REAL, PRIMARY KEY(asset, minute));
    CREATE TABLE IF NOT EXISTS shadow_epochs(at TEXT PRIMARY KEY, detail TEXT);""")
    for t, col in (("regs", "ramp_start REAL"), ("pblocks", "seed TEXT"), ("pblocks", "matured INTEGER"),
                   ("pblocks_wide", "seed TEXT"), ("pblocks_wide", "matured INTEGER")):
        try:
            con.execute(f"ALTER TABLE {t} ADD COLUMN {col}")
        except sqlite3.OperationalError as e:
            if "duplicate column name" not in str(e).lower():
                con.close()
                raise
    return con


def meta(con, k, v=None):
    if v is None:
        r = con.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone(); return r[0] if r else None
    con.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, str(v)))


# ------------------------------------------------------------------ sync (read-only sources)
def _px(con, asset, lo_min, hi_min):
    """Scored prices (both competitions' grids) plus, on Hyperliquid venues, the 1-minute candle closes (px1m)."""
    out = {m: p for m, p in con.execute("SELECT minute, price FROM px WHERE asset=? AND minute BETWEEN ? AND ?", (asset, lo_min, hi_min))}
    if asset in THIN:
        out.update({m: p for m, p in con.execute("SELECT minute, price FROM px1m WHERE asset=? AND minute BETWEEN ? AND ?",
                                                 (asset, lo_min, hi_min))})
    return out


def _sigma(con, asset, T):
    """Realised 1 h vol at T from prices at or before T (robust trailing series on thin venues); None if not computable."""
    return bx_data.sigma_at(asset, _px(con, asset, T // 60 - bx.RV_MIN - 70, T // 60), T)


def _keep(comp, T):
    return on_stride(comp, T)


def extract_spool(con, comp, max_rounds=400):
    """Bin the counted ensemble of every new stride round in SPOOL/comp (read-only). One submission per hotkey per
    round: the endpoint's _counted.json when present, else the same rule (first accepted arrival)."""
    import zstandard, orjson
    dz = zstandard.ZstdDecompressor(); root = SPOOL / comp; n_done = 0; now = time.time()
    if not root.exists():
        return 0
    seen = {(a, T) for a, T in con.execute("SELECT asset, T FROM rmeta WHERE comp=? AND status != 'retry'", (comp,))}
    for tdir in sorted(root.iterdir()):
        if not tdir.name.isdigit() or not _keep(comp, int(tdir.name)) or int(tdir.name) > now - 60:
            continue
        T = int(tdir.name)
        for adir in tdir.iterdir():
            a = adir.name
            if (a, T) in seen or n_done >= max_rounds:
                continue
            sig = _sigma(con, a, T)
            if sig is None:
                late = now - T > (60 * 70 if comp == "1h" else 26 * 3600)
                con.execute("INSERT OR REPLACE INTO rmeta VALUES(?,?,?,?,?)", (comp, a, T, None, "no_sigma" if late else "retry"))
                continue
            try:
                counted = orjson.loads((adir / "_counted.json").read_bytes())
            except Exception:
                by_hk = {}
                for mf in adir.glob("*.meta.json"):
                    try:
                        m = orjson.loads(mf.read_bytes()); m["_stem"] = mf.name[:-len(".meta.json")]
                        by_hk.setdefault(m["hotkey"], []).append(m)
                    except Exception:
                        continue
                counted = {hk: pick_counted(v)["_stem"] for hk, v in by_hk.items() if pick_counted(v)}
            k = 0
            for hk, stem in counted.items():
                try:
                    m = orjson.loads((adir / f"{stem}.meta.json").read_bytes())
                    if m.get("format_validation") != "CORRECT":
                        continue
                    body = orjson.loads(dz.decompress((adir / f"{stem}.body.zst").read_bytes()))
                    c = D.counts_from_paths(body["simulation_output"][2:], sig, comp)
                    con.execute("INSERT OR REPLACE INTO ens VALUES(?,?,?,?,?,?,?,?)",
                                (comp, a, T, int(m["uid"]), hk, int(c[0].sum()), c.tobytes(), "spool")); k += 1
                except Exception as e:
                    if db_locked(e):
                        raise
                    print(f"{utc(time.time())} extract {comp} {a} {T} {hk[:8]}: {type(e).__name__}: {e}", flush=True)
            con.execute("INSERT OR REPLACE INTO rmeta VALUES(?,?,?,?,?)", (comp, a, T, sig, f"ok:{k}")); n_done += 1
    con.commit(); return n_done


def sync_rounds(con):
    """1h backfill from the r10 shadow's 200-path subsample for stride rounds the spool extraction did not get."""
    last = int(meta(con, "r10_rowid") or 0)
    src = sqlite3.connect(f"file:{R10_DB}?mode=ro", uri=True, timeout=30)
    rows = src.execute("SELECT rowid, start_time, asset, uid, hotkey, sub FROM fx WHERE rowid > ? ORDER BY rowid", (last,)).fetchall()
    src.close(); n = 0; now = time.time()
    for rid, T, a, u, hk, sub in rows:
        if not _keep("1h", T):
            last = rid; continue
        st = con.execute("SELECT status, sigma FROM rmeta WHERE comp='1h' AND asset=? AND T=?", (a, T)).fetchone()
        if st and st[0].startswith("ok") and (SPOOL / "1h" / str(T)).exists():
            last = rid; continue          # the spool extraction covers it (1000 paths)
        sig = st[1] if st and st[1] else _sigma(con, a, T)
        if sig is None:
            if now - T < 3 * 3600:
                break                     # prices not synced yet: retry from here next time
            last = rid; continue
        if con.execute("SELECT 1 FROM ens WHERE comp='1h' AND asset=? AND T=? AND uid=? AND src='spool'", (a, T, u)).fetchone() is None:
            c = D.counts_from_logret(np.frombuffer(sub, np.float32).reshape(-1, 4).astype(np.float64), sig, D.HORIZONS["1h"])
            con.execute("INSERT OR REPLACE INTO ens VALUES(?,?,?,?,?,?,?,?)", ("1h", a, T, u, hk, int(c[0].sum()), c.tobytes(), "r10"))
            n += 1
        if not st or not st[0].startswith("ok"):
            con.execute("INSERT OR REPLACE INTO rmeta VALUES(?,?,?,?,?)", ("1h", a, T, sig, "ok:r10"))
        last = rid
    meta(con, "r10_rowid", last); con.commit(); return n


def sync_prices(con):
    """Copy scored prices and advance px_rowid atomically. A locked attempt is rolled back and re-read from the
    committed cursor. If every attempt is locked, raise so the main loop retries later without advancing its timers."""
    for attempt in range(SYNC_PRICES_ATTEMPTS):
        src = None
        try:
            last = int(meta(con, "px_rowid") or 0)
            src = sqlite3.connect(f"file:{SCORES_DB}?mode=ro", uri=True, timeout=30)
            rows = src.execute("SELECT rowid, asset, grid_ts, price FROM prices WHERE rowid > ? AND competition IN ('1h', '24h') AND price IS NOT NULL",
                               (last,)).fetchall()
            mx = src.execute("SELECT MAX(rowid) FROM prices").fetchone()[0] or last
            src.close(); src = None
            con.executemany("INSERT OR IGNORE INTO px VALUES(?,?,?)", [(a, g // 60, p) for _, a, g, p in rows])
            meta(con, "px_rowid", mx); con.commit(); return len(rows)
        except Exception as e:
            rollback_pending(con)
            if not db_locked(e):
                raise
            print(f"{utc(time.time())} sync prices: {type(e).__name__}: {e}; rolled back "
                  f"(attempt {attempt + 1}/{SYNC_PRICES_ATTEMPTS})", flush=True)
            if attempt + 1 == SYNC_PRICES_ATTEMPTS:
                raise
        finally:
            if src is not None:
                src.close()
        time.sleep(2 * (attempt + 1))


def sync_hl_1m(con, now=None, back_s=4 * 86400):
    """Public Hyperliquid 1-minute candle closes for the thin venues (read-only HTTP; writes only px1m in BX_DIR)."""
    import urllib.request
    now = now or time.time(); n = 0
    for a, coin in HL_COIN.items():
        last = con.execute("SELECT MAX(minute) FROM px1m WHERE asset=?", (a,)).fetchone()[0]
        start = int(max((last or 0) + 1, (now - back_s) // 60)) * 60_000; end = int(now // 60 - 2) * 60_000
        while start < end:
            stop = min(end, start + 4999 * 60_000)
            req = urllib.request.Request(HL_INFO, data=json.dumps({"type": "candleSnapshot", "req": {"coin": coin, "interval": "1m",
                                         "startTime": start, "endTime": stop}}).encode(), headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    rows = json.loads(r.read())
            except Exception as e:
                print(f"{utc(time.time())} hl 1m {a}: {type(e).__name__}: {e}", flush=True); break
            rows = [(a, int(c["t"]) // 60_000, float(c["c"])) for c in rows if int(c["t"]) // 60_000 <= stop // 60_000 - 1]
            con.executemany("INSERT OR IGNORE INTO px1m VALUES(?,?,?)", rows); n += len(rows)
            start = stop
    con.commit(); return n


class ChainSeedSource(bx.SeedSource):
    """Read-only: hash of the first finney block with timestamp > t (binary search on Timestamp.Now). Cached in meta."""

    def __init__(self, con):
        self.con = con; self.st = None; self.net = None

    def block_hash_after(self, t):
        key = f"seedhash:{int(t)}"; c = meta(self.con, key)
        if c:
            return bytes.fromhex(c)
        if t > time.time() - 60:
            return None
        for net in (CHAIN, config.FALLBACK_CHAIN):  # lite nodes discard state after ~256 blocks; archive has it all
            try:
                hb = self._search(t, net)
            except Exception as e:
                print(f"{utc(time.time())} seed chain read failed ({net}): {type(e).__name__}: {str(e)[:160]}", flush=True)
                self.close(); continue
            if hb is not None:
                meta(self.con, key, hb.hex()); self.con.commit()
            return hb
        return None

    def _search(self, t, net):
        import bittensor as bt
        if self.st is None or self.net != net:
            self.close(); self.st = bt.Subtensor(network=net); self.net = net
        sub = self.st.substrate
        ts = lambda n: int(getattr(sub.query("Timestamp", "Now", block_hash=sub.get_block_hash(n)), "value", 0)) / 1000
        hi = int(self.st.get_current_block())
        if ts(hi) <= t:
            return None
        lo = max(1, hi - int((time.time() - t) / 12) - 600)
        while ts(lo) > t:
            lo = max(1, lo - 3600)
        while hi - lo > 1:                       # invariant: ts(lo) <= t < ts(hi)
            mid = (lo + hi) // 2
            if ts(mid) > t: hi = mid
            else: lo = mid
        h = sub.get_block_hash(hi)
        return bytes.fromhex(h[2:] if h.startswith("0x") else h)

    def close(self):
        try:
            if self.st is not None: self.st.close()
        except Exception:
            pass
        self.st = None


def chain_reads():
    """Read-only: BlockAtRegistration for every UID and the current registration price. None on any failure."""
    st = None
    try:
        import bittensor as bt
        st = bt.Subtensor(network=CHAIN)
        r = st.substrate.query_map("SubtensorModule", "BlockAtRegistration", [NETUID])
        blocks = {int(getattr(k, "value", k)): int(getattr(v, "value", v)) for k, v in r}
        price = float(st.recycle(NETUID))
        return blocks, price
    except Exception as e:
        print(f"{utc(time.time())} chain read failed: {type(e).__name__}: {e}", flush=True)
        return None, None
    finally:
        try:
            if st is not None: st.close()      # one websocket per read; never accumulate connections
        except Exception:
            pass


class Ledger:
    """Registration tracker persisted in bx.sqlite."""

    def __init__(self, con):
        self.con = con; self.t = bx.RegistrationTracker(); self.hk2key = {}
        # The registration a uid currently tracks is the one with the highest chain registration block (rows without
        # a block, from before blocks were known, last). Not ORDER BY born: the launch grandfather lowers born, which
        # made an older registration look newer on restart and re-created the current one with a fresh ramp.
        for key, uid, born, d0, hks, ck, rb, rs in con.execute(
                "SELECT key, uid, born, d0, hotkeys, coldkey, reg_block, ramp_start FROM regs "
                "ORDER BY reg_block IS NULL, reg_block, born"):
            d0 = json.loads(d0) if isinstance(d0, str) else (d0 or 0.0)
            k = tuple(json.loads(key)); reg = bx.Registration(k, uid, born, d0, json.loads(hks), rs)
            self.t.regs[k] = reg; self.t.by_uid[uid] = (reg, ck, rb)
            for h in reg.hotkeys: self.hk2key[(uid, h)] = k
        self.carry = {}; self.carry_done = {}; self.carry_alias = {}
        self._load_carryover()
        self._apply_carryover_loaded()

    def observe(self, uid, hk, ck, rb, now, P, T_reg):
        n_sw = len(self.t.swaps)
        reg = self._carryover(uid, hk, ck, rb, now)
        if reg is None:
            reg = self.t.observe(uid, hk, ck, rb, now, P, T_reg)
        self.hk2key[(uid, hk)] = reg.key
        for s in self.t.swaps[n_sw:]:
            self.con.execute("INSERT INTO swaps VALUES(?,?,?,?)", (s["at"], s["uid"], s["old"], s["new"]))
        _, ck2, rb2 = self.t.by_uid[uid]
        self.con.execute("INSERT OR REPLACE INTO regs(key, uid, born, d0, hotkeys, coldkey, reg_block, ramp_start) VALUES(?,?,?,?,?,?,?,?)",
                         (json.dumps(list(reg.key)), uid, reg.born, json.dumps(reg.d0), json.dumps(reg.hotkeys), ck2, rb2, reg.ramp_start))


    # ---- 2.31 prune carryover (explicit list sn50/prune_carryover.json) ----
    def _load_carryover(self):
        """Reads the closed carryover list. A missing or unreadable file means no carryover (logged, never fatal)."""
        path = pathlib.Path(os.environ.get("BX_PRUNE_CARRYOVER", str(pathlib.Path(__file__).with_name("prune_carryover.json"))))
        try:
            doc = json.loads(path.read_text())
        except FileNotFoundError:
            return
        except Exception as e:
            print(f"{utc(time.time())} prune carryover list unreadable ({type(e).__name__}); no carryover", flush=True)
            return
        for e in doc.get("entries", []):
            try:
                hk = str(e["hotkey"]); key = tuple(e["old_key"])
                self.carry[hk] = dict(hotkey=hk, coldkey=str(e["coldkey"]), old_key=key, old_reg_block=int(e["old_reg_block"]),
                                      pruned_block=int(e["pruned_block"]), pruned_uid=int(e["pruned_uid"]))
            except Exception as ex:
                print(f"{utc(time.time())} prune carryover entry skipped ({type(ex).__name__})", flush=True)

    def _carry_rows(self):
        return {tuple(json.loads(k)): (uid, rb) for k, uid, rb in self.con.execute("SELECT key, uid, reg_block FROM regs")}

    def _carry_used(self, e):
        return self.con.execute("SELECT 1 FROM meta WHERE k=?", ("prune_carryover:" + e["hotkey"],)).fetchone() is not None

    def _carry_eligible(self, e, rows=None):
        """The old registration exists and this entry has not been used yet (one carryover per listed hotkey). A fresh
        registration of the hotkey recorded before this rule ran does not block it: it is linked instead."""
        return e["old_key"] in self.t.regs and not self._carry_used(e)

    def _carry_link(self, e, uid, hk, ck, rb, fresh_key=None):
        """Make the old registration the current registration of uid (registered at rb), on any uid."""
        old = self.t.regs[e["old_key"]]
        old.uid = int(uid)
        if hk not in old.hotkeys:
            old.hotkeys.append(hk)
        self.t.by_uid[uid] = (old, ck, rb)
        self.hk2key[(uid, hk)] = old.key
        self.carry_done[e["hotkey"]] = dict(uid=int(uid), reg_block=rb, fresh_key=fresh_key)
        if fresh_key is not None:
            self.carry_alias[fresh_key] = old.key
        self.con.execute("INSERT OR REPLACE INTO regs(key, uid, born, d0, hotkeys, coldkey, reg_block, ramp_start) VALUES(?,?,?,?,?,?,?,?)",
                         (json.dumps(list(old.key)), int(uid), old.born, json.dumps(old.d0), json.dumps(old.hotkeys), ck, rb, old.ramp_start))
        self.con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", ("prune_carryover:" + hk, json.dumps(dict(
            old_key=list(old.key), uid=int(uid), reg_block=rb, fresh_key=list(fresh_key) if fresh_key is not None else None,
            pruned_block=e["pruned_block"]))))
        print(f"{utc(time.time())} prune carryover: {hk} continues registration {list(old.key)} at uid {uid} reg_block {rb}", flush=True)
        return old

    def _carryover(self, uid, hk, ck, rb, now):
        """Before the normal tracker: a listed hotkey registered again after its prune continues its pre-prune
        registration (same key, born, ramp_start and d0; no new entry debt). Returns that registration or None."""
        e = self.carry.get(hk)
        if e is None or rb is None or rb <= e["pruned_block"] or ck != e["coldkey"]:
            return None
        done = self.carry_done.get(hk)
        if done is not None:
            if done["reg_block"] == rb:
                old = self.t.regs[e["old_key"]]
                if old.uid != uid:          # moved to another uid by a later registration of the same hotkey: follow it
                    old.uid = int(uid)
                self.t.by_uid[uid] = (old, ck, rb)
                return old
            return None                     # used once; a later registration of the hotkey is a new registration
        cur = self.t.by_uid.get(uid)
        if cur is not None and cur[0].key == e["old_key"]:
            return None
        rows = self._carry_rows()
        if not self._carry_eligible(e, rows):
            return None
        fresh_key = None
        if cur is not None and cur[2] == rb and hk in cur[0].hotkeys:
            fresh_key = cur[0].key          # already recorded as a fresh registration (before this rule ran)
        return self._carry_link(e, uid, hk, ck, rb, fresh_key)

    def _apply_carryover_loaded(self):
        """On load: restore carryover links recorded earlier, link a listed hotkey that came back before this rule ran,
        and map the uids/keys involved onto the old registration."""
        if not self.carry:
            return
        rows = self._carry_rows()
        current_keys = {r.key for r, _, _ in self.t.by_uid.values()}
        for hk, e in self.carry.items():
            old = self.t.regs.get(e["old_key"])
            if old is None:
                continue
            rec = self.con.execute("SELECT v FROM meta WHERE k=?", ("prune_carryover:" + hk,)).fetchone()
            linked = None
            if rec:
                d = json.loads(rec[0]); linked = (d["uid"], d["reg_block"])
                fk = tuple(d["fresh_key"]) if d.get("fresh_key") is not None else None
            else:
                fk = None
                for uid, (reg, ck, rb) in self.t.by_uid.items():
                    if reg.key != e["old_key"] and hk in reg.hotkeys and ck == e["coldkey"] and rb is not None and rb > e["pruned_block"]:
                        if self._carry_eligible(e, rows):
                            self._carry_link(e, uid, hk, ck, rb, reg.key)
                            linked = (uid, rb); fk = reg.key
                        break
            if linked is None:
                continue
            uid, rb = linked
            self.carry_done[hk] = dict(uid=int(uid), reg_block=rb, fresh_key=fk)
            ck = self.t.by_uid.get(uid, (None, e["coldkey"], None))[1]
            old.uid = int(uid)
            self.t.by_uid[uid] = (old, ck, rb)
            self.hk2key[(uid, hk)] = old.key
            if fk is not None:
                self.carry_alias[fk] = old.key
        # forecasts submitted by the pruned registration carry its old uid
        for hk, e in self.carry.items():
            if e["old_key"] in self.t.regs:
                self.hk2key[(e["pruned_uid"], hk)] = e["old_key"]
        for fk, ok in self.carry_alias.items():
            for (u, h), k in list(self.hk2key.items()):
                if k == fk:
                    self.hk2key[(u, h)] = ok
        del current_keys


def latest_snapshot():
    for day in sorted(METAGRAPH_DIR.glob("*"), reverse=True)[:2]:
        for f in sorted(day.glob("*.json"), reverse=True):
            try: return json.loads(f.read_text())
            except Exception: continue
    return {"hotkeys": {}}


def sync_regs(con, led: Ledger, now, P, T_reg, regblocks):
    snap = latest_snapshot()
    obs = [(v["uid"], h, v.get("coldkey"), (regblocks or {}).get(v["uid"])) for h, v in snap.get("hotkeys", {}).items()]
    try:
        for h, v in json.loads(TEST_ALLOWLIST.read_text()).items():   # TEST MODE pool (not on chain)
            if v.get("role") != "loadtest": obs.append((v["uid"], h, "TEST", 0))
    except Exception:
        pass
    for uid, h, ck, rb in obs:
        led.observe(int(uid), h, ck, rb, now, P if now >= LEDGER_START else None, T_reg)
    con.commit()
    return {k: r for k, r in led.t.current().items()}


# ------------------------------------------------------------------ scoring
def panel(con, led: Ledger, pot, since, until=None, mixture=False, spec_sig=False):
    """Player-independent rows: every stride round of every pot asset (on the competition grid) with a price and a house
    sigma in [since, until], whether or not anyone submitted. Rounds that were extracted keep the sigma their bins were
    computed with (rmeta); the others compute it from the same price series. spec_sig (SPEC_SIGMA_FROM): only rounds
    with at least one extracted forecast (ens row) keep the rmeta sigma."""
    from sn50 import config as Cfg
    comp = POT_COMP[pot]; assets = POT_ASSETS[pot]; q = ",".join("?" * len(assets))
    until = int(until or time.time())
    subs, meta_, px = {}, {}, {}
    for a in assets:
        px[a] = _px(con, a, since // 60 - bx.RV_MIN - 70, until // 60 + 1500)
    dv = {c: DvolSeries.load_dir(BX_DIR, c) for c in ("BTC", "ETH")}
    has_ens = (" AND EXISTS (SELECT 1 FROM ens e WHERE e.comp = rmeta.comp AND e.asset = rmeta.asset AND e.T = rmeta.T)"
               if spec_sig else "")
    sig0 = {(a, T): sg for a, T, sg in con.execute(
        f"SELECT asset, T, sigma FROM rmeta WHERE comp=? AND T >= ? AND sigma IS NOT NULL AND asset IN ({q}){has_ens}",
        (comp, since, *assets))}
    stride = STRIDE_S[comp]
    for a in assets:
        P = px[a]
        if not P:
            continue
        lo_m, hi_m = min(P), max(P)
        hp = bx_data.robust_trailing(P, lo_m, hi_m) if a in THIN else P
        d = dv.get(DVOL_CCY.get(a) or "")
        t0 = (since // stride) * stride
        for base in range(t0, min(until, hi_m * 60) + 1, stride):
            for T in range(base, base + bx_data.STRIDE_WIN_S[comp], 60):
                if T < since or not Cfg.on_grid(comp, a, T) or not on_stride(comp, T):
                    continue
                s_, h = bx.house_row(hp, T // 60, d.at(bx.dvol_asof_ms(T)) if d is not None else None)
                if h is None:
                    continue
                meta_[(a, T)] = (sig0.get((a, T), s_), h[1:])
    H = len(D.HORIZONS[comp])
    for a, T, u, hk, c in con.execute(f"SELECT asset, T, uid, hotkey, counts FROM ens WHERE comp=? AND T >= ? AND asset IN ({q})",
                                      (comp, since - bx_data.POOL_MAX_LAG_S, *assets)):
        if not on_stride(comp, T):
            continue
        k = led.hk2key.get((u, hk)) or (u, "unmapped")
        subs.setdefault((a, T), {})[k] = np.frombuffer(c, np.uint16).reshape(H, D.B)
    return DensityPanel(comp, subs, meta_, px, mixture=mixture)


def score_blocks(con, led, now, table="pblocks", spec=None, seeds=None):
    """Per pot: compute every block whose outcomes are not complete yet (each epoch) and each matured block again only
    when its Banzhaf seed changes (post-end chain hash -> final chain hash after block end + publication delay).
    A block is final when its outcomes are complete AND its seed is final. Returns {pot: {block_start: {key: nats}}}.
    table 'pblocks' = live credit; 'pblocks_wide' = shadow widened house (spec = D.WIDE)."""
    out = {}
    if table == "pblocks":
        apply_final_overrides(con, now, table)   # 2.2: one-time operator override of one FINAL block (idempotent)
        absent_fit_rescore(con, now, table)      # 2.7: one-time rescore of the paid FINAL blocks under the absent fit row rule
    for pot in bx.POTS:
        comp = POT_COMP[pot]
        nco = max(D.NCO, D.NCO_MIN)   # red-team 2026-11-30: a change of the coalition sample size rescores non-final blocks once
        state = {s_: (f, sd, mt, (json.loads(inf or "{}").get("min_fit_share", 0.0), json.loads(inf or "{}").get("pub_min_fit_share", 0.0),
                                  bool(json.loads(inf or "{}").get("spec_sigma", False)), int(json.loads(inf or "{}").get("nco", nco)),
                                  json.loads(inf or "{}").get("recent_fit_share", 0.0),
                                  float(json.loads(inf or "{}").get("lam_pub", D.LAM)),    # blocks scored before the pub ridge have no lam_pub: LAM
                                  D.value_rule(json.loads(inf or "{}").get("value_fn") or "loglinear",   # 2.0: blocks scored before have the log-linear blend
                                               json.loads(inf or "{}").get("mix_iters") or [],
                                               json.loads(inf or "{}").get("absent_fit") or "house"),   # 2.7: blocks scored before: house
                                  float(json.loads(inf or "{}").get("thin_eval_share", 0.0))))   # 2.2: blocks scored before have none
                 for s_, f, sd, mt, inf in con.execute(f"SELECT start, final, seed, matured, info FROM {table} WHERE pot=?", (pot,))}
        mfs = min_fit_share(now); pmfs = pub_min_fit_share(now); ssg = spec_sigma(now); rfs = recent_fit_share(now)
        first = con.execute("SELECT MIN(T) FROM rmeta WHERE comp=? AND sigma IS NOT NULL", (comp,)).fetchone()[0]
        if first is None:
            out[pot] = {}; continue
        b = (first // bx.BLOCK_S + 1) * bx.BLOCK_S
        cur = (now // bx.BLOCK_S) * bx.BLOCK_S
        pan = None
        while b <= cur:
            matured = int(now >= b + bx.BLOCK_S + MATURE_S[comp])
            f0, sd0, mt0, rules0 = state.get(b, (0, None, 0, (0.0, 0.0, False, nco, 0.0, D.LAM_PUB, D.value_rule(), D.THIN_EVAL_SHARE)))
            seed, kind = bx.block_seed(pot, b, seeds)
            if not f0 and not (mt0 and sd0 == kind and rules0 == (mfs, pmfs, ssg, nco, rfs, D.LAM_PUB, D.value_rule(), D.THIN_EVAL_SHARE)):   # a non-final block is rescored when a rule turns on
                if pan is None:
                    lb = bx.FIT_S + bx_data.POOL_MAX_LAG_S if spec is None else max(BASE_FIT_S, bx.FIT_S + bx_data.POOL_MAX_LAG_S)
                    lb = max(lb, max(w[0] for w in bx_data.H0_BASE_WIN_S.values()))   # 2.14: covers the H0 window (10 d = lb: no change)
                    pan = panel(con, led, pot, max(first, b - lb) - bx.BLOCK_S, now, mixture=spec is not None, spec_sig=ssg)
                t = time.time()
                kw = {} if spec is None else dict(spec=spec, base_fit_s=BASE_FIT_S, min_fit_eval=FIT_EVAL_MIN)
                if mfs:
                    kw["min_fit_share"] = mfs
                if pmfs:
                    kw["pub_min_fit_share"] = pmfs
                if rfs:
                    kw["recent_fit_share"] = rfs
                bw = bx_data.h0_base_win(pot, b) if spec is None else None   # 2.14: 24h_crypto blocks from H0_WIN_FROM
                if bw is not None:
                    kw["base_win"] = bw
                c, info = pan.block(b, np.random.default_rng(seed), **kw)
                info["seconds"] = round(time.time() - t, 2); info["seed_kind"] = kind; info["min_fit_share"] = mfs
                info["pub_min_fit_share"] = pmfs; info["spec_sigma"] = ssg; info["recent_fit_share"] = rfs
                info["thin_eval_share"] = D.THIN_EVAL_SHARE   # 2.2 (block_credit applies it; recorded here for the rescore rule)
                final = int(matured and kind == "final")
                if info.get("skipped") and not matured:   # not enough data yet: drop any earlier provisional credit
                    con.execute(f"DELETE FROM {table} WHERE pot=? AND start=?", (pot, b)); con.commit()
                if not info.get("skipped") or matured:
                    con.execute(f"INSERT OR REPLACE INTO {table}(pot, start, final, computed_at, credits, info, seed, matured) VALUES(?,?,?,?,?,?,?,?)",
                                (pot, b, final, utc(now), json.dumps({json.dumps(list(k)): v for k, v in c.items()}), json.dumps(info),
                                 kind, matured))
                    con.commit()
            b += bx.BLOCK_S
        out[pot] = {s_: {tuple(json.loads(k)): v for k, v in json.loads(cj).items()}
                    for s_, cj, inf in con.execute(f"SELECT start, credits, info FROM {table} WHERE pot=?", (pot,))
                    if not json.loads(inf or "{}").get("skipped")}
    return out


def answer_presence(con, led, regs, now, win_s=None):
    """2.9 keep-alive presence: {pot: {key: share}} = counted (extracted) forecasts of the registration on the pot's rounds
    (rmeta rows of the pot's assets) with T in [max(now - win_s, first seen), now), over the number of such rounds.
    A round nobody answered has no rmeta row and does not count against anyone."""
    win_s = int(win_s or bx.WIN_S); t0 = int(now) - win_s
    out = {}
    for pot in bx.POTS:
        comp = POT_COMP[pot]; assets = POT_ASSETS[pot]; q = ",".join("?" * len(assets))
        rounds = sorted(T for (T,) in con.execute(
            f"SELECT T FROM rmeta WHERE comp=? AND T >= ? AND T < ? AND asset IN ({q})", (comp, t0, int(now), *assets)))
        rs = np.array(rounds, dtype=float)
        mine = {}
        for u, hk, T in con.execute(f"SELECT uid, hotkey, T FROM ens WHERE comp=? AND T >= ? AND T < ? AND asset IN ({q})",
                                    (comp, t0, int(now), *assets)):
            k = led.hk2key.get((u, hk))
            if k is not None and k in regs:
                mine.setdefault(k, []).append(T)
        d = {}
        for k, ts in mine.items():
            lo = max(t0, regs[k].born)
            den = int((rs >= lo).sum())
            if den > 0:
                d[k] = min(1.0, sum(1 for T in ts if T >= lo) / den)
        out[pot] = d
    return out


def preview_submitters(con, led, before):
    """Registration keys with at least one counted (extracted) forecast with round start before `before`."""
    keys = set()
    for u, hk in con.execute("SELECT DISTINCT uid, hotkey FROM ens WHERE T < ?", (before,)):
        k = led.hk2key.get((u, hk))
        if k is not None:
            keys.add(k)
    return keys


def first_submissions(con, led, since):
    """{key: first counted round start >= since}."""
    out = {}
    for u, hk, t in con.execute("SELECT uid, hotkey, MIN(T) FROM ens WHERE T >= ? GROUP BY uid, hotkey", (since,)):
        k = led.hk2key.get((u, hk))
        if k is not None:
            out[k] = min(out.get(k, float("inf")), float(t))
    return out


def shadow_outputs(con, led, now, regs, credits_live, mode, seeds):
    """SHADOW ONLY: gate on live credit, widened-house credit, gate on widened credit. Never touches latest.json."""
    det = {"at_utc": utc(now), "mode": mode, "dry_run": True, "shadow_only": True, "pots": {}}
    t0 = time.time()
    wide = score_blocks(con, led, now, table="pblocks_wide", spec=D.WIDE, seeds=seeds) if WIDE else {}
    det["wide_seconds"] = round(time.time() - t0, 2)
    if mode == "launch":
        wide = {p: {b: c for b, c in cr.items() if bx.launch_block_included(b, LEDGER_START)} for p, cr in wide.items()}
    vec_g, vec_gw = {}, {}
    for pot, share in bx.POTS.items():
        wg, ig = bx_gate.gate_weights(regs, credits_live.get(pot, {}), now, pot)
        d = dict(gate_live=dict(unpaid=ig["unpaid"], passed=[list(k) for k in ig["passed"]], blocks=ig["blocks"], t_max=ig.get("t_max"),
                                escrow_release=round(sum((ig.get("escrow_release") or {}).values()), 6)))
        for k, x in wg.items():
            vec_g[str(regs[k].uid)] = vec_g.get(str(regs[k].uid), 0.0) + share * x
        if WIDE:
            cw = wide.get(pot, {})
            wgw, igw = bx_gate.gate_weights(regs, cw, now, pot)
            for k, x in wgw.items():
                vec_gw[str(regs[k].uid)] = vec_gw.get(str(regs[k].uid), 0.0) + share * x
            tot = lambda cr: {b: round(sum(c.values()), 4) for b, c in sorted(cr.items())}
            pos = lambda cr: round(sum(max(0.0, sum(c.get(k, 0.0) for c in cr.values())) for k in regs), 4)
            d.update(gate_wide=dict(unpaid=igw["unpaid"], passed=[list(k) for k in igw["passed"]], blocks=igw["blocks"]),
                     sum_credit_by_block_live=tot(credits_live.get(pot, {})), sum_credit_by_block_wide=tot(cw),
                     positive_cum_credit_live=pos(credits_live.get(pot, {})), positive_cum_credit_wide=pos(cw))
        det["pots"][pot] = d
    srt = lambda v: dict(sorted(((u, x) for u, x in v.items() if x > 0), key=lambda kv: -kv[1]))
    det["weights_by_uid_gate_live"] = srt(vec_g); det["sink_gate_live"] = round(1 - sum(vec_g.values()), 6)
    if WIDE:
        det["weights_by_uid_gate_wide"] = srt(vec_gw); det["sink_gate_wide"] = round(1 - sum(vec_gw.values()), 6)
    con.execute("INSERT OR REPLACE INTO shadow_epochs VALUES(?,?)", (utc(now), json.dumps(det))); con.commit()
    (BX_DIR / "shadow_latest.json").write_text(json.dumps(det, indent=1))
    return det


def matured_credits(credits: dict, now: float) -> dict:
    """{pot: {block_start: {key: nats}}} -> same, matured blocks only (every round's longest horizon priced: 1h block end
    + 2 h, 24h block end + 26 h)."""
    return {p: {b: c for b, c in cr.items() if now >= b + bx.BLOCK_S + MATURE_S[POT_COMP[p]]} for p, cr in credits.items()}


def pay_credits(credits: dict, now: float):
    """Red-team 2026-11-28: open blocks were paid on whatever rows had settled (in the 24 h pots only the 5 / 30 / 180 min
    rows, a handful of rows just after a block opened, and the predictable 'fallback' Banzhaf seed). The matured-only rule
    is active once now >= PAY_MATURED_ONLY_FROM AND at least one 24h pot has a matured block with credit (a block with
    players); until then every scored block is paid as before. Returns (credits to pay, active)."""
    if now < PAY_MATURED_ONLY_FROM:
        return credits, False
    m = matured_credits(credits, now)
    if not any(c for p, cr in m.items() if POT_COMP[p] == "24h" for c in cr.values()):
        return credits, False
    return m, True


def epoch(con, led, now, T_reg, seeds=None, shadow=True):
    credits = score_blocks(con, led, now, seeds=seeds)
    regs = led.t.current()
    mode = "launch" if now >= LEDGER_START else "preview"
    if mode == "launch":
        if meta(con, "launch_init") is None:
            # Entry debt per pot d0 = min(cap, ln(2 K P_pot / T)) applies to registrations WITHOUT positive cumulative
            # preview credit in that pot.
            P0 = json.loads(meta(con, "P_by_pot") or "{}")
            for k, r in regs.items():
                d0 = {}
                for pot, cr in credits.items():
                    pre = sum(c.get(k, 0.0) for b, c in cr.items() if b < LEDGER_START)
                    d0[pot] = 0.0 if pre > 0 else bx.entry_debt(P0.get(pot), T_reg, K=len(bx.POTS))
                r.d0 = d0
                con.execute("UPDATE regs SET d0=? WHERE key=?", (json.dumps(d0), json.dumps(list(k))))
            meta(con, "launch_init", json.dumps(dict(at=utc(now), P_by_pot=P0, T_reg=T_reg, d0_cap=bx.D0_CAP)))
        if meta(con, "launch_ramp_v2") is None:
            # Launch ramp (red-team B3 fix): full ramp only for registrations present at launch that submitted during
            # preview; every other one ramps from its first counted submission.
            pre = preview_submitters(con, led, LEDGER_START)
            how = bx.launch_grandfather(regs, pre, first_submissions(con, led, LEDGER_START), LEDGER_START)
            for k, r in regs.items():
                con.execute("UPDATE regs SET born=?, ramp_start=? WHERE key=?", (r.born, r.ramp_start, json.dumps(list(k))))
            meta(con, "launch_ramp_v2", json.dumps(dict(at=utc(now), full=sum(v == "full" for v in how.values()), from_first_sub=sum(v != "full" for v in how.values()))))
        waiting = [k for k, r in regs.items() if r.ramp_start is not None and not np.isfinite(r.ramp_start)]
        if waiting:
            fs = first_submissions(con, led, LEDGER_START)
            for k in waiting:
                if k in fs:
                    regs[k].ramp_start = fs[k]
                    con.execute("UPDATE regs SET ramp_start=? WHERE key=?", (fs[k], json.dumps(list(k))))
        credits = {p: {b: c for b, c in cr.items() if bx.launch_block_included(b, LEDGER_START)} for p, cr in credits.items()}
    credits, matured_only = pay_credits(credits, now)
    credits = pay_from_filter(credits)
    # 2.24 security hotfix, hardened in 2.25: shifted-copy straddles. Pay-time only: keys whose forecasts are the same
    # shape moved up or down on a block of the trailing window (C_centered < 0.40 on at least a quarter of a block of
    # common rows without open-bin mass, mean |median difference| >= 0.15) are pooled, and the pool is shared by the
    # members' own positive claims. Coldkey-agnostic; departed keys are dropped before grouping. Stored block credits
    # are not modified. A failure is recorded in latest.json and in the epoch record (never silent).
    straddle = {"rule": bx_straddle.RULE_VERSION, "clusters": {}, "shares": {}, "errors": {}}
    try:
        credits, straddle = bx_straddle.apply_pay_time(con, credits, regs, now, led.hk2key, POT_COMP, POT_ASSETS,
                                                       debt_from=NO_DEBT_BEFORE, d0_from=NO_ENTRY_DEBT_BEFORE,
                                                       matured_window=matured_only)
    except Exception as e:
        if db_locked(e):
            raise
        traceback.print_exc()
        straddle["errors"]["*"] = f"{type(e).__name__}: {e}"[:500]
    reprice = json.loads(meta(con, "d0_reprice_v24") or "null")
    if mode == "launch" and reprice is None and T_reg:
        # 2.4 one-time entry debt reprice with this epoch's 2.0 P (no carry passed: no state changes in this pass)
        _, _, P2, _ = bx.pooled_weights(regs, credits, now, pot_3d=POT_3D, debt_from=NO_DEBT_BEFORE, d0_from=NO_ENTRY_DEBT_BEFORE,
                                        matured_window=matured_only)
        rep = bx.reprice_entry_debt(regs, P2, T_reg, REPRICE_D0_FROM, now)
        for k, (_, new) in rep.items():
            con.execute("UPDATE regs SET d0=? WHERE key=?", (json.dumps(new), json.dumps(list(k))))
        reprice = dict(at_utc=utc(now), born_from_utc=utc(REPRICE_D0_FROM), born_before_utc=utc(now), P_by_pot=P2,
                       T_reg=T_reg, d0_cap=bx.D0_CAP, n=len(rep),
                       regs={json.dumps(list(k)): dict(uid=regs[k].uid, before=o, after=n) for k, (o, n) in rep.items()})
        meta(con, "d0_reprice_v24", json.dumps(reprice))
    st = json.loads(meta(con, "pot_carry") or "{}")
    if st.get("mode") != mode or st.get("unpaid") != bx.UNPAID_MODE:   # the carry ledger restarts at launch / mode change
        st = {"mode": mode, "unpaid": bx.UNPAID_MODE, "last": None, "pots": {}, "epochs": 0, "all_empty": 0}
    carry = {p: bx.PotCarry.from_json(st["pots"][p]) if p in st["pots"] else bx.PotCarry() for p in bx.POTS}
    dt_blocks = min(2 * EPOCH_EVERY, now - st["last"]) / bx.BLOCK_S if st.get("last") else EPOCH_EVERY / bx.BLOCK_S
    presence = answer_presence(con, led, regs, now) if mode == "launch" else None   # 2.9 keep-alive for full answerers
    w, dets, Ps, pinfo = bx.pooled_weights(regs, credits, now, pot_3d=POT_3D, carry=carry, dt_blocks=dt_blocks,
                                         debt_from=NO_DEBT_BEFORE, d0_from=NO_ENTRY_DEBT_BEFORE, presence=presence,
                                         matured_window=matured_only)
    ka_info = {p: dict(trail=sum(1 for r in d.values() if r.get("keepalive") == "trail"),
                       answered=sum(1 for r in d.values() if r.get("keepalive") == "answered"),
                       share=round(min(bx.DUST, bx.KEEPALIVE_MAX * sum(1 for r in d.values() if r.get("keepalive"))), 6)) for p, d in dets.items()}
    st["epochs"] = st.get("epochs", 0) + 1; st["all_empty"] = st.get("all_empty", 0) + int(pinfo["all_pots_empty"])
    meta(con, "pot_carry", json.dumps({"mode": mode, "unpaid": bx.UNPAID_MODE, "last": now, "epochs": st["epochs"],
                                       "all_empty": st["all_empty"], "pots": {p: c.to_json() for p, c in carry.items()}}))
    mk = None
    if mode == "launch":
        w, mk = makeup_step(con, regs, w, now)    # 2.7 backdate make-up (no-op without a ledger)
    vec = {}
    for k, x in w.items():
        vec[str(regs[k].uid)] = vec.get(str(regs[k].uid), 0.0) + x
    # Bind each paid UID to the registration from which its payout was calculated.
    recipients = {}
    for k, x in w.items():
        if x > 0:
            recipients.setdefault(str(regs[k].uid), []).append(regs[k])
    hotkeys_by_uid = {
        u: str(rs[0].hotkeys[-1])
        for u, rs in recipients.items()
        if len(rs) == 1 and rs[0].hotkeys
    }
    head = None
    try: head = json.loads((pathlib.Path("/srv/sn50/state/chain_head.json")).read_text()).get("block")
    except Exception: pass
    det = {p: {json.dumps(list(k)): v for k, v in d.items()} for p, d in dets.items()}
    con.execute("INSERT OR REPLACE INTO epochs VALUES(?,?,?,?,?,?,?)",
                (utc(now), mode, head, json.dumps(vec), json.dumps(dict(regs=det, pots=pinfo["pots"], sink=pinfo["sink"], straddle=straddle)), json.dumps(Ps), T_reg))
    if any(Ps.values()): meta(con, "P_by_pot", json.dumps({p: v for p, v in Ps.items() if v}))
    con.commit()
    latest = dict(at_utc=utc(now), mode=mode, dry_run=True, never_sets_weights=True, chain_block=head, P_tao_per_nat_by_pot=Ps,
                  T_reg_tao=T_reg, d0_cap_nats=bx.D0_CAP, pots=bx.POTS, n_registrations=len(regs),
                  weights_by_uid=dict(sorted(((u, x) for u, x in vec.items() if x > 0), key=lambda kv: -kv[1])),
                  hotkeys_by_uid=hotkeys_by_uid,
                  unallocated_share=pinfo["sink"], unpaid_mode=bx.UNPAID_MODE, spread_w_blocks=bx.SPREAD_W_BLOCKS,
                  pot_status={p: {k: v for k, v in d.items() if k != "carry"} for p, d in pinfo["pots"].items()},
                  all_pots_empty=pinfo["all_pots_empty"], all_pots_empty_epochs=st["all_empty"], epochs_since_mode=st["epochs"],
                  blocks={p: len(c) for p, c in credits.items()}, ledger_start_utc=utc(LEDGER_START),
                  pay_matured_only=dict(active=matured_only, from_utc=utc(PAY_MATURED_ONLY_FROM)),
                  pay_from_utc={p: utc(t) for p, t in PAY_FROM.items()},
                  d0_reprice={k: v for k, v in (reprice or {}).items() if k != "regs"} or None,
                  absent_fit=D.ABSENT_FIT, makeup=mk,
                  straddle_clusters=straddle["clusters"], straddle_shares=straddle["shares"],
                  straddle_errors=straddle["errors"], straddle_rule=straddle["rule"],
                  keepalive=dict(presence_min=bx.KEEPALIVE_PRESENCE, max_per_registration=bx.KEEPALIVE_MAX, budget=bx.DUST,
                                 by_pot=ka_info))
    (BX_DIR / "latest.json").write_text(json.dumps(latest, indent=1))
    if shadow:
        try:
            latest["shadow"] = {k: v for k, v in shadow_outputs(con, led, now, regs, credits, mode, seeds).items()
                                if k in ("sink_gate_live", "sink_gate_wide", "wide_seconds")}
        except Exception as e:
            # The payout is already committed and published. Retry only the shadow work, never the payout.
            traceback.print_exc()
            rollback_pending(con)
            if db_locked(e):
                try:
                    time.sleep(2)
                    latest["shadow"] = {k: v for k, v in shadow_outputs(con, led, now, regs, credits, mode, seeds).items()
                                        if k in ("sink_gate_live", "sink_gate_wide", "wide_seconds")}
                except Exception:
                    traceback.print_exc()
                    rollback_pending(con)
    return latest


def main():
    con = db(); led = Ledger(con); fc = FeedCollector(BX_DIR)
    if meta(con, "schema") != "density2":     # upgrade from the median-only shadow: re-read r10 history as ensembles and
        meta(con, "r10_rowid", 0); meta(con, "px_rowid", 0)           # all price history (both competitions' grids)
        con.execute("DELETE FROM rmeta WHERE status IN ('no_sigma', 'retry')")
        meta(con, "schema", "density2"); meta(con, "schema_upgraded_utc", utc(time.time())); con.commit()
    if meta(con, "schema_rt") != "redteam1":     # red-team fixes: recompute every preview block under the new rules
        con.execute("UPDATE pblocks SET final=0, matured=0"); meta(con, "schema_rt", "redteam1")
        meta(con, "schema_rt_upgraded_utc", utc(time.time())); con.commit()
    if meta(con, "started_utc") is None:
        meta(con, "started_utc", utc(time.time()))
        backfill_dvol(BX_DIR, int((time.time() - 14 * 86400) * 1000), int(time.time() * 1000))
        con.commit()
    last = {"feed": 0, "sync": 0, "epoch": 0}; T_reg = None; regblocks = None
    while True:
        now = time.time()
        try:
            if now - last["feed"] >= FEED_EVERY:
                fc.write(fc.poll()); last["feed"] = now
            if now - last["sync"] >= SYNC_EVERY:
                npx = sync_prices(con)
                try: npx += sync_hl_1m(con, now)
                except Exception as e:
                    rollback_pending(con)
                    if db_locked(e):
                        raise
                    traceback.print_exc()
                nx = {c: extract_spool(con, c) for c in ("1h", "24h")}
                nr = sync_rounds(con)
                rb, price = chain_reads()
                # Red-team 2026-11-28: only a FRESH registration-block map decides swap vs new registration. A stale map
                # (the read failed) matched the old block for a re-registered uid and recorded a hotkey swap
                # (uids 107, 109, 171 on 2026-11-27 18:33-22:08Z during a 4.6 h run of HTTP 429s). Without a map the
                # tracker falls back to the coldkey rule.
                regblocks = rb; T_reg = price or T_reg
                P = json.loads(meta(con, "P_by_pot") or "null") or None
                sync_regs(con, led, now, P, T_reg, regblocks)
                last["sync"] = now
                print(f"{utc(now)} sync spool {nx} r10 +{nr} prices +{npx} regs {len(led.t.current())} T_reg {T_reg}", flush=True)
            if now - last["epoch"] >= EPOCH_EVERY:
                seeds = ChainSeedSource(con)
                try:
                    t = time.time(); L = epoch(con, led, now, T_reg, seeds=seeds); last["epoch"] = now
                finally:
                    seeds.close()
                top = list(L["weights_by_uid"].items())[:5]
                print(f"{utc(now)} epoch {L['mode']} {time.time() - t:.1f}s blocks {L['blocks']} top {top}", flush=True)
        except Exception as e:
            traceback.print_exc()
            # Release any transaction left by a failed write or commit. Timers that did not complete stay unchanged,
            # so the next iteration repeats that step from committed data. Earlier committed steps are preserved.
            rollback_pending(con)
            while True:
                try:
                    led = Ledger(con)
                    break
                except sqlite3.OperationalError as reload_error:
                    rollback_pending(con)
                    if not db_locked(reload_error):
                        raise
                    print(f"{utc(time.time())} database locked while reloading registrations; retrying in 30s", flush=True)
                    time.sleep(30)
            if db_locked(e):
                print(f"{utc(time.time())} database locked; rolled back pending writes, reloaded registrations, "
                      "retrying in 30s", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
