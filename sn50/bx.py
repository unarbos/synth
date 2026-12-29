"""BX: the SN50 launch rule (adopted 2026-11-25 ~19:50Z; full-distribution credit + capped entry debt ~20:20Z).
Pay layer + house regressors. Pure math, no I/O. All timestamps UTC (unix seconds).

Credit: sn50.bx_density (Banzhaf value of the held-out log-score gain of the blended predictive DENSITY over the
house model, per 12 h block, per pot). Pots match the Synth split: 1/3 Crypto 1h, 1/3 Crypto 24h, 1/3 Com/Equ 24h.
Pay (each epoch, per pot; the final weight is the pot-share-weighted sum over pots with data):
  v_r = D_r(tau) + S_r(trailing 3 days), tau = start of the trailing 3-day window. D_r(tau) is D1 loss carry-forward
  over consecutive 3-day windows before tau, starting from -d0 at registration, D <- min(0, D + S_window).
  d0 (per pot) = min(D0_CAP, max(0, ln(2 K P / T))): P = TAO per nat of positive value in the pot at registration,
  T = registration price paid, K = number of pots (each pot carries 1/K of the null option, so the sum stays <= T/2).
  D0_CAP = 1 nat at launch (config BX_D0_CAP; raise it later towards the uncapped value). 2.3: registrations first seen
  before bx_shadow.NO_ENTRY_DEBT_BEFORE (2026-11-30T00:00Z) start from 0 (pooled_weights d0_from): their d0 was priced in
  1.x P. A lower cap for 2.0 was measured on the 2.0 blocks (2026-12-01) and not adopted: it reopens the null lottery.
  2.4: a pot with no P (nobody has positive v in it) prices a new registration's d0 at the cap there (P -> inf), not 0.
  Registrations first seen from NO_ENTRY_DEBT_BEFORE until 2.4 went live are repriced once with the first 2.4 P
  (reprice_entry_debt): their d0 was priced with a P whose nats were mostly 1.x credit (1h d0 was 0).
  ramp_r = min(1, ramp age / 9.1 d). Main pro rata to ramp * max(0, v); keep-alive: every eligible ramped registration,
  with or without main pay, additionally gets
  min(DUST / n, KEEPALIVE_MAX) if its trailing credit is positive OR (2.9) it answered at least
  KEEPALIVE_PRESENCE of the pot's rounds in the trailing 3 days and played in at least one of the pot's scored blocks in
  the trailing window; the rest is main (2.9 cap per registration, prepared as 2.5: before, DUST / n each, so one such
  registration took 1% of the pot).
  Debt and age follow the registration through hotkey swaps.
Unpaid pot (red-team H7 / H5 fix, 2026-11-26): if no registration in a pot has ramp * max(0, v) > 0, nobody is paid from
  that pot's own rule (no trail-pro-rata branch, no uniform 1/n branch; zero-ramp and non-positive registrations are
  never paid). UNPAID_MODE:
  "redistribute" (default): the unpaid pot's share goes to the pots that have earners, pro rata to their shares, and is
  paid inside each receiving pot by that pot's normal rule (100% distributed to earning pots). Only when NO pot has an
  earner does the same-pot carry below apply; that carry can be paid only from emission left unallocated in a later
  epoch, which never exists while some pot earns, so in practice all-pots-empty emission burns.
  "spread": the budget stays in the SAME pot as a tranche released at 1/W of its size per 12 h block over the next W
  blocks (never a lump), funded only from unallocated emission; a release that finds no payee burns.
  "burn": burned at once. See PotCarry and pooled_weights.
"""
from dataclasses import dataclass, field

import numpy as np

BLOCK_S = 12 * 3600


def launch_block_included(block_start, ledger_start, block_s=None):
    """Pay a scoring block on the launch ledger if it overlaps or starts after ledger_start."""
    return int(block_start) + int(BLOCK_S if block_s is None else block_s) > ledger_start

WIN_S = 3 * 86400       # trailing window and D1 window
PAY_LAG_S = {"1h": 2 * 3600, "24h_crypto": 26 * 3600, "24h_eq": 26 * 3600}   # 2.27: block end -> matured; = bx_shadow.MATURE_S
FIT_S = 3 * 86400       # blend fitted on the prior 3 days (strictly before the block)
PUB_LAG_S = 24 * 3600   # round T's forecasts enter H at row T + 24 h; must equal sn50.config.PUB_LAG_S (publisher never releases earlier)
RAMP_S = 9.1 * 86400
DUST = 0.01
# Keep-alive cap per registration, in pot units (llm.txt 2.5, red-team 2026-12-02T00:05Z). Keep-alive keeps a registration
# in debt with positive trailing credit above the zero-weight registrations (so it is not the next one pruned); it is not
# pay. With DUST / n each, a lone qualifier took 1% of the pot: 2026-12-01T23:51Z, uid 178 (1h trail +0.079, D -0.88, v -0.80)
# got 0.01 of crypto_1h = 0.333% of emission, 5.6x the median main payee of that pot (0.0018). 1e-4 of a pot is 3.3e-5 of
# emission at equal thirds; it survives the max-upscaled u16 conversion while the largest weight is below ~2 (always).
KEEPALIVE_MAX = 1e-4
# 2.9 (miner report knight + charliers, #50 2026-12-07): keep-alive also covers registrations that answer the pot's rounds
# but have no positive trailing credit. Chain pruning takes the non-immune uid with the lowest Emission, ties to the oldest
# registration block; a full answerer with zero weight for one tempo was next in line behind the dormant keys, and a new
# registration resets its debt to <= D0_CAP. Presence = counted (extracted) forecasts / the pot's rounds (rmeta rows of the
# pot's assets) with T in the trailing WIN_S, from max(window start, first seen). Played = the registration has a credit
# entry in at least one of the pot's scored blocks in the trailing window (it passed the fit presence gates of bx_density).
KEEPALIVE_PRESENCE = 0.9
import os
D0_CAP = float(os.environ.get("BX_D0_CAP", "1.0"))   # nats; launch cap on the entry debt
POTS = {"1h": 1 / 3, "24h_crypto": 1 / 3, "24h_eq": 1 / 3}   # Synth split
UNPAID_MODES = ("redistribute", "spread", "burn")
UNPAID_MODE = os.environ.get("BX_UNPAID_MODE", "redistribute")  # "redistribute" (default), "spread" or "burn"
assert UNPAID_MODE in UNPAID_MODES, UNPAID_MODE
SPREAD_W_BLOCKS = int(os.environ.get("BX_SPREAD_W_BLOCKS", "6"))  # W: a carried tranche is released over 6 blocks (3 d)
RV_MIN = 6 * 60         # minutes of history for realised vol
# 2.11 (miner reports by Jane, #50 2026-12-10T15:20Z and 2026-12-11T15:23Z): prices are keyed by candle OPEN minute, so px[t_min] is the close
# of the minute that starts at the submit deadline T and is only final at T + 60 s. Up to 2.10 the house sigma (and so
# the bins, the outcome scale and the RV regressors) and the 60-minute momentum regressor read px[t_min]: the house saw
# the first minute after the deadline (e.g. 1h 2026-12-10T13:30Z, a release minute: BTC sigma 0.007587 vs 0.006921).
# For rounds T >= SIGMA_PREV_FROM the house features drop px[t_min] and end at px[t_min - 1], the last close final at T
# (sigma window start unchanged at t_min - 360; momentum ln(px[t_min - 1] / px[t_min - 61])). Rounds
# before it keep the 2.9/2.10 window, so every stored round keeps the sigma its forecasts were binned with (no re-extraction).
# The outcome / settlement reference price P(T) is unchanged.
# The DVOL regressors have the same cut: a DVOL point stamped t_ms is the close of a Deribit 1-minute candle stamped by its OPEN
# minute (backfill, final at t_ms + 60 s) or a poll stamped at poll time (final at its stamp), so from SIGMA_PREV_FROM the house
# reads the last DVOL point stamped at or before T - 60 s (dvol_asof_ms): final at T under either stamping.
import datetime as _dt
SIGMA_PREV_FROM = int(_dt.datetime.fromisoformat((os.environ.get("BX_SIGMA_PREV_FROM") or "2026-12-15T00:00:00Z")
                                                 .replace("Z", "+00:00")).timestamp())   # 2.11 cut; BX_SIGMA_PREV_FROM overrides (tests, replays)


def house_last_minute(t_min: int) -> int:
    """Last price minute the house features at round start T = 60 * t_min may read (2.11: t_min - 1 from SIGMA_PREV_FROM)."""
    return t_min - 1 if t_min * 60 >= SIGMA_PREV_FROM else t_min


def dvol_asof_ms(T: int) -> int:
    """The DvolSeries.at() timestamp (ms) the house reads for round start T: T * 1000 before SIGMA_PREV_FROM; from it
    T * 1000 - 60 000 (2.11), the last DVOL point whose value is final at T (a candle stamped by its open minute is final
    60 s after its stamp). Same gate and same minute as house_last_minute()."""
    return T * 1000 - (T // 60 - house_last_minute(T // 60)) * 60_000


# ---------------------------------------------------------------- house features
def realised_sigma_1h(px: dict, t_min: int):
    """px: {minute: price} (1-min or 5-min grid), keyed by candle open minute. 1 h vol from the 6 h of log returns between
    consecutive available prices in minutes [t_min - 360, last], last = the last close final at round start T = 60 * t_min
    (2.11: t_min - 1 from SIGMA_PREV_FROM, so 359 returns; t_min before), sigma_1h^2 = sum r^2 * 60 / minutes spanned. None if under half of the 6 h is covered."""
    ms = [m for m in range(t_min - RV_MIN, house_last_minute(t_min) + 1) if px.get(m)]   # 2.11: start unchanged, px[t_min] dropped
    if len(ms) < 2:
        return None
    r2, span = 0.0, 0
    for m0, m1 in zip(ms[:-1], ms[1:]):
        if m1 - m0 <= 15:
            r2 += np.log(px[m1] / px[m0]) ** 2; span += m1 - m0
    if span < RV_MIN // 2 or r2 <= 0:
        return None
    return float(np.sqrt(r2 * 60 / span))


def house_row(px: dict, t_min: int, dvol):
    """Base house features at round start T (minute t_min); uses only closes final at or before T (2.11: through
    px[t_min - 1] from SIGMA_PREV_FROM). None if no sigma."""
    s = realised_sigma_1h(px, t_min)
    last = house_last_minute(t_min)
    p0, pm = px.get(last), px.get(last - 60)
    if s is None or not p0 or s <= 0:
        return None, None
    mom = np.log(p0 / pm) / s if pm else 0.0
    rv_ann = s * np.sqrt(24 * 365) * 100
    if dvol is None or dvol <= 0:
        dv, ratio, miss = np.log(rv_ann / 50), 0.0, 1.0
    else:
        dv, ratio, miss = np.log(dvol / 50), np.log(dvol / rv_ann), 0.0
    return s, np.array([1.0, mom, np.log(rv_ann / 50), dv, ratio, miss])   # logs centred at 50% annualised


N_BASE = 6


# ---------------------------------------------------------------- pay
@dataclass
class Registration:
    key: tuple                 # (uid, registration block or synthetic id)
    uid: int
    born: float                # unix s when first seen / registered
    d0: float = 0.0
    hotkeys: list = field(default_factory=list)
    ramp_start: float = None   # ramp age counts from here; None = from born; inf = not started (no counted submission yet)


def ramp_of(reg: Registration, now: float) -> float:
    t0 = reg.born if reg.ramp_start is None else reg.ramp_start
    if not np.isfinite(t0):
        return 0.0
    return float(min(1.0, max(0.0, (now - t0) / RAMP_S)))


def entry_debt(P_tao_per_nat, T_reg, cap=None, K=1):
    """d0 = min(cap, max(0, ln(2 K P / T))). cap defaults to D0_CAP (1 nat at launch); cap=inf gives the uncapped value."""
    cap = D0_CAP if cap is None else cap
    if not P_tao_per_nat or not T_reg or P_tao_per_nat <= 0 or T_reg <= 0:
        return 0.0
    return float(min(cap, max(0.0, np.log(2 * K * P_tao_per_nat / T_reg))))


def entry_debt_by_pot(P_by_pot: dict, T_reg):
    """{pot: d0} with K = len(POTS). 2.4: a pot without P (no positive v, so TAO per nat is unbounded) gets the cap,
    not 0, so registering while a pot is empty does not skip its entry debt. Unknown T_reg still gives 0 (as before)."""
    if not T_reg or T_reg <= 0:
        return {p: 0.0 for p in POTS}
    return {p: entry_debt(P_by_pot.get(p), T_reg, K=len(POTS)) if P_by_pot.get(p) else float(D0_CAP) for p in POTS}


def reprice_entry_debt(regs: dict, P_by_pot: dict, T_reg, born_from: float, born_before: float):
    """2.4, one time: registrations first seen in [born_from, born_before) get d0 = entry_debt_by_pot(P_by_pot, T_reg)
    (mutated in place). Returns {key: (old d0, new d0)} for the registrations in that range."""
    out = {}
    if not T_reg or T_reg <= 0:
        return out
    new = entry_debt_by_pot(P_by_pot or {}, T_reg)
    for k, r in regs.items():
        if born_from <= r.born < born_before:
            out[k] = (r.d0, dict(new)); r.d0 = dict(new)
    return out


def _d0(reg, pot):
    return reg.d0.get(pot, 0.0) if isinstance(reg.d0, dict) else reg.d0


def debt_at(reg: Registration, credits: dict, tau: float, pot=None, debt_from=None, d0_from=None):
    """D1 over consecutive 3-day windows ending at tau, from -d0 at birth. credits: {block_start: {key: nats}}.
    debt_from: blocks starting before it never enter debt (they still count in the trailing window, bx_weights).
    d0_from (2.3): a registration born (first seen) before it starts from 0 instead of -d0 (its d0 was priced in 1.x P)."""
    D = 0.0 if (d0_from is not None and reg.born < d0_from) else -_d0(reg, pot)
    starts = sorted(b for b in credits if reg.born - BLOCK_S < b < tau and b + BLOCK_S <= tau
                    and (debt_from is None or b >= debt_from))
    if not starts:
        return D
    nwin = int(np.ceil((tau - starts[0]) / WIN_S))
    for j in range(nwin, 0, -1):
        lo, hi = tau - j * WIN_S, tau - (j - 1) * WIN_S
        s = sum(credits[b].get(reg.key, 0.0) for b in starts if lo <= b < hi)
        D = min(0.0, D + s)
    return D


def pay_window_start(credits: dict, now: float, pot=None, matured_window=False):
    """First block of the trailing pay window. 2.27 (matured_window): the pot's last six matured 12 h blocks.
    Otherwise the clock window: the running block and the five before it (preview / pre-matured-only fallback)."""
    end = (now // BLOCK_S) * BLOCK_S
    if matured_window:
        if pot in PAY_LAG_S:
            end = ((now - BLOCK_S - PAY_LAG_S[pot]) // BLOCK_S) * BLOCK_S
        elif credits:
            end = max(credits)
    return end - (WIN_S // BLOCK_S - 1) * BLOCK_S


def bx_weights(regs: dict, credits: dict, now: float, pot_3d=None, pot=None, debt_from=None, d0_from=None, presence=None,
               matured_window=False):
    """regs: {key: Registration} currently registered. Returns (weights {key: w}, detail, P tao/nat).
    The weights sum to 1 when some registration has ramp * max(0, v) > 0, else they are all 0 (the pot is unpaid this
    epoch: see PotCarry). There is no fallback branch: nobody is paid from a pot in which nobody earned net value.
    presence (2.9): {key: share of the pot's trailing-window rounds answered}; None = the 2.5 keep-alive (trail > 0 only)."""
    tau_block = pay_window_start(credits, now, pot, matured_window)   # first block of the trailing window
    keys = list(regs)
    n = len(keys)
    if n == 0:
        return {}, {}, None
    trail = np.array([sum(c.get(k, 0.0) for b, c in credits.items() if b >= tau_block) for k in keys])
    D = np.array([debt_at(regs[k], credits, tau_block, pot, debt_from, d0_from) for k in keys])
    ramp = np.array([ramp_of(regs[k], now) for k in keys])
    v = D + trail
    p = ramp * np.maximum(0.0, v)
    w = np.zeros(n)
    pres = np.array([float((presence or {}).get(k, 0.0)) for k in keys])
    played = np.array([any(k in c for b, c in credits.items() if b >= tau_block) for k in keys], dtype=bool)
    answered = (pres >= KEEPALIVE_PRESENCE) & played if presence is not None else np.zeros(n, dtype=bool)
    elig = (ramp > 0) & ((trail > 0) | answered)   # 2.25: independent of whether main pay is positive
    if p.sum() > 0:
        ka = min(DUST / elig.sum(), KEEPALIVE_MAX) if elig.any() else 0.0   # 2.5: per registration, capped
        w = (1 - ka * elig.sum()) * p / p.sum() + ka * elig
    P = pot_3d / float(np.maximum(0.0, v).sum()) if pot_3d and np.maximum(0.0, v).sum() > 0 else None
    det = {k: dict(trail=float(trail[i]), D=float(D[i]), ramp=float(ramp[i]), v=float(v[i]), w=float(w[i]))
           for i, k in enumerate(keys)}
    if presence is not None:      # 2.9: why a registration got keep-alive ("trail", "answered" or None)
        for i, k in enumerate(keys):
            det[k].update(presence=round(float(pres[i]), 4), played=bool(played[i]),
                          keepalive=("trail" if trail[i] > 0 else "answered") if (elig[i] and w[i] > 0) else None)
    return {k: float(w[i]) for i, k in enumerate(keys)}, det, P


@dataclass
class PotCarry:
    """Budget of ONE pot that found no payee, in units of that pot's per-block budget. Each unpaid epoch adds a tranche
    of its budget that is released at amount / W per block over the next W blocks (spread; never a lump). A release
    that finds no payee is burned, not carried again, so every tranche ends within W blocks. mode "burn" burns the
    unpaid budget at once. The carry never leaves its pot."""
    mode: str = None
    W: int = None
    tranches: list = field(default_factory=list)   # [remaining units, units released per block, blocks left]
    burned: float = 0.0
    released: float = 0.0

    def __post_init__(self):
        self.mode = self.mode or UNPAID_MODE
        self.W = int(self.W or SPREAD_W_BLOCKS)
        assert self.mode in UNPAID_MODES and self.W >= 1

    def due(self, dt_blocks: float) -> float:
        """Units that fall due over the next dt_blocks (no state change)."""
        return float(sum(min(r, rate * min(dt_blocks, left)) for r, rate, left in self.tranches))

    def step(self, has_payee: bool, dt_blocks: float, cap: float = None, absorbed: bool = False):
        """Advance one epoch of dt_blocks blocks. Returns (budget multiplier >= 0 for this epoch's payees, units burned).
        cap limits the released units (the rest stays in its tranche until the tranche expires, then burns).
        absorbed: this unpaid epoch's budget was paid to other pots (redistribute), so it is neither carried nor burned."""
        base = dt_blocks; due = self.due(dt_blocks); out = min(due, cap) if (has_payee and cap is not None) else due
        frac = (out / due) if due > 0 else 0.0
        burn = 0.0; keep = []
        for r, rate, left in self.tranches:
            d = min(r, rate * min(dt_blocks, left)); x = d * frac
            r -= x; left -= dt_blocks
            if not has_payee:
                burn += x
            if left <= 1e-9 or r <= 1e-12:
                burn += max(0.0, r); continue      # tranche expired: whatever was not released burns
            keep.append([r, rate, left])
        self.tranches = keep
        if has_payee:
            self.released += out
            mult = (base + out) / base
        else:
            mult = 0.0
            if absorbed:
                pass
            elif self.mode in ("spread", "redistribute"):
                self.tranches.append([base, base / self.W, float(self.W)])
            else:
                burn += base
        self.burned += burn
        return mult, burn

    def to_json(self):
        return dict(mode=self.mode, W=self.W, tranches=self.tranches, burned=self.burned, released=self.released)

    @classmethod
    def from_json(cls, d):
        return cls(mode=d.get("mode"), W=d.get("W"), tranches=[list(t) for t in d.get("tranches", [])],
                   burned=d.get("burned", 0.0), released=d.get("released", 0.0))


class RegistrationTracker:
    """Maps (uid, hotkey, coldkey, chain registration block) observations to registrations.
    A hotkey swap keeps the registration (same uid and registration block, or - when the chain block is unknown -
    same uid and same coldkey). A new registration block, or a new coldkey on the uid, is a new registration."""

    def __init__(self):
        self.by_uid = {}       # uid -> (Registration, coldkey, reg_block)
        self.regs = {}         # key -> Registration
        self.swaps = []

    def observe(self, uid, hotkey, coldkey, reg_block, now, P=None, T_reg=None):
        """P: TAO per nat, a number or {pot: P_pot} (then d0 is per pot with K = len(POTS))."""
        cur = self.by_uid.get(uid)
        if cur is not None:
            reg, ck, rb = cur
            same = (rb == reg_block) if (reg_block is not None and rb is not None) else (ck == coldkey)
            if same and hotkey not in reg.hotkeys and ck != coldkey:
                # Red-team 2026-11-28: a NEW hotkey under a DIFFERENT coldkey is never a hotkey swap (a chain swap keeps
                # the coldkey). With a stale registration-block map (chain reads failing) the old block matched and a
                # stranger who took over a pruned uid inherited the old registration's age, ramp, debt and credit.
                same = False
                if reg_block is not None and reg_block == rb:
                    reg_block = None   # that block is the OLD registration's (stale map): key the new one as first seen
            if same:
                if hotkey not in reg.hotkeys:
                    self.swaps.append(dict(uid=uid, at=now, old=reg.hotkeys[-1] if reg.hotkeys else None, new=hotkey))
                    reg.hotkeys.append(hotkey)
                self.by_uid[uid] = (reg, coldkey, reg_block if reg_block is not None else rb)
                return reg
        key = (int(uid), int(reg_block) if reg_block is not None else f"seen{int(now)}")
        d0 = (entry_debt_by_pot(P, T_reg) if isinstance(P, dict) else entry_debt(P, T_reg))
        reg = Registration(key=key, uid=int(uid), born=float(now), d0=d0, hotkeys=[hotkey])
        self.regs[key] = reg; self.by_uid[uid] = (reg, coldkey, reg_block)
        return reg

    def current(self):
        return {r.key: r for r, _, _ in self.by_uid.values()}


def to_uid_vector(weights: dict, regs: dict, n_uids=256, sink=0.0, sink_uid=None):
    """Registration weights -> per-UID float vector. NOT renormalised (that would move one pot's unpaid share to the
    others). The unpaid share `sink` goes to sink_uid when given (the chain burn / owner UID, a later decision); without a
    sink_uid the vector sums to 1 - sink. Dry run only."""
    out = np.zeros(n_uids)
    for k, w in weights.items():
        u = regs[k].uid
        if 0 <= u < n_uids:
            out[u] += w
    if sink_uid is not None and sink > 0:
        out[sink_uid] += sink
    return out


def pooled_weights(regs: dict, credits_by_pot: dict, now: float, pot_3d: float, carry: dict = None, dt_blocks: float = None,
                   mode: str = None, debt_from: float = None, d0_from: float = None, presence: dict = None,
                   matured_window: bool = False):
    """Pot-share-weighted BX weights. credits_by_pot: {pot: {block_start: {key: nats}}}.
    A pot pays only registrations with ramp * max(0, v) > 0 (bx_weights; no fallback branches). What happens to the
    share of a pot with no such registration depends on mode (default: carry mode, else UNPAID_MODE):
      redistribute: shared among the pots that have earners, pro rata to their shares (equal thirds -> equal split), and
        paid inside each receiving pot by its own weights. If NO pot has an earner, every pot's share goes to its carry
        (same pot, released at 1/W per block, paid only from later unallocated emission, else burned at expiry).
      spread / burn: the share stays in its own pot (carry released from same-epoch unallocated emission) or burns.
    carry: {pot: PotCarry} (mutated) with dt_blocks = epoch length in blocks; without carry nothing is carried.
    Returns ({key: w}, {pot: detail}, {pot: P}, info) with sum(w) + info["sink"] == 1; info["all_pots_empty"]."""
    mode = mode or (next(iter(carry.values())).mode if carry else UNPAID_MODE)
    assert mode in UNPAID_MODES
    out = {k: 0.0 for k in regs}; dets, Ps = {}, {}; res = {}
    for p, share in POTS.items():
        w, det, P = bx_weights(regs, credits_by_pot.get(p, {}), now, pot_3d=pot_3d * share, pot=p, debt_from=debt_from,
                                 d0_from=d0_from, presence=None if presence is None else presence.get(p, {}),
                                 matured_window=matured_window)
        res[p] = (w, sum(w.values()) > 0); dets[p] = det; Ps[p] = P
    earners = [p for p in POTS if res[p][1]]
    info = {"pots": {}, "sink": 0.0, "mode": mode, "all_pots_empty": not earners}
    dt = float(dt_blocks or 0.1)
    if mode == "redistribute" and earners:
        S = sum(POTS[p] for p in earners)
        for p, share in POTS.items():
            w, paid = res[p]
            eff = share / S if paid else 0.0
            for k, x in w.items():
                out[k] += eff * x
            d = dict(paid=bool(paid), share=float(share), effective_share=float(eff),
                     redistributed_out=float(0.0 if paid else share), redistributed_in=float(eff - share if paid else 0.0))
            if carry is not None:     # no unallocated emission exists: carried tranches cannot be released (burn at expiry)
                _, burn = carry[p].step(paid, dt, cap=0.0 if paid else None, absorbed=not paid)
                d.update(burned_units=float(burn), carry=carry[p].to_json())
            info["pots"][p] = d
    elif carry is not None:
        due = {p: carry[p].due(dt) if res[p][1] else 0.0 for p in POTS}
        free = sum(POTS[p] for p in POTS if not res[p][1])      # this epoch's emission left unallocated by unpaid pots
        want = sum(POTS[p] * due[p] / dt for p in POTS)
        scale = min(1.0, free / want) if want > 0 else 0.0
        for p, share in POTS.items():
            w, paid = res[p]
            mult, burn = carry[p].step(paid, dt, cap=due[p] * scale if paid else None)
            for k, x in w.items():
                out[k] += share * mult * x
            info["pots"][p] = dict(paid=bool(paid), mult=float(mult), effective_share=float(share * mult),
                                   burned_units=float(burn), carry=carry[p].to_json())
    else:
        for p, share in POTS.items():
            w, paid = res[p]
            for k, x in w.items():
                out[k] += share * x
            info["pots"][p] = dict(paid=bool(paid), mult=1.0 if paid else 0.0, effective_share=float(share if paid else 0.0))
    info["sink"] = float(max(0.0, 1.0 - sum(out.values())))
    return out, dets, Ps, info


def launch_grandfather(regs: dict, preview_submitters: set, first_sub: dict, ledger_start: float):
    """Launch rule (red-team B3 fix): registrations present at the ledger start that submitted at least one counted
    forecast during preview count as fully ramped; every other registration's ramp starts at its first counted
    submission (first_sub {key: unix s}, inf until it submits). Mutates regs; returns {key: 'full' | 'from_first_sub'}."""
    out = {}
    for k, r in regs.items():
        if k in preview_submitters:
            r.born = min(r.born, ledger_start - RAMP_S); r.ramp_start = None; out[k] = "full"
        else:
            r.ramp_start = float(first_sub.get(k, float("inf"))); out[k] = "from_first_sub"
    return out


# ---------------------------------------------------------------- Banzhaf seed
SEED_DELAY_S = int(os.environ.get("BX_SEED_DELAY_S", str(25 * 3600 + 5 * 60)))   # = sn50.config.SUB_PUBLISH_DELAY_S


def banzhaf_seed(pot: str, block_start: int, block_hash: bytes) -> int:
    """Coalition-sampling seed of a block: sha256 of the hash of the first chain block after
    block end + SEED_DELAY_S (the publication delay), domain-separated by pot and block start. Nobody, the validator
    included, can know it before that chain block exists, so it cannot be tuned against at submission time."""
    import hashlib
    h = hashlib.sha256(b"sn50-bx-banzhaf|" + pot.encode() + b"|" + str(int(block_start)).encode() + b"|" + bytes(block_hash))
    return int.from_bytes(h.digest()[:8], "big")


def seed_target_time(block_start: int, delay_s: int = None) -> int:
    return int(block_start + BLOCK_S + (SEED_DELAY_S if delay_s is None else delay_s))


class SeedSource:
    """Interface: block_hash_after(unix_s) -> bytes of the first chain block whose timestamp is > unix_s, or None if
    that block does not exist yet / is unknown."""

    def block_hash_after(self, t: float):
        raise NotImplementedError


class FixedClockSeedSource(SeedSource):
    """Deterministic offline / test source: a fake chain with one block every 12 s since genesis_t whose hash is
    sha256(block number); blocks after `now` do not exist."""

    def __init__(self, now: float, genesis_t: float = 0.0):
        self.now, self.g = float(now), float(genesis_t)

    def block_hash_after(self, t: float):
        import hashlib
        n = int((t - self.g) // 12) + 1
        if self.g + 12 * n > self.now:
            return None
        return hashlib.sha256(b"fake-chain-block|" + str(n).encode()).digest()


def block_seed(pot: str, block_start: int, source: SeedSource = None, delay_s: int = None):
    """(seed, kind). kind 'final' = from the chain block after block end + delay; 'post_end' = from the first chain block
    after block end (not knowable before block end; used until the final seed exists); 'fallback' = deterministic
    sha256(pot, block start) when no chain source is available (offline / tests; predictable, flagged)."""
    if source is not None:
        h = source.block_hash_after(seed_target_time(block_start, delay_s))
        if h is not None:
            return banzhaf_seed(pot, block_start, h), "final"
        h = source.block_hash_after(block_start + BLOCK_S)
        if h is not None:
            return banzhaf_seed(pot, block_start, b"post_end|" + bytes(h)), "post_end"
    return banzhaf_seed(pot, block_start, b"fallback"), "fallback"
