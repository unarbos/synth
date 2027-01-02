"""Generate the public llm.txt (the only public SN50 document) from the code + live parameters. UTC.

Runs as a oneshot (systemd timer every 10 min, on every deploy, and when a path watcher sees the running
code change). Writes atomically into the web root, which the web server serves as a static file, so no
service restart is ever needed. Read-only on the chain (registration price and hyperparameters); never
loads a wallet. Also builds the public code tarball (an allowlist of files only) under <www>/code/.

The tarball, MANIFEST.txt and the llm.txt header are built from the files the running services import
(verified by sha256). Publish is refused if those files do not match the stamped commit, if they drifted
from the last published MANIFEST without a new version and commit, or if a scoring file changed without
a new changelog entry.

  python -m sn50.llm_doc [--www DIR] [--app DIR] [--chain-json FILE | --no-chain] [--bx-latest FILE] [--dry]
  python -m sn50.llm_doc --stamp [--app DIR] [--commit HASH]
  python -m sn50.llm_doc --check-drift [--www DIR] [--app DIR]
"""
import argparse, hashlib, io, json, os, pathlib, re, subprocess, tarfile, time, datetime as dt

from sn50 import bx, bx_density as D, bx_data, config as C

APP = pathlib.Path(__file__).resolve().parents[1]
# Files published as the public code. Everything else (load tests, attack drivers, deploy/firewall config,
# internal research notes, simulated-miner keys tooling) stays private.
PUBLIC_CODE = [
    "README.md", "docs/SCORING_CHANGE_POLICY.md",
    # the validator: endpoint ingest, submission rules, metagraph sync, CRPS reference scorer, publisher, BX credit and pay,
    # the running BX scorer, the dry-run weights path, the weight setter, and this generator
    "sn50/__init__.py", "sn50/config.py", "sn50/epistula.py", "sn50/ingest.py", "sn50/submission_rules.py",
    "sn50/scorer.py", "sn50/scoring_adapter.py", "sn50/db.py", "sn50/publisher.py", "sn50/metagraph_sync.py",
    "sn50/weights_dryrun.py", "sn50/weight_setter.py", "sn50/bx.py", "sn50/bx_density.py", "sn50/bx_data.py", "sn50/bx_house.py",
    "sn50/bx_shadow.py", "sn50/bx_straddle.py", "sn50/bx_synth.py", "sn50/bx_gate.py", "sn50/llm_doc.py", "sn50/bx_pot_credit_publish.py",
    "sn50/bx_binned_export.py", "sn50/bx_em_weights.py", "sn50/prune_carryover.json",
    "tests/test_bx.py", "tests/test_bx_straddle.py", "tests/test_llm_doc.py", "tests/test_publication_embargo.py", "tests/test_redteam_fixes.py",
    "tests/test_weight_setter.py",
    "tests/test_partition.py", "tests/test_bx_pot_credit_publish.py", "tests/test_bx_binned_export.py", "tests/test_public_replay.py", "tests/test_bx_em_weights.py", "tests/test_requester_pays.py",
    "tools/push_client.py", "tools/public_backtest.py", "tools/public_replay.py", "tools/public_audit.py", "tools/bx_runtime.py", "tools/bx_nullshare.py", "tools/bx_shadow_offline.py",
    "web/llm.md.tmpl", "web/llm_changelog.md",
    "site/generators/payouts_json.py", "tests/test_payouts_json.py",
    "deploy/systemd/sn50-ingest.service", "deploy/systemd/sn50-metagraph.service", "deploy/systemd/sn50-scorer.service",
    "deploy/systemd/sn50-publisher.service", "deploy/systemd/sn50-bx-shadow.service",
    "deploy/systemd/sn50-weights-dryrun.service", "deploy/systemd/sn50-weight-setter.service", "deploy/systemd/sn50-llmtxt.service", "deploy/systemd/sn50-llmtxt.timer",
    "deploy/systemd/sn50-llmtxt.path",
    "deploy/systemd/sn50-bx-pot-credit.service", "deploy/systemd/sn50-bx-pot-credit.timer",
    "deploy/systemd/sn50-bx-pot-credit.path",
    "deploy/systemd/sn50-bx-em-weights.service", "deploy/systemd/sn50-bx-em-weights.timer",   # 2.20: public export of the mixture weights
    "deploy/systemd/sn50-applied-weights.service", "deploy/systemd/sn50-applied-weights.timer",
    "deploy/systemd/sn50-core.slice", "deploy/systemd/sn50-ingest.slice", "deploy/systemd/sn50-publish.slice",
    "deploy/systemd/sn50-weights.slice",
    "deploy/systemd/sn50-bx-shadow.service.d/zz-v200-mix-workers.conf",   # 2.2: BX scorer drop-in (running since 2.0)
]
# A change to any of these is a scoring (or acceptance/publication-rule) change and needs a new changelog entry
# before publish.
SCORING_FILES = frozenset((
    "sn50/bx.py", "sn50/bx_density.py", "sn50/bx_data.py", "sn50/bx_house.py",
    "sn50/bx_shadow.py", "sn50/bx_straddle.py", "sn50/bx_synth.py", "sn50/bx_gate.py",
    "sn50/ingest.py", "sn50/submission_rules.py", "sn50/scorer.py", "sn50/scoring_adapter.py",
    "sn50/publisher.py", "sn50/weight_setter.py",
))
# Role whose running tree is the source of a public file. Default is "app".
STRATEGY_PUBLIC_CODE = [
    "strategy/README.md",
    "strategy/__init__.py",
    "strategy/backtest.py",
    "strategy/equity_shadow.py",
    "strategy/crypto_shadow.py",
    "strategy/registry.py",
    "strategy/runner.py",
    "strategy/signal_select.py",
    "strategy/simulator.py",
    "strategy/types.py",
    "strategy/strategies/__init__.py",
    "strategy/strategies/v0_baseline.py",
    "strategy/strategies/v1_tail_gated_mm.py",
    "strategy/strategies/v2_tail_gated_carry.py",
    "strategy/strategies/v3_tail_gated_mm_hourly_vol.py",
    "strategy/strategies/v4_tail_gated_carry_hourly_vol.py",
    "strategy/tests/test_backtest.py",
    "strategy/tests/test_fill_timing.py",
    "strategy/tests/test_hourly_vol_fix.py",
    "strategy/tests/test_miner_fixes.py",
    "strategy/tests/test_round_selection.py",
    "strategy/tests/test_runner_memo.py",
    "strategy/tests/test_signal_loader.py",
    "strategy/tests/test_simulator.py",
    "strategy/tests/test_versions_json.py",
    "strategy/tests/test_crypto_shadow.py",
]
PUBLIC_CODE.extend(STRATEGY_PUBLIC_CODE)

FILE_ROLE = {
    **{r: "strategy" for r in STRATEGY_PUBLIC_CODE},
    "sn50/weight_setter.py": "setter",
    **{r: "bx" for r in (
        "sn50/bx.py", "sn50/bx_density.py", "sn50/bx_data.py", "sn50/bx_house.py",
        "sn50/bx_shadow.py", "sn50/bx_straddle.py", "sn50/bx_synth.py", "sn50/bx_gate.py",
    )},
}
# If both trees have the file, their raw bytes must match (the published tree cannot lie about the scorer/setter).
MIRROR_ROLES = {
    **{r: ("bx", "app") for r in (
        "sn50/bx.py", "sn50/bx_density.py", "sn50/bx_data.py", "sn50/bx_house.py",
        "sn50/bx_shadow.py", "sn50/bx_straddle.py", "sn50/bx_synth.py", "sn50/bx_gate.py",
    )},
    "sn50/weight_setter.py": ("setter", "app"),
}
DEFAULT_RUNNING_ROOTS = {
    "strategy": pathlib.Path("/srv/sn50/strategy-runner"),
    "app": pathlib.Path("/srv/sn50/app"),
    "bx": pathlib.Path("/srv/sn50/bx/app"),
    "setter": pathlib.Path("/srv/sn50/setter/app"),
    "ingest": pathlib.Path("/srv/sn50/app"),
}
RUNNING_UNITS = {
    "strategy": "sn50-strategy-runner.service",
    "app": "sn50-llmtxt.service",
    "bx": "sn50-bx-shadow.service",
    "setter": "sn50-weight-setter.service",
    "ingest": "sn50-ingest.service",
}
# Refuse to publish if the document or any published file contains a private key, a cloud access key id, an IPv4
# literal other than loopback/any, or any pattern in the operator's private deny list (one regex per line; the deny
# list itself is never published).
GENERIC = [r"AKIA[0-9A-Z]{16}", r"BEGIN [A-Z ]*PRIVATE KEY", r"aws_secret_access_key\s*="]
DENY_FILE = pathlib.Path(os.environ.get("SN50_PUBLISH_DENY", str(APP / "deploy" / "publish_deny.txt")))


def _deny():
    pats = list(GENERIC)
    if DENY_FILE.exists():
        pats += [l.strip() for l in DENY_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return re.compile("|".join(f"(?:{p})" for p in pats), re.I)


FORBIDDEN = _deny()
IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
IPV4_OK = {"127.0.0.1", "0.0.0.0"}


def leaks(name: str, text: str) -> list:
    out = [f"{name}: {m.group(0)!r}" for m in FORBIDDEN.finditer(text)]
    out += [f"{name}: ip {ip}" for ip in IPV4.findall(text) if ip not in IPV4_OK]
    return out


class PublishError(Exception):
    """A refused publish or a failed consistency check. The message is safe to print."""


CHAIN_KEYS = ["Burn", "MinBurn", "MaxBurn", "BurnIncreaseMult", "BurnHalfLife", "CollateralLockShare",
              "CollateralDrainRatio", "ImmunityPeriod", "Tempo", "MaxAllowedUids"]


def utc(t=None):
    return dt.datetime.fromtimestamp(time.time() if t is None else t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def chain_read(netuid=50):
    """Read-only: registration price + registration hyperparameters. Returns a dict or None."""
    st = None
    try:
        import bittensor as bt
        st = bt.Subtensor(network=C.FINNEY)
        out = {}
        for k in CHAIN_KEYS:
            v = st.substrate.query("SubtensorModule", k, [netuid]); out[k] = getattr(v, "value", v)
        out["block"] = int(st.get_current_block()); out["at_utc"] = utc()
        return out
    except Exception:
        return None
    finally:
        try:
            if st is not None: st.close()
        except Exception:
            pass


def _fix(v):   # U64F64 {'bits': n} -> float
    return v["bits"] / 2 ** 64 if isinstance(v, dict) and "bits" in v else v


def _num(v):
    """A finite number, else None (None, NaN, inf, strings)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def _na(v, unit="", fmt="{:.4g}", na="n/a"):
    f = _num(v)
    return na if f is None else fmt.format(f) + unit


def _pots(P):
    P = P or {}
    vals = {p: _num(P.get(p)) for p in bx.POTS}
    if all(v is None for v in vals.values()):
        return "n/a (no players yet)"
    return ", ".join(f"{p} {_na(v, na='n/a (no players yet)')}" for p, v in vals.items())


def _hm(s):
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def _shadow():
    from sn50 import bx_shadow   # imported lazily: the activation times of the 1.9 rules live with the scorer
    return bx_shadow


def params():
    """The scoring/pay parameters, read from the code (canonical JSON; its sha256 is published)."""
    return {
        "netuid": C.NETUID, "num_simulations": C.NUM_SIMULATIONS, "max_per_prompt": C.MAX_PER_PROMPT,
        "max_per_hotkey_per_minute": C.MAX_PER_HOTKEY_MIN, "epistula_max_skew_ms": C.EPISTULA_MAX_SKEW_MS,
        "competitions": {k: {"time_increment": c.time_increment, "time_length": c.time_length,
                             "accept_window_s": c.window_before_s, "gzip_required": c.gzip_required}
                         for k, c in C.COMPS.items()},
        "assets_1h": C.ASSETS_1H, "assets_24h": C.ASSETS_24H,
        "bx": {"horizons_min": D.HORIZONS, "bin_edges_inner": [round(float(x), 6) for x in D.EDGES[1:-1]],
               "bins": D.B, "kt_pseudocount": 0.5, "ridge": D.LAM, "ridge_pub": D.LAM_PUB, "coalition_pairs": D.NCO,
               "value_fn": D.VALUE_FN, "mix_iters": [D.MIX_ITERS, D.MIX_WARM_ITERS], "mix_floor": D.MIX_FLOOR,
               "block_s": bx.BLOCK_S, "fit_s": bx.FIT_S, "window_s": bx.WIN_S, "publication_lag_in_house_s": bx.PUB_LAG_S,
               "submissions_publish_delay_after_hour_s": C.SUB_PUBLISH_DELAY_S,
               "ramp_s": bx.RAMP_S, "dust": bx.DUST, "keepalive_max_per_registration": bx.KEEPALIVE_MAX, "keepalive_presence_min": bx.KEEPALIVE_PRESENCE, "d0_cap_nats": bx.D0_CAP, "pots": bx.POTS,
               "pot_assets": {p: list(a) for p, a in bx_data.POT_ASSETS.items()}, "stride_s": bx_data.STRIDE_S,
               "stride_window_s": bx_data.STRIDE_WIN_S, "unpaid_mode": bx.UNPAID_MODE, "spread_w_blocks": bx.SPREAD_W_BLOCKS,
               "thin_assets_robust_settlement": sorted(bx_data.THIN), "settle_half_window_min": bx_data.SETTLE_HALF_MIN,
               "settle_fallback_min": bx_data.SETTLE_FALLBACK_MIN, "published_pool_lags_d": list(bx_data.POOL_LAGS_D),
               "published_max_lag_s": bx_data.POOL_MAX_LAG_S, "banzhaf_seed_delay_s": bx.SEED_DELAY_S,
               "rv_minutes": bx.RV_MIN, "dvol_max_age_h": 6, "min_fit_rows": 600,
               "min_fit_share": D.MIN_FIT_SHARE, "min_fit_share_from_utc": _shadow().utc(_shadow().MIN_FIT_FROM),
               "pub_min_fit_share": D.PUB_MIN_FIT_SHARE,
               "pub_min_fit_share_from_utc": _shadow().utc(_shadow().PUB_MIN_FIT_FROM),
               "spec_sigma_from_utc": _shadow().utc(_shadow().SPEC_SIGMA_FROM),
               "sigma_prev_from_utc": _shadow().utc(bx.SIGMA_PREV_FROM),
               "h0_base_window_s": {p: list(w) for p, w in bx_data.H0_BASE_WIN_S.items()},
               "h0_base_window_from_utc": {p: _shadow().utc(t) for p, t in getattr(bx_data, "H0_WIN_FROM_POT", {"24h_crypto": bx_data.H0_WIN_FROM, "1h": bx_data.H0_WIN_FROM, "24h_eq": bx_data.H0_WIN_FROM}).items()},
               "recent_fit_share": D.RECENT_FIT_SHARE, "recent_fit_window_s": D.RECENT_FIT_S,
               "thin_eval_share": D.THIN_EVAL_SHARE,
               "absent_fit": D.ABSENT_FIT, "absent_fit_rescore_id": _shadow().ABSENT_FIT_RESCORE_ID,
               "makeup_max_share": _shadow().MAKEUP_MAX_SHARE,
               "final_overrides": [dict(id=o["id"], pot=o["pot"], block_start_utc=_shadow().utc(o["start"]), rule=o["rule"],
                                        keys=[list(k) for k in o["keys"]]) for o in _shadow().FINAL_OVERRIDES],
               "recent_fit_from_utc": _shadow().utc(_shadow().RECENT_FIT_FROM),
               "pay_matured_only_from_utc": _shadow().utc(_shadow().PAY_MATURED_ONLY_FROM),
               "no_debt_for_blocks_before_utc": _shadow().utc(_shadow().NO_DEBT_BEFORE),
               "no_entry_debt_for_registrations_before_utc": _shadow().utc(_shadow().NO_ENTRY_DEBT_BEFORE),
               "pay_blocks_from_utc": {p: _shadow().utc(t) for p, t in _shadow().PAY_FROM.items()},
               "d0_repriced_registrations_from_utc": _shadow().utc(_shadow().REPRICE_D0_FROM),
               "d0_without_P": "cap",
               "mature_after_block_end_s": _shadow().MATURE_S,
               "house_regressors": ["ret60/sigma", "ln(rv_ann/50)", "ln(dvol/50)", "ln(dvol/rv_ann)", "dvol_missing"]},
    }


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def published_bytes(rel: str, data: bytes) -> bytes:
    if rel.startswith("deploy/"):   # service units: drop the line naming the private credentials file
        data = re.sub(rb"(?m)^EnvironmentFile=/srv/sn50/keys/.*$",
                      b"# EnvironmentFile=<bucket write credentials; not published>", data)
    return data


def changelog_version(text: str) -> str:
    m = re.search(r"(?m)^- (\d+\.\d+) \(", text)
    if not m:
        raise PublishError("changelog has no top version of the form '- X.Y (date):'")
    return m.group(1)


def parse_manifest(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        h, _, rel = line.partition("  ")
        if len(h) != 64 or not rel:
            raise PublishError(f"bad manifest line: {line!r}")
        out[rel] = h
    return out


def manifest_text(files: dict) -> str:
    return "\n".join(f"{hashlib.sha256(files[rel]).hexdigest()}  {rel}" for rel in sorted(files)) + "\n"


def _systemd_workdir(unit: str):
    try:
        r = subprocess.run(["systemctl", "show", "-p", "WorkingDirectory", "--value", unit],
                           capture_output=True, text=True, timeout=5)
        wd = (r.stdout or "").strip()
        if r.returncode == 0 and wd and wd != "/":
            return pathlib.Path(wd)
    except Exception:
        pass
    return None


def discover_running_roots(app: pathlib.Path | None = None) -> dict:
    """Import roots of the running services. Env SN50_RUNNING_ROOTS=role:path,... wins; else systemd; else defaults."""
    roots = {}
    env = os.environ.get("SN50_RUNNING_ROOTS", "").strip()
    if env:
        for part in env.split(","):
            if not part.strip():
                continue
            if ":" not in part:
                raise PublishError(f"bad SN50_RUNNING_ROOTS item {part!r}; expected role:/path")
            role, path = part.split(":", 1)
            p = pathlib.Path(path)
            if p.is_dir():
                roots[role.strip()] = p
        if app is not None:
            roots.setdefault("app", pathlib.Path(app))
        return roots
    for role, unit in RUNNING_UNITS.items():
        wd = _systemd_workdir(unit)
        if wd is not None and wd.is_dir():
            roots[role] = wd
    for role, path in DEFAULT_RUNNING_ROOTS.items():
        if role not in roots and path.is_dir():
            roots[role] = path
    if app is not None:
        roots.setdefault("app", pathlib.Path(app))
    return roots


def resolve_public_files(app: pathlib.Path, roots: dict | None = None) -> dict:
    """Map relative public path -> exact bytes that will be packed (the running service's copy when known)."""
    app = pathlib.Path(app)
    roots = dict(roots or {})
    roots.setdefault("app", app)
    files, disagreements = {}, []
    for rel in PUBLIC_CODE:
        role = FILE_ROLE.get(rel, "app")
        src = None
        for cand in (roots.get(role), roots.get("app"), app):
            if cand is None:
                continue
            p = pathlib.Path(cand) / rel
            if p.is_file():
                src = p
                break
        if src is None:
            continue
        raw = src.read_bytes()
        for other in MIRROR_ROLES.get(rel, ()):
            root = roots.get(other)
            if root is None:
                continue
            op = pathlib.Path(root) / rel
            if op.is_file() and op.resolve() != src.resolve() and op.read_bytes() != raw:
                disagreements.append(
                    f"{rel}: running {role} and {other} copies differ "
                    f"({hashlib.sha256(raw).hexdigest()[:12]} vs {hashlib.sha256(op.read_bytes()).hexdigest()[:12]})"
                )
        data = published_bytes(rel, raw)
        bad = leaks(rel, data.decode("utf-8", "replace"))
        if bad:
            raise PublishError(f"refusing to publish: {bad}")
        files[rel] = data
    payouts = "site/generators/payouts_json.py"
    if app.resolve() == pathlib.Path("/srv/sn50/app") and payouts in PUBLIC_CODE:
        running = pathlib.Path("/srv/sn50/site/payouts_json.py")
        if not running.is_file() or files.get(payouts) != running.read_bytes():
            disagreements.append(f"{payouts}: published copy differs from the script run by synth-payouts-json")
    if disagreements:
        raise PublishError("running service trees disagree; not publishing a mixed tree: " + "; ".join(disagreements))
    if not files:
        raise PublishError("no public code files found")
    return files


def git_head(app: pathlib.Path):
    try:
        r = subprocess.run(["git", "-C", str(app), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{7,40}", (r.stdout or "").strip()):
            return r.stdout.strip()
    except Exception:
        pass
    return None


def read_stamp(app: pathlib.Path):
    """Return (commit, manifest_dict) or None if neither stamp file exists."""
    c, m = pathlib.Path(app) / "COMMIT", pathlib.Path(app) / "COMMIT.manifest"
    if not c.exists() and not m.exists():
        return None
    if not c.exists() or not m.exists():
        raise PublishError("COMMIT and COMMIT.manifest must exist together (stale or partial stamp)")
    rev = c.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{7,40}", rev):
        raise PublishError(f"COMMIT is not a git short hash: {rev!r}")
    return rev, parse_manifest(m.read_text())


def manifest_diffs(files: dict, man: dict) -> list:
    errs = []
    for rel, data in files.items():
        h = hashlib.sha256(data).hexdigest()
        if rel not in man:
            errs.append(f"{rel}: present in running tree, missing from stamped/published manifest")
        elif man[rel] != h:
            errs.append(f"{rel}: running {h} != manifest {man[rel]}")
    for rel in man:
        if rel not in files:
            errs.append(f"{rel}: in stamped/published manifest, missing from running tree")
    return errs


def resolve_commit(app: pathlib.Path, files: dict) -> str:
    """Label for this publish: the stamped commit, which must match the packed files. Git is a fallback."""
    env = (os.environ.get("SN50_CODE_COMMIT") or "").strip() or None
    if env and not re.fullmatch(r"[0-9a-f]{7,40}", env):
        raise PublishError(f"SN50_CODE_COMMIT is not a git hash: {env!r}")
    stamp = read_stamp(app)
    if stamp:
        rev, man = stamp
        if env and env != rev:
            raise PublishError(f"SN50_CODE_COMMIT {env} does not match stamped COMMIT {rev}")
        diffs = manifest_diffs(files, man)
        if diffs:
            raise PublishError("stamped COMMIT.manifest does not match the files that would be published: " + "; ".join(diffs))
        return rev
    # No stamp: only a clean git checkout of these files may label itself.
    rev = env or git_head(app)
    if not rev:
        raise PublishError("no COMMIT + COMMIT.manifest, and no git checkout, so this publish cannot be labelled")
    return rev


def write_stamp(app: pathlib.Path, commit: str, files: dict):
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise PublishError(f"commit is not a git hash: {commit!r}")
    app = pathlib.Path(app)
    _write(app / "COMMIT", (commit + "\n").encode())
    _write(app / "COMMIT.manifest", manifest_text(files).encode())


def parse_published_header(text: str) -> dict:
    ver = re.search(r"(?m)^version:\s*(\d+\.\d+)", text)
    commit = re.search(r"(?m)^code_commit:\s*(\S+)", text)
    tsha = re.search(r"tarball sha256 ([0-9a-f]{64})", text)
    return {
        "version": ver.group(1) if ver else None,
        "commit": commit.group(1) if commit else None,
        "tsha": tsha.group(1) if tsha else None,
    }


def read_published(www: pathlib.Path):
    www = pathlib.Path(www)
    p = www / "llm.txt"
    if not p.exists():
        return None
    man_p = www / "code" / "MANIFEST.txt"
    return {
        **parse_published_header(p.read_text()),
        "manifest": parse_manifest(man_p.read_text()) if man_p.exists() else {},
    }


def guard_publish(files: dict, version: str, commit: str, prev: dict | None) -> list:
    """Return error strings if this publish would break the labelling promise. Empty means ok."""
    errs = []
    if not re.fullmatch(r"\d+\.\d+", version):
        errs.append(f"version {version!r} is not of the form X.Y")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        errs.append(f"commit {commit!r} is not a git hash")
    if not prev:
        return errs
    changed = []
    prev_man = prev.get("manifest") or {}
    if prev_man:
        for rel, data in files.items():
            h = hashlib.sha256(data).hexdigest()
            if prev_man.get(rel) != h:
                changed.append(rel)
        for rel in prev_man:
            if rel not in files:
                changed.append(rel)
    else:
        # No previous manifest: treat a changed tarball/commit/version as the signal.
        changed = list(files)
    if not changed:
        return errs
    scoring = sorted(r for r in changed if r in SCORING_FILES)
    if prev.get("version") == version:
        who = "scoring files " + ", ".join(scoring) if scoring else "public code"
        errs.append(f"{who} changed but changelog version is still {version}; bump the changelog first")
    if prev.get("commit") == commit:
        errs.append(f"public code changed but commit label is still {commit}; stamp a new COMMIT first")
    elif scoring and prev.get("version") == version:
        pass  # already reported
    return errs


def check_drift(www: pathlib.Path, files: dict, version: str, commit: str, tsha: str) -> list:
    """Compare the published artifacts and header to the running/packed files. Empty means consistent."""
    www = pathlib.Path(www)
    errs = []
    pub = read_published(www)
    if not pub:
        return ["no published llm.txt"]
    if pub.get("version") != version:
        errs.append(f"published version {pub.get('version')} != running changelog {version}")
    if pub.get("commit") != commit:
        errs.append(f"published commit {pub.get('commit')} != stamped/running commit {commit}")
    if pub.get("tsha") != tsha:
        errs.append(f"published tarball sha {pub.get('tsha')} != packed sha {tsha}")
    man_p = www / "code" / "MANIFEST.txt"
    if man_p.exists():
        errs.extend(manifest_diffs(files, parse_manifest(man_p.read_text())))
    else:
        errs.append("no published MANIFEST.txt")
    latest = www / "code" / "latest.txt"
    if latest.exists():
        name = latest.read_text().strip()
        expect = f"sn50-validator-{commit}.tar.gz"
        if name != expect:
            errs.append(f"published latest.txt {name!r} != {expect!r}")
        blob = www / "code" / name
        if blob.exists():
            got = hashlib.sha256(blob.read_bytes()).hexdigest()
            if got != tsha:
                errs.append(f"on-disk tarball sha {got} != packed/header sha {tsha}")
        else:
            errs.append(f"tarball {name} is missing from the web root")
    return errs


def code_tarball(app: pathlib.Path, files=None, roots=None):
    """Deterministic tar.gz of PUBLIC_CODE (sorted, mtime 0, uid 0). Returns (bytes, sha256, manifest text)."""
    if files is None:
        files = resolve_public_files(app, roots)
    buf = io.BytesIO()
    import gzip
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for rel in sorted(files):
                data = files[rel]
                ti = tarfile.TarInfo("sn50-validator/" + rel); ti.size = len(data); ti.mtime = 0; ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(data))
    b = buf.getvalue()
    return b, hashlib.sha256(b).hexdigest(), manifest_text(files)


def _write(path: pathlib.Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp"); tmp.write_bytes(data); os.replace(tmp, path)


def render(tmpl: str, v: dict) -> str:
    out = re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda m: str(v[m.group(1)]), tmpl)
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", out)
    assert not left, left
    return out


def build(app, base_url, chain, bx_latest, ledger_start, validator, bucket_url, code_sha, code_url, git_rev=None, now=None, files=None):
    P = params(); psha = hashlib.sha256(canon(P).encode()).hexdigest()
    ch = chain or {}
    burn = lambda k: (ch[k] / 1e9) if isinstance(ch.get(k), (int, float)) else "n/a"
    live = bx_latest or {}
    mode = live.get("mode", "preview")
    if mode == "launch":
        status_line = (f"production endpoint, open to every hotkey registered on netuid 50. Scoring is live. "
                       f"Weights are set on chain from this validator ({validator}) by the BX rule; "
                       f"BX scorer mode: {mode}; BX pay ledger start {ledger_start}.")
        status_block = "\n".join([
            "- The push endpoint is in production: it accepts signed submissions from every hotkey registered on netuid 50",
            "  (finney metagraph, refreshed continuously) and rejects everything else (`403 unregistered`).",
            f"- Scoring is live. Weights are set on chain from this validator (`{validator}`) using the BX rule of section 4.",
            f"- The BX pay ledger (debt, ramp, section 4.7) started {ledger_start}. Matured 1h forecasts are scored and paid;",
            "  24h pots are scored and paid as soon as they mature. Unpaid pot shares are redistributed to earning pots.",
            "- The bucket's scores/rewards/weights folders are the reference Synth CRPS scoring (dry run), not BX pay.",
            "- BX per-uid, per-pot credit is published under `bx_pot_credit/` and `latest/bx_pot_credit.json` (section 5.1).",
            f"- BX live inputs at generation: registration price T = {_na(burn('Burn'), ' TAO')}; P (TAO paid per nat of positive"
            f" credit) by pot: {_pots(live.get('P_tao_per_nat_by_pot'))}; d0 cap = {bx.D0_CAP} nat.",
        ])
    else:
        status_line = ("production endpoint, open to every hotkey registered on netuid 50. Weights will be set on chain from "
                       f"this validator ({validator}) by the BX rule at cutover; BX scorer mode now: {mode}; "
                       f"BX pay ledger start {ledger_start}.")
        status_block = "\n".join([
            "- The push endpoint is in production: it accepts signed submissions from every hotkey registered on netuid 50",
            "  (finney metagraph, refreshed continuously) and rejects everything else (`403 unregistered`).",
            f"- Weights will be set on chain from this validator (`{validator}`) using the BX rule of section 4 at cutover.",
            "  Until cutover the BX weight vector is computed every epoch but not set (dry run). The cutover is announced in",
            "  the changelog (section 8) of this file.",
            f"- BX scores every counted forecast now (preview); the pay ledger (debt, ramp, section 4.7) starts {ledger_start}.",
            "- The bucket's scores/rewards/weights folders are the reference Synth CRPS scoring (dry run), not BX pay.",
            "- BX per-uid, per-pot credit is published under `bx_pot_credit/` and `latest/bx_pot_credit.json` (section 5.1).",
            f"- BX live inputs at generation: registration price T = {_na(burn('Burn'), ' TAO')}; P (TAO paid per nat of positive"
            f" credit) by pot: {_pots(live.get('P_tao_per_nat_by_pot'))}; d0 cap = {bx.D0_CAP} nat.",
        ])
    hz = D.HORIZONS
    if files and "web/llm_changelog.md" in files:
        changelog = files["web/llm_changelog.md"].decode()
        tmpl = files.get("web/llm.md.tmpl")
        tmpl = tmpl.decode() if tmpl is not None else (pathlib.Path(app) / "web" / "llm.md.tmpl").read_text()
    else:
        changelog = (pathlib.Path(app) / "web" / "llm_changelog.md").read_text()
        tmpl = (pathlib.Path(app) / "web" / "llm.md.tmpl").read_text()
    doc_version = changelog_version(changelog)
    v = dict(
        DOC_VERSION=doc_version, GENERATED_UTC=utc(now), CODE_COMMIT=(git_rev or "n/a") + f" (tarball sha256 {code_sha})",
        PARAMS_SHA256=psha, STATUS_LINE=status_line, STATUS_BLOCK=status_block,
        REG_PRICE_TAO=burn("Burn"), CHAIN_BLOCK=ch.get("block", "n/a"), BURN_MULT=round(_fix(ch.get("BurnIncreaseMult", 0)) or 0, 4),
        BURN_HALF_LIFE=ch.get("BurnHalfLife", "n/a"), BURN_HALF_LIFE_H=round((ch.get("BurnHalfLife") or 0) * 12 / 3600, 1),
        MIN_BURN=burn("MinBurn"), MAX_BURN=burn("MaxBurn"),
        LOCK_SHARE_PCT=round(100 * (ch.get("CollateralLockShare") or 0) / 65535), DRAIN_RATIO=round(_fix(ch.get("CollateralDrainRatio", 0)) or 0, 3),
        IMMUNITY=ch.get("ImmunityPeriod", "n/a"), IMMUNITY_D=round((ch.get("ImmunityPeriod") or 0) * 12 / 86400, 1),
        LLM_URL=base_url + "llm.txt", CODE_URL=code_url, CODE_SHA=code_sha, MANIFEST_URL=base_url + "code/MANIFEST.txt",
        CODE_COMMIT_SHORT=git_rev or "n/a",
        SUBMIT_URL=base_url + "v1/submit", HEALTH_URL=base_url + "v1/health", BASE_URL=base_url,
        TLS_NOTE="standard publicly trusted certificate (Let's Encrypt) for the host name above; keep certificate verification on.",
        VALIDATOR_SS58=validator, BUCKET_URL=bucket_url, BUCKET_LIST_URL=bucket_url.split("/v1/")[0] + "/?list-type=2&prefix=v1/&delimiter=/",
        H_1H=", ".join(map(str, hz["1h"])), H_24H=", ".join(map(str, hz["24h"])),
        STRIDE_1H_MIN=bx_data.STRIDE_S["1h"] // 60, STRIDE_24H_MIN=bx_data.STRIDE_S["24h"] // 60, NBINS=D.B,
        STRIDE_1H_S=bx_data.STRIDE_S["1h"], STRIDE_24H_S=bx_data.STRIDE_S["24h"], STRIDE_1H_WIN_S=bx_data.STRIDE_WIN_S["1h"],
        STRIDE_24H_WIN_S=bx_data.STRIDE_WIN_S["24h"], SETTLE_HALF_MIN=bx_data.SETTLE_HALF_MIN, SETTLE_FALLBACK_MIN=bx_data.SETTLE_FALLBACK_MIN,
        SPEC_SIGMA_FROM=_shadow().utc(_shadow().SPEC_SIGMA_FROM),
        SIGMA_PREV_FROM=_shadow().utc(bx.SIGMA_PREV_FROM),
        H0_WIN_FROM=_shadow().utc(bx_data.H0_WIN_FROM), H0_WIN_FROM_1H=_shadow().utc(getattr(bx_data, 'H0_WIN_FROM_POT', {}).get('1h', bx_data.H0_WIN_FROM)), H0_WIN_FROM_EQ=_shadow().utc(getattr(bx_data, 'H0_WIN_FROM_POT', {}).get('24h_eq', bx_data.H0_WIN_FROM)),
        RECENT_FIT_FROM=_shadow().utc(_shadow().RECENT_FIT_FROM),
        SEED_DELAY=_hm(bx.SEED_DELAY_S), UNPAID_MODE=bx.UNPAID_MODE, SPREAD_W=bx.SPREAD_W_BLOCKS,
        LAM=int(D.LAM), LAM_PUB=int(D.LAM_PUB), VALUE_FN=D.VALUE_FN, MIX_ITERS=D.MIX_ITERS, MIX_WARM_ITERS=D.MIX_WARM_ITERS, MIX_FLOOR=D.MIX_FLOOR, NCO=D.NCO, NCOAL=2 * D.NCO, BLOCK_H=bx.BLOCK_S // 3600, FIT_D=bx.FIT_S // 86400, MIN_FIT_ROWS=600,
        POT_1H=round(bx.POTS["1h"], 4), POT_24H_C=round(bx.POTS["24h_crypto"], 4), POT_24H_E=round(bx.POTS["24h_eq"], 4),
        WIN_D=bx.WIN_S // 86400, D0_CAP=bx.D0_CAP, RAMP_D=bx.RAMP_S / 86400, DUST_PCT=int(bx.DUST * 100), KA_PRESENCE_PCT=int(round(bx.KEEPALIVE_PRESENCE * 100)), LEDGER_START=ledger_start,
        MAKEUP_MAX_PCT=int(round(_shadow().MAKEUP_MAX_SHARE * 100)),
        ABSENT_FIT_TEXT=("the median density of the keys that did submit on that row (the house-mixture density p_H(k*) if "
                         "none did), times min(1, exp(m_i)) with m_i the key's own mean log ratio to that median on its "
                         "submitted fit rows (2.7, absent fit rule `median`; see below). Eval rows: the house-mixture density."
                         if D.ABSENT_FIT == "median" else "the house-mixture density p_H(k*)."),
        PUB_DELAY_1H=_hm(C.SUB_PUBLISH_DELAY_S), PUB_DELAY_24H=_hm(C.SUB_PUBLISH_DELAY_S),
        SCORES_NOTE="These tables are the reference Synth CRPS scoring (dry run), not BX pay. BX per-uid per-pot credit is under `bx_pot_credit/` and `latest/bx_pot_credit.json` (section 5.1).",
        BX_DATA_LINE="\n".join([
            "### 5.1 BX per-pot credit",
            "Per-uid, per-pot BX credit and the weights that form the on-chain vector. These tables contain credit, debt,",
            "ramp and weights only: they do not include raw forecasts or path data. Forecasts stay under `submissions/`",
            "and are published only after the delay above.",
            f"- `{bucket_url}latest/bx_pot_credit.json` (also `{base_url}latest/bx_pot_credit.json`): the current epoch,",
            "  one row per (uid, pot). Refreshed when the BX scorer writes a new epoch, and at least every 5 minutes.",
            f"- `{bucket_url}bx_pot_credit/current.parquet`: the same current epoch as Parquet.",
            f"- `{bucket_url}bx_pot_credit/epochs.parquet`: every scored epoch, one row per (epoch, uid, pot).",
            f"- `{bucket_url}bx_pot_credit/blocks.parquet`: every 12 h scoring block, one row per (block start, uid, pot)",
            "  that received non-zero Banzhaf credit, plus `bx_pot_credit/blocks_meta.parquet` for block status even when",
            "  a block has no credited players.",
            "- Current/epoch columns: `uid`, `reg_block`, `hotkey` (current, public), `pot` (`1h`, `24h_crypto`, `24h_eq`),",
            "  `pot_label` (`crypto_1h`, `crypto_24h`, `eq_24h`), `credit_trailing` (nats over the trailing 3-day window),",
            "  `debt` (D1 carry, nats), `v` (= debt + credit_trailing), `ramp`, `pot_weight` (w_r inside the pot),",
            "  `pot_share`, `effective_share` (after redistribute), `contribution` (= effective_share × pot_weight),",
            "  `final_weight` (sum of contributions over pots; this is the BX weight for the epoch), `pot_paid`,",
            "  `redistributed_in`, `redistributed_out`, `at_utc`, `chain_block`, `unpaid_mode`, `ledger_start_utc`.",
            "  final_weight = sum over pots of effective_share × pot_weight (section 4.6). 2.8: `makeup_scale`. While the",
            "  2.7 backdate make-up pays share s (section 4.7), every pot contribution is effective_share × pot_weight × (1 - s)",
            "  (`makeup_scale` = 1 - s; 1 otherwise), and each registration still owed has one more row with `pot` = `makeup`",
            "  (`pot_label` `makeup_2.7_backdate`) whose `contribution` is its make-up weight; final_weight is the sum of all of",
            "  a uid's rows, make-up row included, and the make-up rows sum to s. `latest/bx_pot_credit.json` `makeup` has the",
            "  epoch's share, alpha paid and alpha remaining (null when the make-up is not running).",
            "- Block columns: the block identity and `status` (`provisional` or `FINAL`), `matured` (1 when every horizon",
            "  in the block is priced), `seed_kind` (`fallback` / `post_end` / `final`), `computed_at_utc`, `credit`",
            "  (Banzhaf nats for that block), plus `players`, `rows_fit`, `rows_eval`, `skipped`.",
            "- blocks_meta also has per-block aggregates: `v_all` (held-out log-score gain in nats of the blend of all",
            "  players over the house H on the block's eval rows), `v_house_pub` (gain of H over the base house H0 on the",
            "  same rows: what the published columns add to the house), `sum_credit` (sum of the block's Banzhaf credits;",
            "  Banzhaf credits do not sum to v_all), `pub_cols_fit` / `pub_cols` (published columns with fit data / used",
            "  by the house), `min_fit_share`, `pub_min_fit_share`, `spec_sigma` (true when the block was scored with the",
            "  section 4.1 sigma rule of 1.14), `nco` (1.16: the antithetic coalition pairs the block's stored credits were",
            "  estimated with; 2048 from 1.16; FINAL blocks scored before 1.16 show 512, except the earliest 6 FINAL blocks,",
            "  scored before the field was recorded, which show null), `recent_fit_share` (1.17: 0.5 when the block was scored",
            "  with the recent fit presence rule of section 4.5, 0 or null before), `lam_pub` (1.18: ridge of the published-column",
            "  house step the block was scored with; null on blocks last scored before 1.18, which used 15), `value_fn` (2.0:",
            "  \"mixture\" when the block was scored with the mixture value function of section 4.5, \"loglinear\" when it was",
            "  last scored with the 1.x log-linear blend, which includes every block scored before 2.0), `mix_iters` (2.0: the",
            "  mixture EM cycles the block was scored with, as \"house and all-player/per coalition\", e.g. \"2000/800\"; null on log-linear blocks), `thin_eval_share` (2.2: 0.5 when the block was scored with the thin eval presence rule of section 4.5, 0 or null before), `final_override` (2.2: the id of the one-time operator override applied to that FINAL block's stored credits, section 4.5; null on every other block), `absent_fit` (2.7: \"median\" when the block was scored with the absent-row rule of section 4.5, \"house\" for mixture blocks last scored before 2.7, null on log-linear blocks). Blocks scored before these fields existed show null or false for the fields",
            "  their stored record lacks.",
            "- blocks_meta seed fields: the seed the block's stored credits were scored with, for `seed_kind` `final` and",
            "  (from 1.15) `post_end`; null for `fallback` (a block that has not ended). `seed_target_utc` (final: block end",
            "  + the publication delay; post_end: block end), `seed_block_hash` (0x hash of the first chain block whose",
            "  timestamp is later than seed_target_utc) and `seed` (the derived Banzhaf seed as a decimal string; section",
            "  4.5: final = banzhaf_seed(pot, start, hash), post_end = banzhaf_seed(pot, start, b\"post_end|\" + hash)).",
            "  numpy `default_rng(seed)` drives the coalitions. A post_end seed is fixed once the block has ended (every",
            "  counted forecast of the block arrived before its round start); the block is scored once more with the final",
            "  seed when that exists, and then becomes FINAL.",
            f"- `{bucket_url}bx_pot_credit/rounds.parquet`: one row per extracted stride round (`competition`, `asset`,",
            "  `start_time`, `start_utc`): `sigma` (the sigma_1h the round's forecasts were binned with), `status`",
            "  (`ok:<n>`, `no_sigma`, ...), `n_counted` (counted forecasts) and `has_forecasts`. The scorer uses this",
            "  sigma on rounds with forecasts; elsewhere the section 4.1 sigma (blocks scored before the 1.14 gate used it",
            "  on every listed round). `dvol_ccy`, `dvol` and `dvol_missing` (1.15): the DVOL the house read at round",
            f"  start (last point of dvol.parquet at or before T, from {_shadow().utc(bx.SIGMA_PREV_FROM)} at or before T - 60 s (2.11); at most 6 h old;",
            "  null with dvol_missing = 1 otherwise or",
            "  for assets without DVOL). Aggregates only: no forecast, bin or blend weight (per-key mixture weights of FINAL blocks:",
            f"  {base_url}data/em_weights/README.txt, section 5.3).",
            "  `sigma_last_min` (SYN-106: open minute, Unix seconds, of the last close the stored sigma used; T - 60 s when",
            "  the window is complete) and `sigma_span_min` (minutes spanned by the returns in it); both NULL for rounds",
            "  extracted before these columns were added.",
            f"- `{bucket_url}bx_pot_credit/dvol.parquet` (1.15): the DVOL series exactly as the scorer loads it (`ccy`,",
            "  `ts_ms`, `ts_utc`, `value`, `source`): the Deribit 1-minute backfill (`deribit_backfill`) merged with the",
            "  validator's ~5-minute Deribit DVOL snapshots (`feed_snapshot`, stamped at poll time, value = latest Deribit",
            "  1-minute close then). A backfill point is stamped by its candle OPEN minute, so its close is final 60 s after its stamp.",
            f"  Public Deribit data; the house uses the last point at or before T (from {_shadow().utc(bx.SIGMA_PREV_FROM)}: at or before T - 60 s, section 4.3).",
            f"- `{bucket_url}bx_pot_credit/px1m.parquet`: the Hyperliquid 1-minute closes the scorer uses for the thin",
            "  venues (`asset`, `minute_ts`, `minute_utc`, `close`). Hyperliquid itself serves only the latest 5000 candles.",
            f"- `{bucket_url}bx_pot_credit/binned/competition={{1h,24h}}/date=YYYY-MM-DD/counts.parquet` (2.10, miner request):",
            "  the binned ensemble counts the scorer reads, one row per counted forecast of an extracted stride round, one",
            "  file per competition and UTC day of round start (sorted by asset, start_time, uid). Key columns:",
            "  `competition`, `asset`, `start_time` (unix s), `start_utc`, `uid`, `hotkey`, `n` (paths counted), `sigma` (the",
            "  round's sigma in rounds.parquet). Counts: 4 horizons x 32 bins as 128 uint16 columns `h<minutes>_b<bin 00-31>`",
            "  (1h: h5 h15 h30 h60; 24h: h5 h30 h180 h1440), horizon-major, so `row[count_cols].to_numpy().reshape(4, 32)`",
            "  is the matrix of section 4.2 (bin edges and the exact rule in `binned/schema.json` and the file's Parquet",
            "  metadata). They equal `sn50.bx_density.counts_from_paths(paths, sigma, competition)` on the round's `submissions/`",
            "  paths. A round is in a file only once its `submissions/` partition is public, and a day's file is written once",
            "  all 24 of its hours are (25 h 05 min after the day's last hour). Only counted forecasts of stride rounds: the",
            "  raw `submissions/` stay the source for uncounted submissions and full paths. First data: 2026-11-26.",
            "- A block is recomputed each epoch with a provisional seed until it is priced and its final seed exists",
            f"  (section 4.5). After the ledger start ({ledger_start}) a block is not FINAL until those",
            "  conditions hold; 24h pots need about 26 h after block end.",
        ]),
        PARAMS_JSON=json.dumps(P, indent=1, sort_keys=True),
        CODE_BLOCK="\n".join([
            f"- Tarball (exact code that scores you): {code_url}",
            f"- sha256: {code_sha} (also at {code_url}.sha256); per-file sha256 list: {base_url}code/MANIFEST.txt",
            f"- Code commit: {git_rev or 'n/a'}. The tarball is built from the files the running services load, at every regeneration.",
            "- Contents (see MANIFEST.txt for the exact list): README.md; docs/SCORING_CHANGE_POLICY.md; sn50/ (endpoint ingest, Epistula signature",
            "  check, submission rules, metagraph sync, CRPS reference scorer, publisher, BX credit and pay in bx*.py, the",
            "  running BX scorer bx_shadow.py, the weight setter, the dry-run weights path, this generator); tests/; tools/push_client.py (reference",
            "  miner client), tools/public_backtest.py, tools/public_replay.py (rebuild credit from the public dump) and tools/public_audit.py; web/ (this file's template and changelog); deploy/systemd/",
            "  (service units).",
            "- Canonical Hyperliquid paper-trading strategy: the tarball also contains strategy/ from the running strategy runner.",
            f"  Individual files: {base_url}strategy/code/README.md ; GitHub: https://github.com/unarbos/synth/tree/main/strategy .",
            "  This package is paper trading only and does not affect scoring or weights.",
            "  Each strategy version has a JSON memo: decide(state) reads state.memo and saves a replacement by returning",
            "  StrategyDecision(..., memo=new_memo) on any 1-minute tick. The memo is committed in the same transaction as that",
            "  version's book and positions and is restored on restart. state.memo_missing is true when the memo is missing or unreadable",
            "  (state.memo_error describes unreadable data); state.is_new_book identifies a fresh book. The runner never reconstructs",
            "  a missing memo. If one version fails during a tick, its uncommitted writes are rolled back, its previous state is",
            "  restored, the error is recorded in decision_errors, and the other versions continue.",
            "  Holding a position (keep_existing=True, or no target_position) keeps its units even if price drift takes the book",
            "  above the per-asset or gross limit; risk caps apply to new targets and passive fills.",
            "- Not included: private keys, cloud credentials, firewall configuration, load-test and simulated-miner tooling,",
            "  and internal research notes.",
            "- The CRPS reference scorer and the ingest format check import Synth's validator package",
            "  (github.com/mode-network/synth-subnet).",
            "- Run the BX tests: `pip install numpy scipy pytest bittensor-wallet orjson` then",
            "  `python -m pytest tests/test_bx.py tests/test_redteam_fixes.py tests/test_publication_embargo.py`.",
        ]),
        CHANGELOG=changelog.strip(),
    )
    return render(tmpl, v), psha


def code_index_html(commit: str, tname: str) -> str:
    """A small directory page for /code/, always matching the tarball just published. Times and commits are UTC."""
    commit = commit or "unknown"
    return (
        "<!doctype html>\n<html lang=\"en\">\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>Synth SN50 — code</title>\n<style>\n"
        "  body { margin: 40px auto; max-width: 640px; font: 15px/1.5 ui-sans-serif, system-ui, sans-serif;"
        " color: #d7eef2; background: #0b1214; }\n"
        "  a { color: #3EE8FF; }\n  h1 { font-size: 20px; color: #3EE8FF; }\n"
        "  ul { padding-left: 1.2em; }\n  .note { color: #9ec9d0; font-size: 13px; }\n"
        "  code { color: #7CFFF5; }\n</style>\n"
        "<h1>Synth SN50 validator code</h1>\n"
        f"<p>Public source snapshot. Commit <code>{commit}</code>.</p>\n"
        "<ul>\n"
        f"  <li><a href=\"{tname}\">{tname}</a></li>\n"
        f"  <li><a href=\"{tname}.sha256\">SHA-256 checksum</a></li>\n"
        "  <li><a href=\"MANIFEST.txt\">MANIFEST.txt</a></li>\n"
        "  <li><a href=\"latest.txt\">latest.txt</a></li>\n"
        "</ul>\n"
        "<p class=\"note\">Times and commits are UTC. This directory is read-only.</p>\n"
        "</html>\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--www", default=str(C.WWW)); ap.add_argument("--app", default=str(APP))
    ap.add_argument("--base-url", default=os.environ.get("SN50_PUBLIC_BASE", ""))
    ap.add_argument("--chain-json"); ap.add_argument("--no-chain", action="store_true")
    ap.add_argument("--bx-latest", default=os.environ.get("BX_LATEST", "/srv/sn50/bx/data/latest.json"))
    ap.add_argument("--validator"); ap.add_argument("--bucket-url")
    ap.add_argument("--bucket", action="store_true", help="also upload llm.txt + code to the public bucket")
    ap.add_argument("--dry", action="store_true", help="print to stdout, write nothing")
    ap.add_argument("--stamp", action="store_true", help="write COMMIT + COMMIT.manifest from the packed files and exit")
    ap.add_argument("--commit", help="git hash for --stamp (default: git HEAD of --app)")
    ap.add_argument("--check-drift", action="store_true",
                    help="compare running file hashes to the published MANIFEST and header; write nothing; exit 1 on drift")
    a = ap.parse_args()
    app, www = pathlib.Path(a.app), pathlib.Path(a.www)
    roots = discover_running_roots(app)
    files = resolve_public_files(app, roots)
    if a.stamp:
        commit = (a.commit or os.environ.get("SN50_CODE_COMMIT") or git_head(app) or "").strip()
        if not commit:
            raise SystemExit(" --stamp needs --commit, SN50_CODE_COMMIT, or a git checkout")
        write_stamp(app, commit, files)
        print(f"{utc()} stamped {commit} {len(files)} files")
        return
    if a.check_drift:
        try:
            git_rev = resolve_commit(app, files)
            version = changelog_version(
                files.get("web/llm_changelog.md", b"").decode() or (app / "web" / "llm_changelog.md").read_text()
            )
            tb, tsha, _man = code_tarball(app, files=files)
        except PublishError as e:
            print(f"DRIFT {utc()}")
            print(f"- {e}")
            raise SystemExit(1) from e
        errs = check_drift(www, files, version, git_rev, tsha)
        if errs:
            print(f"DRIFT {utc()} version={version} commit={git_rev} tarball={tsha}")
            for e in errs:
                print(f"- {e}")
            raise SystemExit(1)
        print(f"OK {utc()} version={version} commit={git_rev} tarball={tsha} files={len(files)}")
        return
    try:
        git_rev = resolve_commit(app, files)
    except PublishError as e:
        raise SystemExit(f"refusing to publish: {e}") from e
    tb, tsha, man = code_tarball(app, files=files)
    changelog = files.get("web/llm_changelog.md", b"").decode() or (app / "web" / "llm_changelog.md").read_text()
    try:
        version = changelog_version(changelog)
    except PublishError as e:
        raise SystemExit(f"refusing to publish: {e}") from e
    prev = read_published(www)
    errs = guard_publish(files, version, git_rev, prev)
    if errs:
        raise SystemExit("refusing to publish: " + "; ".join(errs))
    if not (a.base_url or "").endswith("/"):
        raise SystemExit("--base-url (or SN50_PUBLIC_BASE) must be the public endpoint base, ending with /")
    cache = C.STATE / "llm_chain.json"
    chain = json.loads(pathlib.Path(a.chain_json).read_text()) if a.chain_json else (None if a.no_chain else chain_read())
    if chain is None and not a.chain_json:
        try: chain = json.loads(cache.read_text())
        except Exception: chain = None
    elif chain is not None and not a.chain_json and not a.dry:
        # Don't write cache during check-drift/stamp; only a real publish.
        if not a.check_drift and not a.stamp:
            _write(cache, json.dumps(chain).encode())
    try: bxl = json.loads(pathlib.Path(a.bx_latest).read_text())
    except Exception: bxl = None
    validator = a.validator or (C.VALIDATOR_SS58_FILE.read_text().strip() if C.VALIDATOR_SS58_FILE.exists() else "unknown")
    bucket_url = a.bucket_url or (f"https://{C.BUCKET}.s3.{C.BUCKET_REGION}.amazonaws.com/{C.BUCKET_PREFIX}" if C.BUCKET else "")
    tname = f"sn50-validator-{git_rev}.tar.gz"   # named by commit; content hash published alongside
    code_url = f"{a.base_url}code/{tname}"
    ledger = ((bxl or {}).get("ledger_start_utc")
              or os.environ.get("BX_LEDGER_START")
              or utc(int(dt.datetime(2026, 11, 27, tzinfo=dt.timezone.utc).timestamp())))
    if isinstance(ledger, (int, float)):
        ledger = utc(int(ledger))
    text, psha = build(app, a.base_url, chain, bxl, ledger, validator, bucket_url, tsha, code_url, git_rev, files=files)
    bad = leaks("llm.txt", text.replace(a.base_url, "BASE/"))
    if bad:
        raise SystemExit(f"refusing to publish: {bad}")
    if a.dry:
        print(text); return
    _write(www / "code" / tname, tb)
    _write(www / "code" / "MANIFEST.txt", man.encode())
    _write(www / "code" / "latest.txt", f"{tname}\n".encode())
    _write(www / "code" / f"{tname}.sha256", f"{tsha}  {tname}\n".encode())
    if (app / "tools" / "push_client.py").exists():
        _write(www / "push_client.py", (app / "tools" / "push_client.py").read_bytes())
    _write(www / "code" / "index.html", code_index_html(git_rev, tname).encode())
    _write(www / "llm.txt", text.encode())
    _write(www / "llm.md", text.encode())
    if a.bucket and C.BUCKET:   # keep the bucket copy (uploaded once at publisher start) in step
        import boto3
        s3 = boto3.client("s3", region_name=C.BUCKET_REGION)
        for key, data, ct in (("llm.txt", text.encode(), "text/plain; charset=utf-8"),
                              (f"code/{tname}", tb, "application/gzip"),
                              ("code/MANIFEST.txt", man.encode(), "text/plain"),
                              ("code/index.html", code_index_html(git_rev, tname).encode(), "text/html; charset=utf-8"),
                              ("code/latest.txt", f"{tname}\n".encode(), "text/plain")):
            s3.put_object(Bucket=C.BUCKET, Key=C.BUCKET_PREFIX + key, Body=data, ContentType=ct, CacheControl="public, max-age=300")
    print(f"{utc()} llm.txt {len(text)} bytes version {version} params {psha[:12]} code {git_rev} {tsha[:12]} chain {'ok' if chain else 'none'}")


if __name__ == "__main__":
    main()
