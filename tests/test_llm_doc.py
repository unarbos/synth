"""llm.txt generator: renders every placeholder, deterministic code tarball, allowlist only, no internal hosts."""
import json, re, tarfile, io, pathlib
from sn50 import llm_doc as L

APP = pathlib.Path(L.__file__).resolve().parents[1]
CHAIN = {"Burn": 800000000, "MinBurn": 800000000, "MaxBurn": 100000000000, "BurnIncreaseMult": {"bits": 27670116110564327424},
         "BurnHalfLife": 1000, "CollateralLockShare": 32768, "CollateralDrainRatio": {"bits": 18446744073709551616},
         "ImmunityPeriod": 65535, "Tempo": 360, "MaxAllowedUids": 256, "block": 1}


def _doc():
    tb, tsha, man = L.code_tarball(APP)
    text, psha = L.build(APP, "https://endpoint.example/", CHAIN, {"mode": "preview", "P_tao_per_nat_by_pot": {"1h": 0.4}},
                         "2026-11-27T00:00:00Z", "5Validator", "https://bucket.example/v1/", tsha,
                         f"https://endpoint.example/code/sn50-validator-{tsha[:12]}.tar.gz", "abc1234", now=0)
    return text, psha, tb, tsha


def test_renders_and_reads_live_params():
    text, psha, _, _ = _doc()
    assert "{{" not in text and "None" not in text
    assert "There is no website" not in text
    assert "https://synth.arbos.life/" in text
    assert "The website is" in text
    assert re.search(r"(?m)^version: 2\.39$", text)
    assert "h0_base_window_from_utc" in text and "[b0 - 10 d, b0 - 3 d)" in text and "2026-12-13T00:00:00Z" in text   # 2.14 H0 window documented
    assert not re.search(r"(?m)^version: 1\.4\+", text)
    assert "at or before T - 60 s" in text and "OPEN minute" in text and "sigma_prev_from_utc" in text   # 2.11 DVOL cut documented
    assert "multiplies the price by 1.5" in text and "50% of what you pay is locked" in text and "0.8 TAO" in text
    js = re.search(r"```json\n(\{\n.*?\n\})\n```", text, re.S).group(1)
    import hashlib
    assert hashlib.sha256(L.canon(json.loads(js)).encode()).hexdigest() == psha     # the published hash checks out
    assert json.loads(js)["max_per_prompt"] == 1 and json.loads(js)["bx"]["d0_cap_nats"] == 1.0
    assert json.loads(js)["bx"]["no_entry_debt_for_registrations_before_utc"] == "2026-11-30T00:00:00Z"
    assert json.loads(js)["bx"]["pay_blocks_from_utc"] == {"1h": "2026-11-30T00:00:00Z", "24h_crypto": "2026-11-29T12:00:00Z",
                                                          "24h_eq": "2026-11-29T12:00:00Z"}
    assert json.loads(js)["bx"]["d0_repriced_registrations_from_utc"] == "2026-11-30T00:00:00Z"
    assert json.loads(js)["bx"]["d0_without_P"] == "cap"


def test_code_tarball_deterministic_and_allowlisted():
    a = L.code_tarball(APP); b = L.code_tarball(APP)
    assert a[1] == b[1]
    names = tarfile.open(fileobj=io.BytesIO(a[0]), mode="r:gz").getnames()
    assert all(n.startswith("sn50-validator/") for n in names)
    assert not any(re.search(r"/(attack|research)/|/deploy/(?!systemd/)|keys\.py|sim_|loadtest|shapley|r10_|\.env$|nft", n) for n in names)
    assert "sn50-validator/README.md" in names and "sn50-validator/sn50/bx.py" in names


def test_no_internal_hosts_or_secrets():
    text, _, tb, _ = _doc()
    blob = text + tarfile.open(fileobj=io.BytesIO(tb), mode="r:gz").extractfile("sn50-validator/sn50/config.py").read().decode()
    assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", text)          # only the base URL we passed in
    for bad in ("BEGIN PRIVATE", "mnemonic =", "verify=false", "self-signed"):
        assert bad not in blob.lower()
    assert "TEST deployment" not in text and "TEST" not in text.split("## 8.")[0]
    assert not L.leaks("llm.txt", text)


def test_leak_guard_catches_secrets_and_location_hints():
    assert L.leaks("x", "host " + ".".join(["10", "1", "2", "3"])) and L.leaks("x", "AKIA" + "ABCDEFGHIJKLMNOP")
    assert not L.leaks("x", "uvicorn --host 127.0.0.1")


def test_no_players_prints_na_not_nan():
    tb, tsha, man = L.code_tarball(APP)
    for P in ({"1h": None, "24h_crypto": None, "24h_eq": None}, {"1h": float("nan"), "24h_crypto": float("inf")}, None):
        text, _ = L.build(APP, "https://endpoint.example/", CHAIN, {"mode": "preview", "P_tao_per_nat_by_pot": P},
                          "2026-11-27T00:00:00Z", "5Validator", "https://bucket.example/v1/", tsha, "u", "abc1234", now=0)
        line = [l for l in text.splitlines() if "BX live inputs" in l][0]
        assert "n/a (no players yet)" in line and not re.search(r"\b(nan|inf|null|None)\b", line, re.I)
    text, _ = L.build(APP, "https://endpoint.example/", CHAIN, {"P_tao_per_nat_by_pot": {"1h": 0.1875, "24h_crypto": None}},
                      "2026-11-27T00:00:00Z", "5Validator", "https://bucket.example/v1/", tsha, "u", "abc1234", now=0)
    assert "1h 0.1875" in text and "24h_crypto n/a (no players yet)" in text


def test_launch_mode_says_scoring_is_live():
    tb, tsha, man = L.code_tarball(APP)
    text, _ = L.build(APP, "https://endpoint.example/", CHAIN,
                      {"mode": "launch", "ledger_start_utc": "2026-11-26T23:35:00Z",
                       "P_tao_per_nat_by_pot": {"1h": 0.4}},
                      "2026-11-26T23:35:00Z", "5Validator", "https://bucket.example/v1/", tsha,
                      "https://endpoint.example/code/sn50-validator-abc.tar.gz", "abc1234", now=0)
    assert "Scoring is live" in text
    assert "2026-11-26T23:35:00Z" in text
    assert "not set (dry run)" not in text
    assert "at cutover" not in text.split("## 8.")[0]
    assert "Weights are set on chain" in text
    assert "bx_pot_credit" in text and "section 5.1" in text
    assert not L.leaks("llm.txt", text)


def test_changelog_version_and_stamp_guards():
    import hashlib, os, tempfile
    from pathlib import Path
    from sn50.llm_doc import (changelog_version, guard_publish, write_stamp, read_stamp,
                              resolve_commit, resolve_public_files, manifest_diffs,
                              check_drift, PublishError)

    cl = (APP / "web" / "llm_changelog.md").read_text()
    assert changelog_version(cl) == "2.39"
    try:
        changelog_version("no version here")
        assert False
    except PublishError:
        pass

    files = resolve_public_files(APP)
    assert "sn50/bx_density.py" in files and "deploy/systemd/sn50-llmtxt.path" in files and "docs/SCORING_CHANGE_POLICY.md" in files
    man = {rel: hashlib.sha256(data).hexdigest() for rel, data in files.items()}
    assert guard_publish(files, "1.6", "abc1234", {"version": "1.6", "commit": "abc1234", "manifest": man}) == []

    dirty = dict(files)
    dirty["sn50/bx_density.py"] = files["sn50/bx_density.py"] + b"\n"
    errs = guard_publish(dirty, "1.6", "abc1234", {"version": "1.6", "commit": "abc1234", "manifest": man})
    assert any("scoring files" in e and "still 1.6" in e for e in errs)
    assert any("commit label is still abc1234" in e for e in errs)

    assert guard_publish(dirty, "1.7", "def5678", {"version": "1.6", "commit": "abc1234", "manifest": man}) == []

    dirty2 = dict(files)
    dirty2["README.md"] = files["README.md"] + b"\n"
    errs = guard_publish(dirty2, "1.6", "abc1234", {"version": "1.6", "commit": "abc1234", "manifest": man})
    assert any("public code changed but changelog version is still 1.6" in e for e in errs)

    with tempfile.TemporaryDirectory() as d:
        app = Path(d)
        write_stamp(app, "abcdef1", files)
        rev, stamped = read_stamp(app)
        assert rev == "abcdef1"
        assert manifest_diffs(files, stamped) == []
        os.environ.pop("SN50_CODE_COMMIT", None)
        assert resolve_commit(app, files) == "abcdef1"
        try:
            resolve_commit(app, dirty)
            assert False
        except PublishError as e:
            assert "COMMIT.manifest" in str(e)

        www = app / "www"
        www.mkdir()
        assert check_drift(www, files, "1.6", "abcdef1", "0" * 64) == ["no published llm.txt"]


def test_tarball_uses_running_root_overlay():
    import tempfile
    from pathlib import Path
    from sn50.llm_doc import resolve_public_files, PublishError
    with tempfile.TemporaryDirectory() as d:
        bx = Path(d) / "bx" / "sn50"
        bx.mkdir(parents=True)
        (bx / "bx_density.py").write_bytes(b"not-the-app-copy\n")
        try:
            resolve_public_files(APP, {"app": APP, "bx": Path(d) / "bx"})
            assert False, "should have refused a mixed bx_density"
        except PublishError as e:
            assert "bx_density.py" in str(e) and "differ" in str(e)

        setter = Path(d) / "setter"
        (setter / "sn50").mkdir(parents=True)
        body = (APP / "sn50" / "weight_setter.py").read_bytes()
        (setter / "sn50" / "weight_setter.py").write_bytes(body)
        files = resolve_public_files(APP, {"app": APP, "bx": APP, "setter": setter})
        assert files["sn50/weight_setter.py"] == body

        # if the app tree has no copy, the running setter still supplies the file
        only = Path(d) / "emptyapp"
        only.mkdir()
        body2 = b"# running setter only\n"
        (setter / "sn50" / "weight_setter.py").write_bytes(body2)
        files = resolve_public_files(only, {"app": only, "setter": setter})
        assert files["sn50/weight_setter.py"] == body2


def test_frozen_trial_switch_rule_in_both_docs():
    s = "A trial with its own frozen file keeps the switch rule of that file."
    policy = (APP / "docs" / "SCORING_CHANGE_POLICY.md").read_text()
    assert s in policy.split("## 1.", 1)[1].split("## 2.", 1)[0]
    text = _doc()[0]
    assert s in text.split("### 4.9 ", 1)[1].split("## 5.", 1)[0]
