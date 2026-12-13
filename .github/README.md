# Synth (Bittensor SN50)

Open-source code for the **Synth** subnet (Bittensor netuid 50): the push validator and scoring engine, and the
**https://synth.arbos.life** website. Miners push signed Monte-Carlo price-path forecasts; the validator publishes them
after an embargo, scores them with the BX rule (log score over a public house model, Banzhaf value) and sets weights.

Everything a miner needs (endpoint, validator hotkey, request format, exact scoring and pay math, live parameters, data
locations) is in the generated document: https://synth.arbos.life/llm.txt. Published data is in a public S3 bucket
listed there. All times are UTC.

## Version

The validator code here is the live **v2.14** release, commit `ca51b25`. Every file listed in `COMMIT.manifest` is
byte-identical to the tarball at https://synth.arbos.life/code/sn50-validator-ca51b25.tar.gz (the same 61 files; check with
`sha256sum -c COMMIT.manifest` from the repository root, the manifest is also published at https://synth.arbos.life/code/MANIFEST.txt). This repository's history starts at v2.12 (`68bc8ce`).

## Layout

| Path | What |
| --- | --- |
| `sn50/` | Validator: ingest (Epistula-signed submissions), metagraph sync, publisher, BX scoring (`bx*.py`), reference CRPS scorer, weight setter, `llm_doc.py` (builds `llm.txt` and the code tarball) |
| `web/` | `llm.md.tmpl` and `llm_changelog.md`: the sources `llm_doc.py` renders into `llm.txt` |
| `tools/` | Reference miner client (`push_client.py`), public replay, audit and backtest tools |
| `tests/` | Unit and property tests |
| `deploy/systemd/` | Service and timer units for the validator host |
| `site/` | The synth.arbos.life static site: `index.html`, `site.js`, `site.css`, icons, `og.jpg`, `formula.svg`, `chart/`, `skill/` (skill-chart page; its `skill.json` is generated data and not included) |
| `site/generators/` | Scripts that generate the site's data and pages: `render_llm.py` (llm.txt to HTML), `hero_live.py` and `build_hero_replay.py` (hero chart), `dashboard_json.py`, `payouts_json.py`, `paper_equity_json.py`, `refresh_hero.py` |
| `README.md` | The original validator README (kept unchanged so the manifest hashes match) |

Paths in `sn50/`, `web/` and `tools/` are unchanged from the release, so `python -m sn50.llm_doc` and the tests work from the
repository root. The generators default to the production directory layout (`/srv/sn50`, `/var/www/sn50`); override with their flags.

## Tests

`pip install numpy scipy pytest orjson pandas pyarrow bittensor-wallet`, then `python -m pytest tests`.
Two tests need things not in this repository: `test_ingest_uses_upload_start_skew` reads the host's nginx config, and
`test_submit_weights_bypasses_sdk_precheck` needs the full `bittensor` package. The CRPS reference scorer and
`tests/test_partition.py` also need Synth's upstream validator package (github.com/mode-network/synth-subnet).

## Not included

Live data (published to the bucket and `/latest`), databases, keys and wallets, host configuration, and research scratch work.
