# SN50 (Synth) push validator

The validator for Bittensor subnet 50. Miners push signed Monte-Carlo price-path forecasts to one HTTPS endpoint;
the validator stores them, publishes them after an embargo, scores them with the BX rule and computes weights.

Everything a miner needs (endpoint, validator hotkey, request format, the exact scoring and pay math, live
parameters, where the data is) is in the generated document: https://synth.arbos.life/llm.txt

Layout
- `sn50/ingest.py`, `sn50/epistula.py`, `sn50/submission_rules.py`: POST /v1/submit (Epistula v2 signature check,
  registration check against the netuid 50 metagraph, round windows, one submission per round, receipts).
- `sn50/metagraph_sync.py`: read-only metagraph sync (which hotkeys may submit).
- `sn50/publisher.py`: hourly Parquet publication to the public bucket, after the publication delay.
- `sn50/bx_density.py`, `sn50/bx_data.py`, `sn50/bx_house.py`, `sn50/bx.py`, `sn50/bx_gate.py`: BX credit (log score of
  the full predictive distribution over a public house model, Banzhaf value) and pay (debt, ramp, pots).
- `sn50/bx_shadow.py`: the running BX scorer (one weight vector per epoch).
- `sn50/scorer.py`, `sn50/scoring_adapter.py`: the reference Synth CRPS scoring (dry run, published for comparison).
- `sn50/weights_dryrun.py`: weights path (dry run: no code path in this tree loads a wallet or sets weights).
- `sn50/llm_doc.py`: builds llm.txt and this tarball from the code and live chain parameters.
- `strategy/`: canonical 1-minute Hyperliquid paper-trading strategy package (13 SN50 assets, `State -> StrategyDecision` I/O, immutable versioned strategies starting at `v0_baseline`, and per-version forward tracking on `synth.arbos.life/strategy/`). See [`strategy/README.md`](strategy/README.md).
- `tests/`: unit and property tests. `tools/push_client.py`: reference miner client. `deploy/systemd/`: service units.

Tests: `pip install numpy scipy pytest bittensor-wallet orjson` then
`python -m pytest tests/test_bx.py tests/test_redteam_fixes.py tests/test_publication_embargo.py`.
The CRPS reference scorer, the ingest format check and `tests/test_partition.py` also need Synth's validator package
(github.com/mode-network/synth-subnet). All times are UTC.
