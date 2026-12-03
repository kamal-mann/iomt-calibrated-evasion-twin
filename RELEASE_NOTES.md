# Release notes

## v1.0 (2026-12)

First public release, accompanying the paper "Calibrated Evasion of IoMT Gateway Intrusion Detectors: A Per-Device
Digital Twin Makes Evasion Harder".

Changes made for publication:
- One commit without the development history; machine paths, user and host names in logs and result files are
  replaced by placeholders (`<repo>`, `<home>`, `user`, `host`).
- `PROTOCOL.md` is published as frozen, with every dated amendment. It refers to an internal planning document
  (`plan.md`) that is not part of the release; the protocol states every hypothesis and rule itself.
- `results/` holds the metrics, verdicts and summaries (JSON, CSV) of every reported run. Per-window outputs
  (`*.npz`) and model weights (`*.pt`) are archived separately on Zenodo. Pickles (`*.pkl`, the fitted twin and state
  estimator) are not published: loading a pickle runs code, so they are rebuilt from the released code.
- `paper_tools/` holds the scripts that build the paper's tables and figures.
