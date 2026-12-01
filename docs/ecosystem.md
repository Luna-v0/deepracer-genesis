# Ecosystem

DeepRacer-Genesis is one repository in a small stack. This page is the map: what
each piece is for, and where to read it.

| Piece | What it is for | Where it lives |
|-------|----------------|----------------|
| **deepracer-genesis** | The simulator, the training loop and the ONNX export. Everything else consumes it. | This site, plus the [repository](https://github.com/Luna-v0/deepracer-genesis) |
| **deepracer-studies** | The studies themselves: domain-randomisation ablation fronts, distillation and cross-validation notebooks, and the pipeline scripts that drive them. It contains no simulator code — genesis is a dependency. | [github.com/Luna-v0/deepracer-studies](https://github.com/Luna-v0/deepracer-studies) |
| **dr-onnx** | The ROS 2 node that runs an exported policy on the physical car, behind the stock `inference_pkg` interface. | `Luna-v0/dr-onnx` — repository and docs site pending the community release |
| **race-dashboard** | A local web dashboard over run directories: overview, run table, per-track maps, comparison charts. | No public repository or docs site yet |

## How the pieces fit

```text
deepracer-genesis                    deepracer-studies
  train ─▶ run dir (model.pt,            ablation fronts and
           eval_record.json)  ─────────▶ notebooks, one row per
  export ─▶ policy.onnx +                  run, aggregated
            model_metadata.json
            model_card.json
                 │                            │
                 ▼                            ▼
              dr-onnx                    race-dashboard
        (the car: camera in,      (the same eval_record.json
         steering/speed out)       directories, browsed)
```

Three hand-offs are worth knowing about:

- **Export → car.** `export_policy` writes a bundle; the [deployment
  guide](guides/deployment.md) documents the graph contract, and
  [car calibration](reference/calibration.md) covers the physical side. The
  dr-onnx node reads that bundle unchanged — it cross-checks `model_card.json`
  at load, so a card that disagrees with the graph fails loudly rather than
  driving.
- **Run dirs → dashboard.** A *run* is a directory containing
  `eval_record.json`; the dashboard only reads files and treats a run root as a
  tree to scan. There is no database and no import step.
- **Studies → genesis.** Ablations are authored in deepracer-studies against a
  pinned genesis revision, so a result is only reproducible with the pair named
  in that study's own record.

## What this means for you

If you are here to train a policy, nothing above applies yet: start at the
[quick start](quickstart.md). If you are here to drive a physical car, read the
[deployment guide](guides/deployment.md) first, then the dr-onnx material once
it is published. If a link is missing above, the piece is not public yet — this
page does not point at anything that does not exist.
