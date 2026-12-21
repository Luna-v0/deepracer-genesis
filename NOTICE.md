# Third-party assets and notices

This repository's own source is MIT (see `LICENSE`). It also ships or references
assets that come from other projects and keep their original licences.

| asset | origin | licence |
|---|---|---|
| Track meshes (`deepracer_genesis/assets/tracks/**`, `.dae`/`.obj`/textures) | AWS DeepRacer simulator assets, redistributed through the community forks of `deepracer-simapp` / `deepracer-env` | Apache-2.0 / AWS DeepRacer software licence, as shipped upstream |
| Route definitions (`routes/**`, `(W, 6)` waypoint files) | same as above | same as above |
| Car model (`assets/car/**`, URDF/xacro/STL) | AWS DeepRacer hardware description, via the community forks | same as above |
| World/environment files under `assets/**/worlds/` | DeepRacer simulation environment | same as above |

## No AWS affiliation

"AWS", "DeepRacer" and the DeepRacer logo are trademarks of Amazon.com, Inc. or
its affiliates. This project is independent: it is not affiliated with, endorsed
by, or sponsored by Amazon Web Services. "DeepRacer" appears here only to
describe the hardware and the simulator this project interoperates with, which
is nominative use.

## What that means for redistribution

- You may redistribute this repository's own code under MIT.
- For the track and car assets, you inherit the upstream terms: keep the
  notices, do not imply AWS endorsement, and check the upstream licence text
  before commercial redistribution.
- Models you train (`runs/*/export/**`) are yours; they contain no upstream
  assets.

If you are unsure whether a specific file is ours or upstream, it is almost
certainly upstream: everything under `assets/` came from the DeepRacer
simulator, everything under `deepracer_genesis/` (except `assets/`) is ours.
