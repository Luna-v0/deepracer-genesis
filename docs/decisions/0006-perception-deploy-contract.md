# 0006 — Perception deploy contract: a versioned feature schema in ONNX metadata

- Status: accepted
- Date: 2026-12-11

## Context

The perception CNN's output channels were an unwritten contract: a consumer had
to know from `perception_card.json` or source that channel 0 was `lateral`,
channel 2 was `speed`, and so on. Nothing in the graph itself said which
checkpoint produced it, which channel order it used, or whether it came from
the 7-channel encoder or the pruned 6-channel variant. A model copied to the car
could therefore be run against the wrong feature assembler with no error — the
first symptom would be a wrong steering command.

Two interrupted work sessions left the exporter half (`perception/schema.py`)
and the car-side consumer without a joined-up contract. This ADR records the
contract they were implementing and the reconciliation that finished it.

## Decision

1. Every perception export carries a **feature schema** document:
   - as canonical JSON in the ONNX `metadata_props` map,
   - and as a readable `perception_schema.json` sidecar beside the graph.

2. Two versions are registered:

   | Version | Channels | Status |
   |---|---|---|
   | `perception-features/1` | `lateral, heading, speed, yaw_rate, beta, curv@1m, curv@3m` (7) | current production |
   | `perception-features/2` | `lateral, heading, speed, yaw_rate, curv@1m, corner_kappa` (6) | pruned export variant; no 28-input actor is wired yet |

3. The schema travels as four ONNX metadata properties:

   | Key | Value |
   |---|---|
   | `feature_schema` | the whole document, canonical JSON (sorted keys, `,`/`:` separators, UTF-8) |
   | `feature_schema_version` | `perception-features/N` |
   | `feature_schema_sha256` | sha256 of the canonical JSON bytes |
   | `source_checkpoint_sha256` | sha256 of the exported checkpoint file |

4. The car validates the schema at every model load (startup preload or the
   `load_model` service). A schema that is present but disagrees with the graph
   is a hard startup error naming **expected** and **found**. A legacy artifact
   with no schema at all still loads, with a warning — pre-schema models must
   never brick the car.

## Schema format

The document has eleven top-level keys. `channel_order` is a fixed sentence, not
free text: `output channel i is channels[i].name`. Each channel gives the
physical unit and the inverse normalisation (`physical = value * scale + mean`;
every current channel has `mean = 0`).

### Example document (`perception-features/1`, 7 channels)

```json
{
  "kind": "perception_cnn",
  "schema_version": "perception-features/1",
  "channel_count": 7,
  "channel_order": "output channel i is channels[i].name",
  "channels": [
    {
      "index": 0,
      "name": "lateral",
      "mean": 0.0,
      "scale": 1.0,
      "unit": "half-widths",
      "transform": "lateral_m * dir_sign / max(half_width_m, 0.1)"
    },
    {
      "index": 1,
      "name": "heading",
      "mean": 0.0,
      "scale": 3.141592653589793,
      "unit": "rad",
      "transform": "heading_err_rad / pi"
    },
    {
      "index": 2,
      "name": "speed",
      "mean": 0.0,
      "scale": 4.0,
      "unit": "m/s",
      "transform": "v_forward_mps / 4.0"
    },
    {
      "index": 3,
      "name": "yaw_rate",
      "mean": 0.0,
      "scale": 5.0,
      "unit": "rad/s",
      "transform": "yaw_rate_radps / 5.0"
    },
    {
      "index": 4,
      "name": "beta",
      "mean": 0.0,
      "scale": 0.5,
      "unit": "rad",
      "transform": "atan2(v_lateral_mps, max(v_forward_mps, 0.05)) / 0.5"
    },
    {
      "index": 5,
      "name": "curv@1m",
      "mean": 0.0,
      "scale": 2.5,
      "unit": "1/m",
      "transform": "track_curvature@1.0m_1pm / 2.5"
    },
    {
      "index": 6,
      "name": "curv@3m",
      "mean": 0.0,
      "scale": 2.5,
      "unit": "1/m",
      "transform": "track_curvature@3.0m_1pm / 2.5"
    }
  ],
  "frame_stack": 4,
  "frame_interval_s": 0.07,
  "image": {
    "height": 120,
    "width": 160,
    "layout": "NCHW",
    "color_order": "RGB",
    "value_range": [0.0, 1.0],
    "stack_order": "oldest_first (newest frame = last 3 channels)",
    "stack_priming": "repeat_first_frame (never zeros)"
  },
  "input": {
    "name": "FRONT_FACING_CAMERA",
    "shape": [1, 12, 120, 160],
    "dtype": "float32"
  },
  "output": {
    "name": "perception",
    "shape": [1, 7],
    "dtype": "float32"
  },
  "source_checkpoint_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
}
```

### Canonical bytes and digest

`feature_schema_sha256` is not sha256 of the sidecar file as written: the
sidecar is pretty-printed for humans. Both sides first re-serialise the parsed
document with sorted keys and stripped separators
(`json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`)
and hash those bytes. The node also requires the embedded `feature_schema`
string to equal that canonical form byte for byte, so editing the metadata
without re-exporting is rejected even if the digest property is left in place.

### The two schemas side by side

| | `perception-features/1` | `perception-features/2` |
|---|---|---|
| Version string | `perception-features/1` | `perception-features/2` |
| Output count | 7 | 6 |
| 0 | `lateral` (half-widths, ×1) | `lateral` (half-widths, ×1) |
| 1 | `heading` (rad, ÷π) | `heading` (rad, ÷π) |
| 2 | `speed` (m/s, ÷4) | `speed` (m/s, ÷4) |
| 3 | `yaw_rate` (rad/s, ÷5) | `yaw_rate` (rad/s, ÷5) |
| 4 | `beta` (rad, ÷0.5) | `curv@1m` (1/m, ÷2.5) |
| 5 | `curv@1m` (1/m, ÷2.5) | `corner_kappa` (1/m, ÷2.5) |
| 6 | `curv@3m` (1/m, ÷2.5) | — |
| Input | `FRONT_FACING_CAMERA` `(1, 12, 120, 160)` | same |
| Output | `perception` `(1, 7)` | `perception` `(1, 6)` |
| Frame stack | 4 RGB frames, oldest first | same |
| Writer | `SCHEMA_V1_CURRENT7` | `SCHEMA_V2_PRUNED6` |

`corner_kappa` is the signed mean curvature of the next corner within 8 m,
zero when no corner is in range. It is a distinct version rather than a v1
variant because both the channel names and the count change.

## Implementation map

### Exporter side (deepracer-genesis, source of truth)

| Concern | Where |
|---|---|
| Constants (`SIDECAR_NAME`, metadata keys, I/O names), errors | `deepracer_genesis/perception/schema.py:18-41` |
| Document model, validation, canonical JSON/digest | `deepracer_genesis/perception/schema.py:81-401` |
| The two registered versions | `deepracer_genesis/perception/schema.py:427-462` |
| ONNX metadata block builder | `deepracer_genesis/perception/schema.py:529-543` |
| Embed metadata / write sidecar | `deepracer_genesis/perception/schema.py:546-588` |
| Read + digest/version/checkpoint verification | `deepracer_genesis/perception/schema.py:607-646` |
| Cross-check embedded vs sidecar | `deepracer_genesis/perception/schema.py:649-679` |
| Checkpoint hash | `deepracer_genesis/deploy/perception_onnx.py:238-274` |
| Schema resolution/inference | `deepracer_genesis/deploy/perception_onnx.py:277-320` |
| Export + embed + verify | `deepracer_genesis/deploy/perception_onnx.py:323-475` |

### Consumer side (lcc `dr-onnx`, source of truth; no commits)

| Concern | Where |
|---|---|
| Dependency-free ONNX metadata reader (pure protobuf) | `dr_onnx/schema.py:361-383` |
| Embedded schema verification (digest/version/checkpoint) | `dr_onnx/schema.py:385-421` |
| Model-vs-schema names/shapes, expected-vs-found errors | `dr_onnx/schema.py:476-509` |
| Legacy-warning / sidecar-fallback policy | `dr_onnx/schema.py:514-599` |
| Model lifecycle calls validation on every load | `inference_pkg/inference_pkg/policy_session.py:129-154` |
| Node logs schema version or legacy warning | `inference_pkg/inference_pkg/inference_node.py:209-216` |
| On-car perception chain validates the CNN at startup | `scripts/e2e_drive.py:111-127` |
| Node-side tests (17) | `tests/test_schema.py` |

The consumer deliberately duplicates the schema reader rather than importing
`deepracer_genesis`: the car runs Python 3.8.5 with no `onnx` package and
cannot install one, so the reader is a ~250-line protobuf metadata walk over
the first ModelProto fields. Only `metadata_props` (field 14) and its
`StringStringEntryProto` key/value (fields 1 and 2) matter.

## Operator procedure: deploying a perception model to the car

1. **Export on the workstation** (genesis-free process):

   ```python
   from deepracer_genesis.deploy.perception_onnx import export_perception_cnn

   export_perception_cnn("runs/cnn/perception.pt", "export/perception",
                         schema="1")          # or schema="2" for the pruned set
   ```

   `schema=None` infers v1 only for a stock 7-channel, 12-channel-input,
   120×160 checkpoint; anything else exports legacy (no metadata), with a
   warning.

2. **Verify the artifact before copying it.** The export already calls
   `verify_artefact_schema`, so a clean return means the embedded document and
   sidecar are byte-identical. To check later:

   ```python
   from deepracer_genesis.perception.schema import verify_artefact_schema
   verify_artefact_schema("export/perception/perception.onnx")  # raises on mismatch
   ```

3. **Copy the bundle to the car** (stock EVO at `192.168.0.103`; see
   `dr-onnx/car/README.md`):

   ```
   perception_clean/
     perception.onnx
     perception_schema.json      # recommended: operator-readable mirror
     perception_card.json        # human-readable facts
   policy/
     actor.onnx
     actor_card.json
   ```

   The embedded metadata is authoritative, so `perception_schema.json` may be
   omitted; keeping it lets an operator inspect the contract without `onnx`.
   Never ship a sidecar that does not match the graph: the loader refuses it.

4. **Run it.** The separated chain (`car-drive`, `car-kit`, or `e2e_drive.py`)
   loads the CNN through `dr_onnx/schema.check_model_schema` at startup:

   ```
   python3 ~/e2e_drive.py --bundle ~/perception_bundle --perception clean \
       --throttle-scale 0.45 --forward-sign 1 --max-seconds 45
   ```

   Expected log: `Loaded ... frame_stack=4 ... Feature schema
   perception-features/1 verified against the graph`. A legacy model logs
   `carries no feature_schema metadata; treating it as a legacy 7-channel
   perception model ...` and continues.

5. **If the node runs a single ONNX actor** (`inference_pkg` with `model_path`
   preload or the console's Load model), the same validation runs inside
   `PolicySession.load`; a versioned actor graph logs its schema, a legacy one
   warns. A mismatch returns `error=1` from `load_model` and leaves the
   previously loaded model serving.

6. **Rollback** is file replacement: put the previous `perception.onnx` back
   (and its sidecar) and restart the driver/node. An older model without
   metadata still starts, so rollback can never be blocked by the new check.

## Failure modes

| Condition | Result |
|---|---|
| Embedded schema digest/version/checkpoint disagree with the document | `SchemaMismatchError` with both values named |
| Embedded document is valid JSON but not canonical | `SchemaMismatchError` (`not in canonical form`) |
| Sidecar differs from the embedded document | `SchemaMismatchError` listing the differing top-level keys |
| Graph output width/name or input shape/name differs from the schema | `SchemaMismatchError` naming **expected** and **found** |
| No metadata anywhere, 7 output channels | starts; warning naming the legacy assumption |
| No metadata anywhere, other output width | starts; warning that validation was skipped |
| No metadata, sidecar present (perception loader) | validates against the sidecar; logs that it did |

## What still blocks a real-world test

- **No camera timestamps.** `FAST-NODE.md:35` records that the car's frames
  carry no capture timestamps, so `frame_interval_s` and the 4-frame stack
  spacing can only be approximated by receive time; the schema can state what
  the model was trained with but the car cannot prove it reproduced it.
- **No encoders/odometry in the control path.** The 22 onboard features are
  error terms built from the CNN's own `speed` and `yaw_rate` outputs; the car
  has no measured speed or yaw rate to validate those channels against. A
  schema mismatch check protects channel order, not physical accuracy.
- **v2 has no actor.** The pruned 6-channel schema exports and validates, but
  `dr_onnx/policy_features.py` and the actors in hand consume 29 inputs
  (7 camera + 22 onboard). Driving v2 needs a 28-input actor and a matching
  feature assembler, which is not wired.
- **OpenVINO 2021.1 acceptance is unverified here.** The metadata is additive
  `ModelProto.metadata_props`; onnxruntime reloads both versions, but the car's
  IECore importer could not be exercised on lcc (OpenVINO is not installed
  there). One on-car `IECore.read_network(perception.onnx)` is still owed.

## Consequences

- A perception artifact now identifies its own channel order and provenance;
  the car can refuse a graph that would silently mis-map features.
- Legacy models keep working, so the check is deployable before every model on
  disk has been re-exported.
- The contract lives in two implementations (Python generator, Python 3.8
  reader). They are held together by canonical bytes and the digest; a format
  change must bump `perception-features/N` rather than edit v1 in place.
- The sidecar is a convenience/mirror, never the sole authority when embedded
  metadata exists.
