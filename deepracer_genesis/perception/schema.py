"""Versioned feature schema for an exported perception encoder.

The schema is the deploy contract: what each output channel means, in order,
how it is normalised, and the camera stack the graph expects. It travels in
the ONNX metadata and in a sidecar JSON, and the two are cross-checked.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any

#: Sidecar file written beside ``perception.onnx``; readable mirror of the
#: schema embedded in the graph metadata.
SIDECAR_NAME = "perception_schema.json"

#: ONNX metadata key holding the canonical JSON of the whole schema document.
METADATA_KEY = "feature_schema"
#: ONNX metadata key holding the schema version (for cheap routing).
VERSION_KEY = "feature_schema_version"
#: ONNX metadata key holding sha256(canonical schema JSON).
DIGEST_KEY = "feature_schema_sha256"
#: ONNX metadata key holding the source checkpoint hash (duplicated from the
#: schema document so a loader can log provenance without parsing it).
CHECKPOINT_KEY = "source_checkpoint_sha256"

#: Names the exported graph must use, matching the AWS sensor dispatch and
#: the historical perception export.
INPUT_NAME = "FRONT_FACING_CAMERA"
OUTPUT_NAME = "perception"


class SchemaError(ValueError):
    """A schema document is malformed or disagrees with the model geometry."""


class SchemaMismatchError(RuntimeError):
    """The embedded schema and the sidecar (or its digest) disagree."""


@dataclass(frozen=True)
class ChannelSpec:
    """One output channel's physical meaning and inverse normalisation.

    The exported value is ``(physical - mean) / scale``; a consumer recovers
    the physical value as ``value * scale + mean``.

    Attributes:
        name: Stable channel name used by the node to look channels up.
        scale: Divisor applied to the physical target at training time.
        mean: Subtracted before scaling; zero for every current channel.
        unit: Physical unit of ``value * scale + mean``.
        transform: Human-readable formula the scale implements.
    """

    name: str
    scale: float
    mean: float = 0.0
    unit: str = ""
    transform: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe representation of this channel.

        Returns:
            A dict with name, mean, scale, unit and transform.
        """
        return {
            "name": self.name,
            "mean": float(self.mean),
            "scale": float(self.scale),
            "unit": self.unit,
            "transform": self.transform,
        }


@dataclass(frozen=True)
class FeatureSchema:
    """One immutable version of the perception output contract.

    Attributes:
        schema_version: Version string such as ``perception-features/1``.
        channels: Output channels in graph order (index == position).
        frame_stack: RGB frames stacked along the channel axis.
        image_hw: Frame height and width the graph accepts.
        frame_interval_s: Seconds between stacked frames at training, or None
            when the source checkpoint predates the field.
        source_checkpoint_sha256: sha256 of the exported checkpoint file.
        kind: Model family; only ``perception_cnn`` is defined here.
        input_name: ONNX input name.
        output_name: ONNX output name.
        color_order: Camera colour order of the input.
        value_range: Float range the uint8 camera frames are scaled into.
        stack_order: Where the newest frame sits in the channel stack.
        stack_priming: How a fresh episode fills the first ``frame_stack``.
    """

    schema_version: str
    channels: tuple[ChannelSpec, ...]
    frame_stack: int
    image_hw: tuple[int, int]
    frame_interval_s: float | None = None
    source_checkpoint_sha256: str = ""
    kind: str = "perception_cnn"
    input_name: str = INPUT_NAME
    output_name: str = OUTPUT_NAME
    color_order: str = "RGB"
    value_range: tuple[float, float] = (0.0, 1.0)
    stack_order: str = "oldest_first (newest frame = last 3 channels)"
    stack_priming: str = "repeat_first_frame (never zeros)"

    @property
    def channel_count(self) -> int:
        """Return the number of output channels.

        Returns:
            The length of the channel tuple.
        """
        return len(self.channels)

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Return the output channel names in graph order.

        Returns:
            A tuple of channel names.
        """
        return tuple(channel.name for channel in self.channels)

    @property
    def in_channels(self) -> int:
        """Return the stacked input channel count (``3 * frame_stack``).

        Returns:
            The number of channels the graph reads.
        """
        return 3 * self.frame_stack

    @property
    def input_shape(self) -> list[int]:
        """Return the static NCHW input shape.

        Returns:
            ``[1, 3 * frame_stack, height, width]``.
        """
        h, w = self.image_hw
        return [1, self.in_channels, h, w]

    @property
    def output_shape(self) -> list[int]:
        """Return the static output shape.

        Returns:
            ``[1, channel_count]``.
        """
        return [1, self.channel_count]

    def validate(self) -> None:
        """Check the schema is internally consistent.

        Raises:
            SchemaError: If a version, channel, timing or shape field is
                missing or contradicts another field.
        """
        if not self.schema_version.startswith("perception-features/"):
            raise SchemaError(
                f"schema_version must look like 'perception-features/N'; "
                f"got {self.schema_version!r}")
        if self.kind != "perception_cnn":
            raise SchemaError(f"unsupported model kind {self.kind!r}")
        if not self.channels:
            raise SchemaError("a schema needs at least one channel")
        names = self.channel_names
        if len(set(names)) != len(names):
            raise SchemaError(f"duplicate channel names: {names}")
        for channel in self.channels:
            if not channel.name.strip():
                raise SchemaError("channel names must be non-empty")
            if not math.isfinite(channel.mean) or not math.isfinite(channel.scale):
                raise SchemaError(f"channel {channel.name!r} has a non-finite mean/scale")
            if channel.scale <= 0:
                raise SchemaError(f"channel {channel.name!r} has scale <= 0")
        if self.frame_stack < 1:
            raise SchemaError(f"frame_stack must be >= 1; got {self.frame_stack}")
        if self.image_hw[0] < 1 or self.image_hw[1] < 1:
            raise SchemaError(f"image_hw must be positive; got {self.image_hw}")
        lo, hi = self.value_range
        if not lo < hi:
            raise SchemaError(f"value_range must be increasing; got {self.value_range}")
        if self.frame_interval_s is not None and (
                not math.isfinite(self.frame_interval_s)
                or self.frame_interval_s <= 0):
            raise SchemaError(
                f"frame_interval_s must be positive or null; got {self.frame_interval_s}")
        if self.source_checkpoint_sha256 and not _is_sha256(self.source_checkpoint_sha256):
            raise SchemaError(
                "source_checkpoint_sha256 must be 64 lowercase hex characters "
                f"or empty; got {self.source_checkpoint_sha256!r}")

    def bind(self, *, source_checkpoint_sha256: str, frame_interval_s: float | None,
             frame_stack: int, image_hw: tuple[int, int]) -> FeatureSchema:
        """Stamp a schema template with one export's actual geometry.

        Args:
            source_checkpoint_sha256: sha256 of the checkpoint being exported.
            frame_interval_s: Spacing recorded by the checkpoint, if any.
            frame_stack: Frame stack the rebuilt network reads.
            image_hw: Frame size the rebuilt network expects.

        Returns:
            A bound copy carrying the per-artefact fields.

        Raises:
            SchemaError: If the checkpoint geometry contradicts this schema.
        """
        if int(frame_stack) != self.frame_stack:
            raise SchemaError(
                f"{self.schema_version} expects frame_stack={self.frame_stack}; "
                f"checkpoint reads {frame_stack}")
        if tuple(image_hw) != self.image_hw:
            raise SchemaError(
                f"{self.schema_version} expects image_hw={self.image_hw}; "
                f"checkpoint reads {tuple(image_hw)}")
        if (self.frame_interval_s is not None
                and frame_interval_s is not None
                and abs(self.frame_interval_s - frame_interval_s) > 1e-9):
            raise SchemaError(
                f"{self.schema_version} expects frame_interval_s="
                f"{self.frame_interval_s}; checkpoint records {frame_interval_s}")
        if not _is_sha256(source_checkpoint_sha256):
            raise SchemaError(
                "source_checkpoint_sha256 must be 64 lowercase hex characters; "
                f"got {source_checkpoint_sha256!r}")
        bound = replace(
            self,
            source_checkpoint_sha256=source_checkpoint_sha256,
            frame_interval_s=(self.frame_interval_s if frame_interval_s is None
                              else float(frame_interval_s)),
        )
        bound.validate()
        return bound

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical schema document.

        Returns:
            A JSON-safe dict with explicit channel indexes and shapes.
        """
        h, w = self.image_hw
        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "channel_count": self.channel_count,
            "channel_order": "output channel i is channels[i].name",
            "channels": [
                {"index": i, **channel.to_dict()}
                for i, channel in enumerate(self.channels)
            ],
            "frame_stack": int(self.frame_stack),
            "frame_interval_s": (None if self.frame_interval_s is None
                                 else float(self.frame_interval_s)),
            "image": {
                "height": int(h),
                "width": int(w),
                "layout": "NCHW",
                "color_order": self.color_order,
                "value_range": [float(self.value_range[0]),
                                float(self.value_range[1])],
                "stack_order": self.stack_order,
                "stack_priming": self.stack_priming,
            },
            "input": {
                "name": self.input_name,
                "shape": self.input_shape,
                "dtype": "float32",
            },
            "output": {
                "name": self.output_name,
                "shape": self.output_shape,
                "dtype": "float32",
            },
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
        }

    @classmethod
    def from_dict(cls, document: dict[str, Any]) -> FeatureSchema:
        """Rebuild a schema from a document written by :meth:`to_dict`.

        Args:
            document: The parsed schema document.

        Returns:
            The validated schema.

        Raises:
            SchemaError: If a field is missing, unknown, or inconsistent.
        """
        required = {
            "kind", "schema_version", "channel_count", "channel_order",
            "channels", "frame_stack", "frame_interval_s", "image", "input",
            "output", "source_checkpoint_sha256",
        }
        missing = required - set(document)
        unknown = set(document) - required
        if missing:
            raise SchemaError(f"schema document is missing keys {sorted(missing)}")
        if unknown:
            raise SchemaError(f"schema document has unknown keys {sorted(unknown)}")

        raw_channels = document["channels"]
        if not isinstance(raw_channels, list) or not raw_channels:
            raise SchemaError("'channels' must be a non-empty list")
        channels: list[ChannelSpec] = []
        for i, entry in enumerate(raw_channels):
            channel_keys = {"index", "name", "mean", "scale", "unit", "transform"}
            if not isinstance(entry, dict) or set(entry) != channel_keys:
                raise SchemaError(
                    f"channel {i} must have exactly {sorted(channel_keys)}")
            if entry["index"] != i:
                raise SchemaError(
                    f"channel {i} carries index={entry['index']!r}; order and "
                    "index must agree")
            channels.append(ChannelSpec(
                name=str(entry["name"]),
                mean=float(entry["mean"]),
                scale=float(entry["scale"]),
                unit=str(entry["unit"]),
                transform=str(entry["transform"]),
            ))
        if int(document["channel_count"]) != len(channels):
            raise SchemaError(
                f"channel_count={document['channel_count']} but "
                f"{len(channels)} channels are listed")

        image = document["image"]
        image_keys = {"height", "width", "layout", "color_order", "value_range",
                      "stack_order", "stack_priming"}
        if not isinstance(image, dict) or set(image) != image_keys:
            raise SchemaError(f"'image' must have exactly {sorted(image_keys)}")
        if image["layout"] != "NCHW":
            raise SchemaError(f"unsupported image layout {image['layout']!r}")

        inp, out = document["input"], document["output"]
        for name, entry in (("input", inp), ("output", out)):
            keys = {"name", "shape", "dtype"}
            if not isinstance(entry, dict) or set(entry) != keys:
                raise SchemaError(f"'{name}' must have exactly {sorted(keys)}")

        schema = cls(
            schema_version=str(document["schema_version"]),
            channels=tuple(channels),
            frame_stack=int(document["frame_stack"]),
            image_hw=(int(image["height"]), int(image["width"])),
            frame_interval_s=(None if document["frame_interval_s"] is None
                              else float(document["frame_interval_s"])),
            source_checkpoint_sha256=str(document["source_checkpoint_sha256"]),
            kind=str(document["kind"]),
            input_name=str(inp["name"]),
            output_name=str(out["name"]),
            color_order=str(image["color_order"]),
            value_range=(float(image["value_range"][0]),
                         float(image["value_range"][1])),
            stack_order=str(image["stack_order"]),
            stack_priming=str(image["stack_priming"]),
        )
        schema.validate()
        if list(inp["shape"]) != schema.input_shape:
            raise SchemaError(
                f"input.shape={inp['shape']} contradicts frame_stack/image_hw "
                f"({schema.input_shape})")
        if list(out["shape"]) != schema.output_shape:
            raise SchemaError(
                f"output.shape={out['shape']} contradicts channel_count "
                f"({schema.output_shape})")
        if inp["dtype"] != "float32" or out["dtype"] != "float32":
            raise SchemaError("only float32 inputs/outputs are supported")
        if document["channel_order"] != "output channel i is channels[i].name":
            raise SchemaError(
                f"unexpected channel_order {document['channel_order']!r}")
        return schema

    def canonical_json(self) -> bytes:
        """Return the canonical UTF-8 JSON bytes of the schema document.

        Returns:
            Sorted-key, separator-stripped JSON, identical across re-reads.
        """
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def digest(self) -> str:
        """Return sha256 of :meth:`canonical_json`.

        Returns:
            Lowercase hex digest.
        """
        return hashlib.sha256(self.canonical_json()).hexdigest()


def _is_sha256(value: str) -> bool:
    """Return whether a string is a lowercase 64-character hex digest."""
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _channel(name: str, scale: float, unit: str, transform: str) -> ChannelSpec:
    """Build a zero-mean channel spec with the given scale.

    Args:
        name: Channel name.
        scale: Physical-to-normalised divisor.
        unit: Physical unit.
        transform: Human-readable normalisation formula.

    Returns:
        The channel spec.
    """
    return ChannelSpec(name=name, scale=float(scale), unit=unit,
                       transform=transform)


#: Current production contract: the seven ``PerceptionFeatures`` targets the
#: stock perception CNN predicts, in ``perception.model.CHANNEL_NAMES`` order.
SCHEMA_V1_CURRENT7 = FeatureSchema(
    schema_version="perception-features/1",
    channels=(
        _channel("lateral", 1.0, "half-widths",
                 "lateral_m * dir_sign / max(half_width_m, 0.1)"),
        _channel("heading", math.pi, "rad", "heading_err_rad / pi"),
        _channel("speed", 4.0, "m/s", "v_forward_mps / 4.0"),
        _channel("yaw_rate", 5.0, "rad/s", "yaw_rate_radps / 5.0"),
        _channel("beta", 0.5, "rad",
                 "atan2(v_lateral_mps, max(v_forward_mps, 0.05)) / 0.5"),
        _channel("curv@1m", 2.5, "1/m", "track_curvature@1.0m_1pm / 2.5"),
        _channel("curv@3m", 2.5, "1/m", "track_curvature@3.0m_1pm / 2.5"),
    ),
    frame_stack=4,
    image_hw=(120, 160),
)

#: Pruned contract: drop ``beta`` and ``curv@3m`` from v1, add the next-corner
#: signed curvature (``corner_kappa``); kept as its own version because the
#: channel names and count are not a v1 document.
SCHEMA_V2_PRUNED6 = FeatureSchema(
    schema_version="perception-features/2",
    channels=(
        _channel("lateral", 1.0, "half-widths",
                 "lateral_m * dir_sign / max(half_width_m, 0.1)"),
        _channel("heading", math.pi, "rad", "heading_err_rad / pi"),
        _channel("speed", 4.0, "m/s", "v_forward_mps / 4.0"),
        _channel("yaw_rate", 5.0, "rad/s", "yaw_rate_radps / 5.0"),
        _channel("curv@1m", 2.5, "1/m", "track_curvature@1.0m_1pm / 2.5"),
        _channel("corner_kappa", 2.5, "1/m",
                 "next_corner_signed_mean_curvature_1pm / 2.5; "
                 "0 when the corner entry is beyond 8.0 m"),
    ),
    frame_stack=4,
    image_hw=(120, 160),
)

#: Every schema version this exporter knows, keyed by its version string.
SCHEMAS: dict[str, FeatureSchema] = {
    schema.schema_version: schema
    for schema in (SCHEMA_V1_CURRENT7, SCHEMA_V2_PRUNED6)
}


def schema_by_version(version: str) -> FeatureSchema:
    """Look a schema up by version string or bare version number.

    Args:
        version: ``perception-features/N``, ``vN`` or ``N``.

    Returns:
        The registered schema.

    Raises:
        SchemaError: If no registered schema matches.
    """
    key = str(version).strip()
    if key in SCHEMAS:
        return SCHEMAS[key]
    number = key.removeprefix("v")
    candidate = f"perception-features/{number}"
    if candidate in SCHEMAS:
        return SCHEMAS[candidate]
    raise SchemaError(
        f"unknown perception schema {version!r}; known versions are "
        f"{sorted(SCHEMAS)}")


def infer_schema(n_targets: int, *, channels: list[str] | tuple[str, ...] | None = None,
                 in_channels: int | None = None,
                 image_hw: tuple[int, int] | None = None) -> FeatureSchema | None:
    """Infer the schema a checkpoint was trained against, when unambiguous.

    An explicit channel list is matched exactly against every registered
    version. Without one, only the historical 7-channel v1 contract is
    inferred, and only when the geometry also matches — any other count is
    left to the caller rather than guessed.

    Args:
        n_targets: Output width of the checkpoint.
        channels: Channel names the checkpoint records, if any.
        in_channels: Stacked input channels the checkpoint reads.
        image_hw: Frame size the checkpoint expects.

    Returns:
        The matching schema, or None for an unknown/explicitly different
        channel set (the export then keeps the legacy, schema-free card).
    """
    if channels:
        names = tuple(str(name) for name in channels)
        for schema in SCHEMAS.values():
            if names == schema.channel_names:
                return schema
        return None
    geometry_ok = (
        n_targets == SCHEMA_V1_CURRENT7.channel_count
        and (in_channels is None or in_channels == SCHEMA_V1_CURRENT7.in_channels)
        and (image_hw is None or tuple(image_hw) == SCHEMA_V1_CURRENT7.image_hw)
    )
    return SCHEMA_V1_CURRENT7 if geometry_ok else None


def onnx_metadata(schema: FeatureSchema) -> dict[str, str]:
    """Return the ONNX metadata properties that carry one schema.

    Args:
        schema: The bound schema being exported.

    Returns:
        Metadata key/value pairs, all strings as ONNX requires.
    """
    return {
        METADATA_KEY: schema.canonical_json().decode("utf-8"),
        VERSION_KEY: schema.schema_version,
        DIGEST_KEY: schema.digest(),
        CHECKPOINT_KEY: schema.source_checkpoint_sha256,
    }


def write_onnx_metadata(onnx_path: str, schema: FeatureSchema) -> None:
    """Embed the schema in an ONNX file's metadata, replacing any prior copy.

    Properties under any other key are kept.

    Args:
        onnx_path: The written graph to stamp in place.
        schema: The bound schema being exported.

    Raises:
        SchemaMismatchError: If an unrelated schema is already embedded.
    """
    import onnx

    model = onnx.load(onnx_path)
    existing = {prop.key: prop.value for prop in model.metadata_props}
    if METADATA_KEY in existing:
        previous = FeatureSchema.from_dict(json.loads(existing[METADATA_KEY]))
        if previous.canonical_json() != schema.canonical_json():
            raise SchemaMismatchError(
                f"{onnx_path} already carries {previous.schema_version} for "
                f"checkpoint {previous.source_checkpoint_sha256[:12]}…; refusing "
                f"to overwrite it with {schema.schema_version} for "
                f"{schema.source_checkpoint_sha256[:12]}…")
    own = onnx_metadata(schema)
    for index in reversed(range(len(model.metadata_props))):
        if model.metadata_props[index].key in own:
            del model.metadata_props[index]
    for key, value in own.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, onnx_path)


def write_sidecar(path: str, schema: FeatureSchema) -> str:
    """Write the readable JSON mirror of an embedded schema.

    Args:
        path: Destination JSON path.
        schema: The bound schema being exported.

    Returns:
        The path written.
    """
    with open(path, "w") as handle:
        json.dump(schema.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def read_sidecar(path: str) -> FeatureSchema:
    """Load and validate a sidecar schema JSON.

    Args:
        path: The sidecar path.

    Returns:
        The parsed schema.

    Raises:
        SchemaError: If the file is missing or malformed.
    """
    with open(path) as handle:
        return FeatureSchema.from_dict(json.load(handle))


def read_schema_from_onnx(onnx_path: str) -> FeatureSchema:
    """Extract and verify the schema embedded in an ONNX file.

    Args:
        onnx_path: The ONNX artefact to read.

    Returns:
        The embedded schema.

    Raises:
        SchemaMismatchError: If the metadata is absent, non-canonical, or its
            digest/version properties disagree with the embedded document.
    """
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    props = {prop.key: prop.value for prop in model.metadata_props}
    if METADATA_KEY not in props:
        raise SchemaMismatchError(f"{onnx_path} carries no embedded feature schema")
    raw = props[METADATA_KEY]
    expected = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    stamped = props.get(DIGEST_KEY)
    if stamped != expected:
        raise SchemaMismatchError(
            f"{onnx_path} schema digest mismatch: metadata says {stamped!r}, "
            f"the embedded document hashes to {expected}")
    schema = FeatureSchema.from_dict(json.loads(raw))
    if schema.canonical_json() != raw.encode("utf-8"):
        raise SchemaMismatchError(
            f"{onnx_path} embedded schema is not in canonical form")
    if props.get(VERSION_KEY) != schema.schema_version:
        raise SchemaMismatchError(
            f"{onnx_path} schema version mismatch: metadata says "
            f"{props.get(VERSION_KEY)!r}, document says {schema.schema_version!r}")
    if props.get(CHECKPOINT_KEY) != schema.source_checkpoint_sha256:
        raise SchemaMismatchError(
            f"{onnx_path} checkpoint hash mismatch: metadata says "
            f"{props.get(CHECKPOINT_KEY)!r}, document says "
            f"{schema.source_checkpoint_sha256!r}")
    return schema


def verify_artefact_schema(onnx_path: str, sidecar_path: str | None = None) -> FeatureSchema:
    """Prove an ONNX file and its sidecar carry the same schema document.

    Args:
        onnx_path: The ONNX artefact.
        sidecar_path: The JSON mirror; defaults to ``perception_schema.json``
            beside the graph.

    Returns:
        The agreed schema.

    Raises:
        SchemaMismatchError: If either copy is missing or the canonical bytes
            differ; the message lists the disagreeing top-level fields.
    """
    if sidecar_path is None:
        import os
        sidecar_path = os.path.join(os.path.dirname(onnx_path) or ".", SIDECAR_NAME)
    embedded = read_schema_from_onnx(onnx_path)
    mirrored = read_sidecar(sidecar_path)
    embedded_bytes = embedded.canonical_json()
    mirrored_bytes = mirrored.canonical_json()
    if embedded_bytes != mirrored_bytes:
        differing = sorted(
            key for key in set(embedded.to_dict()) | set(mirrored.to_dict())
            if embedded.to_dict().get(key) != mirrored.to_dict().get(key))
        raise SchemaMismatchError(
            f"{onnx_path} and {sidecar_path} disagree on {differing}: embedded "
            f"{embedded.schema_version} ({embedded.digest()[:12]}…), sidecar "
            f"{mirrored.schema_version} ({mirrored.digest()[:12]}…)")
    return embedded
