import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def publish_archive(files: Path, destination: Path) -> None:
    """Publish two regular root members atomically on the destination filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging) / "adapter.tar"
        with tarfile.open(staged, "w", format=tarfile.USTAR_FORMAT) as archive:
            for name in ADAPTER_FILES:
                path = files / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"missing regular adapter member: {name}")
                archive.add(path, arcname=name, recursive=False)
        os.replace(staged, destination)


def export_adapter(model, destination: Path, base_id: str | None = None) -> None:
    if base_id is not None:
        model.peft_config["default"].base_model_name_or_path = base_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        files = Path(staging)
        model.save_pretrained(files, safe_serialization=True, save_embedding_layers=False)
        publish_archive(files, destination)


def validate_archive(path: Path) -> None:
    """Check the candidate tar and safetensors framing before public delivery."""
    import json

    if path.is_symlink() or not path.is_file():
        raise ValueError("candidate archive is missing")
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        if (
            len(members) != len(ADAPTER_FILES)
            or {member.name for member in members} != set(ADAPTER_FILES)
            or not all(member.isreg() and member.size > 0 for member in members)
        ):
            raise ValueError("candidate archive has invalid members")
        config, weights = map(archive.getmember, ADAPTER_FILES)
        with archive.extractfile(config) as stream:
            value = json.loads(stream.read(65537))
            if not isinstance(value, dict) or value.get("peft_type") != "LORA" or config.size > 65536:
                raise ValueError("candidate is missing a valid LoRA configuration")
        with archive.extractfile(weights) as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 0 < header_size <= min(weights.size - 8, 1_048_576):
                raise ValueError("invalid safetensors header size")
            header = json.loads(stream.read(header_size))
            offsets = sorted(
                entry["data_offsets"] for key, entry in header.items() if key != "__metadata__"
            )
            if (
                not offsets or offsets[0][0] != 0 or offsets[-1][1] != weights.size - 8 - header_size
                or any(a < 0 or b <= a for a, b in offsets)
                or any(left[1] != right[0] for left, right in zip(offsets, offsets[1:]))
            ):
                raise ValueError("invalid safetensors data extents")
