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
