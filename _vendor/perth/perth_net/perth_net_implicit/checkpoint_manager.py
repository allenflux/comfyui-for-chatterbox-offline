"""Read-only inference checkpoint for the Resemble AI Perth 1.0.1 model."""
from pathlib import Path
import hashlib
import torch

from .config import default_hp


CHECKPOINT = "perth_net_250000.pth.tar"
SHA256 = "a15bce457ebc53ce5e6c9c3f11df78cf7ee2bf9cdab0a798902135b4c4027670"


class CheckpointManager:
    def __init__(self, models_dir, run_name):
        if run_name != "implicit":
            raise ValueError("This package supports the Perth implicit model only.")
        if models_dir is None:
            import folder_paths
            models_dir = Path(folder_paths.models_dir) / "tts/chatterbox/resembleai_multilingual"
        self.path = Path(models_dir) / CHECKPOINT
        # Upstream default_hp matches every field of the released hparams.yaml.
        self.hp = default_hp

    def load_latest(self):
        if not self.path.is_file():
            raise FileNotFoundError(f"Required Chatterbox watermark checkpoint missing: {self.path}")
        with self.path.open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
            if checksum.hexdigest() != SHA256:
                raise ValueError(f"Perth watermark checkpoint SHA-256 mismatch: {self.path}")
            stream.seek(0)
            return torch.load(stream, map_location="cpu", weights_only=True)
