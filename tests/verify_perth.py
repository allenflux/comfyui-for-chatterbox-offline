"""Exercise the real Resemble Perth encoder and decoder offline, in memory."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


def probe(sr):
    """A deterministic three-second harmonic signal with a varying envelope."""
    t = np.arange(sr * 3) / sr
    x = np.random.default_rng(42).normal(0, .002, len(t))
    x += sum(.15 / j * np.sin(2 * np.pi * j * (135*t + 3*np.sin(2*np.pi*t)))
             for j in range(1, 23))
    return np.asarray(x * (0.6 + .35 * np.cos(2*np.pi*3.21*t)), dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", type=Path, default=Path(__file__).resolve().parents[1],
                   help="Node directory containing _vendor/perth")
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument("--model-dir", type=Path, help="Directory containing perth_net_250000.pth.tar")
    models.add_argument("--models-root", type=Path, help="ComfyUI models root")
    p.add_argument("--require-soxr", action="store_true")
    p.add_argument("--libsoxr", type=Path, help="Override find_library for local macOS tests")
    args = p.parse_args()
    torch.set_num_threads(2)
    init_cuda = torch.cuda.is_initialized()
    package = args.package.resolve()
    sys.path.insert(0, str(package))
    from _vendor.perth import PerthImplicitWatermarker
    converter = importlib.import_module("_vendor.perth.resample")
    hp = importlib.import_module("_vendor.perth.perth_net.perth_net_implicit.config")
    ck = importlib.import_module("_vendor.perth.perth_net.perth_net_implicit.checkpoint_manager")
    root = package/"_vendor"/"perth"
    assert Path(converter.__file__).resolve().is_relative_to(root)
    assets = json.loads((root/"SOURCES.json").read_text())
    for name, digest in assets["files_sha256"].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
    try:
        import yaml
    except ImportError:
        pass
    else:
        config = yaml.safe_load((root/assets["configuration"]["file"]).read_bytes())
        assert hp.default_hp._asdict() == config
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ck.CheckpointManager(tmp, "implicit").load_latest()
        except FileNotFoundError as exc:
            assert ck.CHECKPOINT in str(exc)
        else:
            raise AssertionError("Missing weights must fail")
        (Path(tmp)/ck.CHECKPOINT).write_bytes(b"truncated checkpoint")
        try:
            ck.CheckpointManager(tmp, "implicit").load_latest()
        except ValueError as exc:
            assert "SHA-256" in str(exc)
        else:
            raise AssertionError("Bad digest must fail")
    if args.models_root:
        with patch.dict(sys.modules, {"folder_paths": SimpleNamespace(models_dir=str(args.models_root.resolve()))}):
            marker = PerthImplicitWatermarker()
    else:
        marker = PerthImplicitWatermarker(models_dir=args.model_dir.resolve())
    assert marker.perth_net.hp == hp.default_hp
    assert marker.perth_net.device.type == "cpu"
    assert all(t.device.type == "cpu" for t in marker.perth_net.state_dict().values())
    if args.libsoxr:
        assert sys.platform == "darwin" and args.libsoxr.is_file()
        with patch("ctypes.util.find_library", return_value=str(args.libsoxr.resolve())):
            lib = converter._load_soxr()
    else:
        lib = converter._load_soxr()
    if args.require_soxr:
        assert lib is not None, "Expected system libsoxr for this host"
    tests = [("scipy", patch.object(converter, "_load_soxr", return_value=None))]
    if lib is not None:
        tests.insert(0, ("soxr_hq", nullcontext()))
    stats = []
    for backend, settings in tests:
        with settings:
            for sr in (24000, 32000, 16000):
                if sr == 32000 and stats and any(s["sample_rate"] == sr for s in stats):
                    continue
                x = probe(sr)
                source_copy = x.copy()
                y = marker.apply_watermark(x, sample_rate=sr)
                before = float(marker.get_watermark(x, sample_rate=sr, round=False))
                after = float(marker.get_watermark(y, sample_rate=sr, round=False))
                assert np.array_equal(x, source_copy)
                assert y.dtype == np.float32 and x.shape == y.shape and np.isfinite(y).all()
                assert np.any(x != y)
                assert before < 0.5 < after, (backend, sr, before, after)
                assert float(marker.get_watermark(y, sample_rate=sr)) == 1.0
                stats.append(dict(backend=backend if sr != 32000 else "native_rate", sample_rate=sr,
                                  before=round(before, 6), after=round(after, 6), samples=len(y)))
            for size in (7, 2047, 23321, 32000, 96001):
                signal = np.linspace(-.4,.4,size,dtype=np.float32)
                out = converter.resample(signal, orig_sr=24000, target_sr=32000)
                assert len(out) == (size*4 + 2)//3 and np.isfinite(out).all()
    assert torch.cuda.is_initialized() == init_cuda
    assert "perth" not in sys.modules
    print(json.dumps({"device":"cpu", "checkpoint":ck.SHA256, "strict_load": True,
                      "missing_and_bad_digest_rejected":True, "tests":stats}, indent=2))


if __name__ == "__main__":
    main()
