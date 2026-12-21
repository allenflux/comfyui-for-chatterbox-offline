"""Synthesize two short default-voice samples with only local weights."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import wave

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path('/app/ComfyUI'))
parser.add_argument('--models', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
sys.argv[1:] = []
sys.path.insert(0, str(args.root.resolve()))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import folder_paths
if args.models:
    folder_paths.models_dir = str(args.models.resolve())
import numpy as np
import torch
from comfy import model_management as mm
import transformers

def stats(stage, **kw):
    print(json.dumps(dict(stage=stage, **kw), ensure_ascii=False), flush=True)

def check():
    assert mm.get_torch_device().type == 'cuda'
    assert torch.cuda.mem_get_info()[0] > 18 * 2**30
    torch.cuda.set_per_process_memory_fraction(0.40)
    torch.set_num_threads(4)
    package = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('cb_check', package / '__init__.py')
    cb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cb
    spec.loader.exec_module(cb)
    assert set(cb.NODE_CLASS_MAPPINGS) == {'ChatterboxTTS'}
    cls = cb.NODE_CLASS_MAPPINGS['ChatterboxTTS']
    assert not cb.node._MODEL_CACHE
    obj = cls()
    # Abort once before reading parameters to check that refusal does not poison the cache.
    from unittest.mock import patch
    from cb_check import chatterbox_handler as handler
    guard = handler._om
    guarded = guard.check_allocation
    with patch.object(guard, "check_allocation", side_effect=guard.MemoryBudgetExceeded("test budget")):
        try:
            obj.generate("Check.", "en (English)", 0.5, 0.5, 0.8, 42)
        except guard.MemoryBudgetExceeded:
            assert not cb.node._MODEL_CACHE
        else:
            raise AssertionError("Model loading skipped its memory check")
    assert guard.check_allocation is guarded
    results = dict(budget_refusal=True, device=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__, samples=[])
    stats('start', **results)
    args.output.mkdir(exist_ok=True, parents=True)
    last = None
    for code, language, text in [
        ('en', 'English', 'Hello, the sun is shining and the sky is blue.'),
        ('zh', 'Chinese', '你好，今天天气很好，我们一起去公园散步吧。'),
    ]:
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.inference_mode():
            audio, = getattr(obj, cls.FUNCTION)(text, f'{code} ({language})', 0.5, 0.5, 0.8, 42 if code == 'en' else 1234)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        m = cb.node._MODEL_CACHE['cpu']
        if last is not None:
            assert last is m
        last = m
        for module in (m.watermarker.__class__, type(m.s3gen.tokenizer).__bases__[0]):
            path = Path(sys.modules[module.__module__].__file__).resolve()
            assert path.is_relative_to(package) and "_vendor" in path.parts
        assert not m.t3.patched_model and not m.t3.compiled
        assert all(t.device.type == 'cpu' for mod in (m.t3, m.s3gen, m.ve)
                   for t in (*mod.parameters(), *mod.buffers()))
        assert not any(x._forward_hooks for x in m.t3.tfmr.modules())
        assert not mm.loaded_models()
        tensor = audio['waveform']
        sr = audio['sample_rate']
        assert tensor.shape[:2] == (1, 1) and tensor.ndim == 3 and sr == 24000
        y = tensor[0, 0].cpu().numpy()
        rms = float(np.sqrt((y**2).mean()))
        assert np.isfinite(y).all() and .7 < len(y)/sr < 15 and .001 < rms < .85
        assert float((np.abs(y) >= 1).mean()) < .01
        path = args.output / f'{code}.wav'
        with wave.open(str(path), 'wb') as out:
            out.setparams((1, 2, sr, 0, 'NONE', 'not compressed'))
            out.writeframes(np.rint(np.clip(y, -1, 1)*32767).astype('<i2').tobytes())
        with wave.open(str(path), 'rb') as inp:
            actual = np.frombuffer(inp.readframes(inp.getnframes()), dtype='<i2').astype('float32')/32768
        score = float(np.asarray(m.watermarker.get_watermark(actual, sample_rate=sr, round=False)).item())
        gc.collect()
        torch.cuda.empty_cache()
        record = dict(seed=42 if code == 'en' else 1234, language=code, text=text, rate=sr, count=len(y), duration=round(len(y)/sr, 3),
                      rms=round(rms, 5), elapsed=round(elapsed, 3), watermark=round(score, 5),
                      peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                      retained_mib=round(torch.cuda.memory_allocated()/2**20),
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        stats('output', **record)
        assert score >= 0.5 and record['peak_mib'] > 2000
        results['samples'].append(record)
    (args.output/'synthesis.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
    stats('pass', offloaded=True, cached=True)

if __name__ == '__main__':
    check()
