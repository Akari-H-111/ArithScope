"""Build a self-contained Colab job. Run from the ArithScope root."""
import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

FILES = [
    "arithscope/__init__.py", "arithscope/arith.py", "arithscope/bias.py", "arithscope/rope.py",
    "arithscope/attention.py", "arithscope/evidence.py", "arithscope/model.py", "arithscope/tasks.py",
    "experiments/streaming_evidence.py", "experiments/integer_basis.py", "experiments/regular_scan.py",
    "research/integer_evidence/minimax.py", "research/integer_evidence/minimax.json",
    "research/full_transformer/protocol.json", "research/full_transformer/bench.py",
]


def build():
    contents = {name: Path(name).read_text() for name in FILES}
    for package in ("experiments", "research", "research/integer_evidence", "research/full_transformer"):
        contents[package + "/__init__.py"] = ""
    payload = json.dumps(contents, sort_keys=True).encode()
    sha = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(zlib.compress(payload, 9)).decode()
    return f"""import base64, hashlib, json, runpy, sys, tempfile, zlib
from pathlib import Path
import torch
payload = zlib.decompress(base64.b64decode({encoded!r}))
if hashlib.sha256(payload).hexdigest() != {sha!r}:
    raise RuntimeError('Bundle digest')
if tuple(map(int,torch.__version__.split('.')[:2])) < (2, 4) or not torch.cuda.is_available():
    raise RuntimeError('Requires PyTorch >= 2.4 and CUDA')
print('BUNDLE', {sha!r}, str(torch.__version__), flush=True)
with tempfile.TemporaryDirectory() as tmp:
    for name, data in json.loads(payload).items():
        dest = Path(tmp, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(data)
    sys.path.insert(0, tmp)
    try:
        runpy.run_module('research.full_transformer.bench', run_name='__main__')
    finally:
        sys.path.remove(tmp)
"""


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(build())
