"""Check a pinned GGUF header, then test the local moment formula at the observed head shape."""

import hashlib
import io
import json
import struct
from urllib.request import Request, urlopen

REV = "5a1e0aadca6e25468146e0ef18e1f191102de693"
URL = f"https://huggingface.co/LoyalAI/loyal-6gb/resolve/{REV}/loyal-6gb.gguf"
HEADER = "650e8a2433091da568bbff4ef9d04bea6f8cb9815e84e7700122f26b523c7e92"


def metadata(data):
    if hashlib.sha256(data).hexdigest() != HEADER:
        raise ValueError("unexpected GGUF header")
    f = io.BytesIO(data)

    def read(code):
        return struct.unpack("<" + code, f.read(struct.calcsize("<" + code)))[0]

    def string():
        return f.read(read("Q")).decode()

    def field(t):
        if t == 8:
            return string()
        if t == 9:
            typ = read("I")
            return [field(typ) for _ in range(read("Q"))]
        return read("BbHhIif?xxQqd"[t])

    if f.read(4) != b"GGUF" or read("I") != 3:
        raise ValueError("GGUF format")
    read("Q")
    fields = {}
    for _ in range(read("Q")):
        name = string()
        if name.startswith("prism."):
            break
        fields[name] = field(read("I"))

    def get(s):
        return fields["qwen35." + s]

    main = get("block_count") - get("nextn_predict_layers")
    full = get("attention.recurrent_layers")[:main].count(False)
    kv = get("attention.head_count_kv")
    key = get("attention.key_length")
    value = get("attention.value_length")
    per_token = full * kv * (key + value) * 2
    return dict(
        revision=REV,
        header=HEADER,
        architecture=fields["general.architecture"],
        main=main,
        full=full,
        heads=get("attention.head_count"),
        kv_heads=kv,
        width=key,
        value_width=value,
        rotary=get("rope.dimension_count"),
        fp16_kv_bytes_per_token=per_token,
        fp16_kv_bytes_at_capacity=per_token * get("context_length"),
        context=get("context_length"),
    )


def probe(info, device):
    import torch as t

    h = info["heads"] // info["kv_heads"]
    d = info["width"]
    dv = info["value_width"]
    rng = t.Generator(device=device).manual_seed(1281)

    def sample(m, n):
        return t.randn((m, n), generator=rng, device=device, dtype=t.float32).half().double()

    n = 4096
    k, v = sample(n, d), sample(n, dv)
    a = sample(h, d) / d**0.5
    q = a + 0.005 * sample(h, d) / d**0.5
    p = (a @ k.T).softmax(dim=-1)
    x = k[None] - (p @ k)[:, None, :]
    left = x.transpose(1, 2) * p[:, None]
    covariance = left @ x
    response = left @ v
    mean = p @ v
    radius = x.norm(dim=-1).amax(dim=-1)
    scale = v.norm(dim=-1).max()
    delta = q - a

    def project(y, m):
        return (y[:, None, :] @ m).squeeze(1)

    b = radius * delta.norm(dim=-1)
    bound = (t.expm1(b) - b) / b.square() * (project(delta, covariance) * delta).sum(1)
    estimate = (mean + project(delta, response)) / (1 + bound[:, None])
    reference = (q @ k.T).softmax(dim=-1) @ v
    err = (estimate - reference).norm(dim=-1) / scale
    if not t.all(err <= bound / (1 + bound) + 1e-9).item():
        raise ArithmeticError("moment error")
    return dict(
        device=str(device), rows=n, heads=h, max_error=err.max().item(), max_bound=(bound / (1 + bound)).max().item()
    )


def fetch_header():
    with urlopen(Request(URL, headers={"Range": "bytes=0-8191"}), timeout=30) as response:
        if response.status != 206:
            raise ValueError("range request unsupported")
        return response.read(8192)


if __name__ == "__main__":
    info = metadata(fetch_header())
    print(json.dumps(info, sort_keys=True))
    print(json.dumps(probe(info, "cuda"), sort_keys=True))
