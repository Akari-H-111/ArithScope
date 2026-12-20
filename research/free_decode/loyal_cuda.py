"""Disposable CUDA job for the public Loyal checkpoint. Run only after the GPU probe."""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

REV = "5a1e0aadca6e25468146e0ef18e1f191102de693"
CPP = "1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c"
BASE = "https://huggingface.co/LoyalAI/loyal-6gb/resolve/" + REV + "/"
WEIGHTS = "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079"
PATCH = "ca5c760cb0879a83279f9d0675892b1b8b9e0f7b62a736bb960a87f8784c39b6"
ARCHIVE = "b529c6955021d857770c66827abf3139377442f1ac0245ba75031cfd772691e1"


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as src:
        for part in iter(lambda: src.read(1 << 22), b""):
            h.update(part)
    return h.hexdigest()


def experiment():
    import torch

    t0 = time.monotonic()
    root = Path(tempfile.mkdtemp(prefix="loyal-", dir="/content"))
    props = torch.cuda.get_device_properties(0)
    if props.total_memory < 14 * 2**30 or shutil.disk_usage(root).free < 13 * 2**30:
        raise RuntimeError("insufficient memory or disk")
    result = dict(
        revision=REV,
        cpp=CPP,
        patch=PATCH,
        weights=WEIGHTS,
        gpu=props.name,
        vram=props.total_memory,
        torch=str(torch.__version__),
        tests=[],
    )

    def run(args, cwd=root, timeout=1200):
        left = 1260 - (time.monotonic() - t0)
        if left <= 0:
            raise TimeoutError("job deadline")
        p = subprocess.run(args, cwd=cwd, timeout=min(left, timeout), text=True, errors="replace", capture_output=True)
        if p.returncode:
            raise RuntimeError((args[0], p.returncode, (p.stdout + p.stderr)[-1800:]))
        return p

    def fetch(url, name, pin):
        run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "2",
                "--max-time",
                "420",
                url,
                "-o",
                name,
            ],
            timeout=600,
        )
        if digest(root / name) != pin:
            raise RuntimeError("digest mismatch " + name)
        print("VERIFIED", name, (root / name).stat().st_size, flush=True)

    result["nvcc"] = run(["nvcc", "--version"]).stdout.strip().splitlines()[-1]
    print("LOYAL_START", props.name, result["nvcc"], flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        downloading = pool.submit(fetch, BASE + "loyal-6gb.gguf", "model.gguf", WEIGHTS)
        fetch(BASE + "runtime/llama-cpp-explicit-post.patch", "loyal.patch", PATCH)
        fetch("https://codeload.github.com/ggml-org/llama.cpp/tar.gz/" + CPP, "cpp.tar.gz", ARCHIVE)
        run(["tar", "-xzf", "cpp.tar.gz"])
        source = root / ("llama.cpp-" + CPP)
        run(["git", "apply", "--check", str(root / "loyal.patch")], source)
        run(["git", "apply", str(root / "loyal.patch")], source)
        with (source / "CMakeLists.txt").open("a") as f:
            f.write("\nadd_subdirectory(examples/simple)\n")
        arch = str(props.major) + str(props.minor)
        run(
            [
                "cmake",
                "-S",
                ".",
                "-B",
                "build",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_CUDA=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=" + arch + "-real",
                "-DGGML_CUDA_FA=OFF",
                "-DLLAMA_BUILD_COMMON=OFF",
                "-DLLAMA_BUILD_TOOLS=OFF",
                "-DLLAMA_BUILD_APP=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
                "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG",
                "-DCMAKE_CUDA_FLAGS_RELEASE=-O1 -DNDEBUG",
            ],
            source,
        )
        jobs = min(8, max(2, os.cpu_count() or 2))
        print("CUDA_BUILD", arch, jobs, flush=True)
        run(["cmake", "--build", "build", "--target", "llama-simple", "-j", str(jobs)], source)
        downloading.result()
    exe = source / "build/bin/llama-simple"
    result["binary"] = digest(exe)
    result["setup_s"] = round(time.monotonic() - t0, 2)
    print("BUILD_DONE", result["setup_s"], flush=True)
    for repeats in (0, 64, 256):
        prompt = (
            "<|im_start|>user\nThe label for record 72 is ORCHID.\n"
            + "This line contains no record label.\n" * repeats
            + "What is the label for record 72? Reply with the label alone.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        run_result = run([str(exe), "-m", str(root / "model.gguf"), "-ngl", "99", "-n", "32", prompt], source, 180)
        log = run_result.stderr
        answer = run_result.stdout.split("</think>")[-1].strip()
        off = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers", log)
        perf = [s.strip() for s in log.splitlines() if "eval time" in s or "decoded " in s or "offloaded " in s]
        if not off or int(off[-1][0]) < 1 or not re.search(r"decoded [1-9][0-9]* tokens", log):
            raise RuntimeError(("missing offload or decode evidence", log[-1350:]))
        row = dict(
            repeats=repeats,
            offload=off[-1],
            metrics=perf,
            match=answer.split("<|")[0].strip().upper() == "ORCHID",
            output_sha256=hashlib.sha256(answer.encode()).hexdigest(),
        )
        result["tests"].append(row)
        print("LOYAL_TEST", json.dumps(row), flush=True)
    result["elapsed_s"] = round(time.monotonic() - t0, 2)
    return result


if __name__ == "__main__":
    from google.colab import files

    record = experiment()
    artifact = Path("/content/arithscope-loyal-6gb-result.json")
    artifact.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print("LOYAL_PASS", digest(artifact), json.dumps(record), flush=True)
    files.download(str(artifact))
