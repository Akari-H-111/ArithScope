# Loyal 6GB on CUDA

We ran the public [Loyal 6GB checkpoint](https://huggingface.co/LoyalAI/loyal-6gb/tree/5a1e0aadca6e25468146e0ef18e1f191102de693) in one Colab session on an NVIDIA L4. The [previous study](../shared_prefix/loyal.json) checked its GGUF header. This run downloaded the full 6,163,839,520-byte model, verified the digest and evaluated the model itself.

The supplied patch implements the explicit-post rotation and CUDA support for ternary weights. We applied it to [the specified llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c) and built the greedy `llama-simple` example for CUDA architecture 89. We disabled flash attention in this diagnostic build. All three runs reported 66 of 66 layers offloaded under the runtime's counting convention. The setup took 425.1 seconds including the concurrent download. The job finished after 442.36 seconds.

We put the label ORCHID at the start of each prompt, inserted zero, 64 or 256 copies of a distractor sentence and asked for the label. The model returned ORCHID in every run. The [downloaded receipt](loyal.json) stores the runtime counters and the output digests. [The checker](audit_loyal.py) verifies the export, input digests, device, answer and reported rates.

| Prompt tokens | Prefill time in ms | Prefill tokens/s | Decode evaluations | Decode tokens/s |
|---:|---:|---:|---:|---:|
| 41 | 845.50 | 48.49 | 3 | 16.91 |
| 553 | 1,868.59 | 295.94 | 3 | 16.59 |
| 2,089 | 5,321.15 | 392.58 | 3 | 15.98 |

Each row came from one invocation. Three decode evaluations give a short diagnostic. The runtime's separate aggregate rate includes prompt evaluation. The test covers a single retrieval pattern at modest lengths. The Qwen rolling sample was not integrated into llama.cpp. The results establish successful inference with the official patch, without measuring the new method on Loyal.

## Replay

Run [the CUDA job](loyal_cuda.py) in a disposable Colab GPU notebook after verifying the accelerator and its budget. It requires PyTorch, curl, tar, Git, CMake, a compatible compiler and nvcc. It checks SHA-256 digests before extracting the source or applying the patch. The approved run used the [saved CUDA probe result](gpu_pass.txt). The script writes a JSON file in the VM and requests a browser download.

The local audit runs from the repository root without the model or GPU.

    python -BS -m research.free_decode.audit_loyal | cmp - research/free_decode/loyal_summary.json
