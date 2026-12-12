import ast
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from experiments import bench_stream_cuda as bench

if find_spec("torch"):
    import torch

ROOT = Path(__file__).resolve().parents[1]
PIN_RUNNER = ROOT / "research/evidence_readout/2026-12-13/run_cuda.py"


def offline(url, timeout):
    if not url.startswith(bench.BASE) or not 0 < timeout <= 10:
        raise AssertionError(url)
    return (ROOT / url.removeprefix(bench.BASE)).open("rb")


class SourceTests(unittest.TestCase):
    def test_pins(self):
        assignments = ast.parse(PIN_RUNNER.read_bytes()).body
        for node, key in zip(assignments, ("REVISION", "PINS")):
            self.assertEqual(node.targets[0].id, key)
            self.assertEqual(ast.literal_eval(node.value), getattr(bench, key))
        self.assertEqual(bench.BASE, f"https://raw.githubusercontent.com/Akari-H-111/ArithScope/{bench.REVISION}/")

    def test_bad_hash_stops_before_exec(self):
        with patch("urllib.request.build_opener") as factory:
            opener = factory.return_value
            opener.open.return_value = io.BytesIO(b"raise AssertionError")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                bench.load_models()
            self.assertEqual(opener.open.call_count, 1)


@unittest.skipUnless(find_spec("torch"), "torch not installed")
class CpuSmokeTests(unittest.TestCase):
    def setUp(self):
        factory = patch("urllib.request.build_opener")
        self.opener = factory.start().return_value
        self.addCleanup(factory.stop)
        self.opener.open.side_effect = offline

    def test_paired_forwards(self):
        order = []
        calls = []

        def sample(cuda, model, args):
            name = "stream" if hasattr(model, "head") else "dense"
            order.append(name)
            calls.append((model, args))
            model(*args)
            return len(calls), 100 + len(calls)

        with torch.inference_mode():
            result = bench.benchmark(torch, "cpu", [128], sample)
        head, args = calls[0]
        self.assertIs(head, calls[1][0].head)
        self.assertTrue(all(a is args for _, a in calls))
        tokens, positions, mask = args
        self.assertEqual(tokens.shape, (1, 128))
        self.assertGreater(tokens.unique().numel(), 1)
        self.assertTrue((positions.diff() < 0).any())
        self.assertTrue(mask.any() and not mask.all())
        self.assertEqual(order, ["dense", "stream", "stream", "dense"] * 5)
        row = result["rows"][0]
        self.assertEqual(row["dense"]["ms"], [1, 4, 5, 8, 9, 12, 13, 16, 17, 20])
        self.assertEqual(row["stream"]["peak_bytes"], 119)
        self.assertLess(row["max_abs"], 1e-5)

    def test_mismatch_prevents_timing(self):
        timer = Mock()
        evidence, streaming = bench.load_models()
        with patch.object(bench, "load_models", return_value=(evidence, streaming)), torch.inference_mode():
            with patch.object(streaming, "forward", return_value=(torch.zeros(1, 128, 16), None)):
                with self.assertRaises(AssertionError):
                    bench.benchmark(torch, "cpu", [128], timer)
        timer.assert_not_called()

    def test_notebook_entry_on_cpu_with_simulated_events(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.current_stream.return_value.device = torch.device("cpu")
        cuda.get_device_name.return_value = "simulated"
        cuda.Event.return_value.elapsed_time.return_value = 2.0
        cuda.memory_allocated.return_value = 300
        cuda.max_memory_allocated.return_value = 500
        source = Path(bench.__file__).read_bytes()
        stdout = io.StringIO()
        original = sys.modules.get("arithscope")
        with patch.object(torch, "cuda", cuda), patch.object(sys, "argv", ["ipykernel", "-f", "kernel.json"]):
            with redirect_stdout(stdout):
                exec(compile(source, "<colab>", "exec"), {"__name__": "__main__"})
        self.assertIs(sys.modules.get("arithscope"), original)
        self.assertEqual(self.opener.open.call_count, 4)
        self.assertEqual(len(stdout.getvalue().splitlines()), 1)
        tag, data = stdout.getvalue().split(" ", 1)
        self.assertEqual(tag, "ARITH_BENCH")
        report = json.loads(data)
        self.assertEqual(report["orders"], list(range(1, 17)))
        self.assertEqual([row["n"] for row in report["rows"]], [128, 512, 2048, 4096, 8192])
        for row in report["rows"]:
            for name in ("dense", "stream"):
                self.assertEqual(row[name], {"ms": [2.0] * 10, "peak_bytes": 200})
        self.assertEqual(cuda.synchronize.call_count, 200)
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 100)


if __name__ == "__main__":
    unittest.main()
