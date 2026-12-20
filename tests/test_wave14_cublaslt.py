from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).parents[1]
PATCH_DIR = ROOT / "patches" / "wave14-2-derisked-cublaslt"

PRIVATE_PAT = re.compile(
    r"(192\.168\.\d+\.\d+|asources\.com|spark-f975|gx10-e125|\blisong\b|\bthxgx10\b|\bopenclaw\b|\bOSSL-\d+)"
)


class Wave14CublasLtTests(unittest.TestCase):
    def test_patches_present_and_well_formed(self):
        expected = [
            "0148-mia-float-linear-engram-wkv.patch",
            "0149-mia-exl3-v2-markov-and-ape.patch",
            "0150-osslab-fast-plain-bf16-cublaslt.patch",
            "0151-mia-0111-roce-td-ext-verbs-inline.patch",
            "0152-mia-0112-decode-l2pf-skip-ix.patch",
            "0153-osslab-engram-iouring-flush-hardening.patch",
            "0154-mia-0114-tool-choice-none-keep-prompt-tools.patch",
            "0155-mia-0117-deliver-decode-before-finals.patch",
        ]
        for name in expected:
            p = PATCH_DIR / name
            self.assertTrue(p.is_file(), f"missing {name}")
            text = p.read_text(encoding="utf-8")
            self.assertIn("diff --git ", text)
            self.assertIn("Subject: [PATCH", text)
            self.assertIsNone(PRIVATE_PAT.search(text), f"private string found in {name}")

    def test_0151_to_0155_key_markers_and_vision_recovery(self):
        self.assertIn("inflight_wait_ns", (PATCH_DIR / "0151-mia-0111-roce-td-ext-verbs-inline.patch").read_text(encoding="utf-8"))
        self.assertIn("pf.x.noix", (PATCH_DIR / "0152-mia-0112-decode-l2pf-skip-ix.patch").read_text(encoding="utf-8"))
        self.assertIn("flushRing", (PATCH_DIR / "0153-osslab-engram-iouring-flush-hardening.patch").read_text(encoding="utf-8"))
        self.assertIn("prompt_tools", (PATCH_DIR / "0154-mia-0114-tool-choice-none-keep-prompt-tools.patch").read_text(encoding="utf-8"))
        self.assertIn("deliverReady", (PATCH_DIR / "0155-mia-0117-deliver-decode-before-finals.patch").read_text(encoding="utf-8"))
        for vp in ("vision/jpeg_recovery.py", "vision/image_processor.py"):
            p = PATCH_DIR / vp
            self.assertTrue(p.is_file(), f"missing {vp}")
            text = p.read_text(encoding="utf-8")
            self.assertIsNone(PRIVATE_PAT.search(text), f"private string found in {vp}")
            r = subprocess.run(["python3", "-m", "py_compile", str(p)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_0150_converts_only_plain_and_uses_per_stream_workspaces(self):
        text = (PATCH_DIR / "0150-osslab-fast-plain-bf16-cublaslt.patch").read_text(encoding="utf-8")
        self.assertIn('std.mem.endsWith(u8, n.name, ".plain")', text)
        self.assertNotIn('".ix_wp"', text)
        self.assertIn("const max_streams = 4;", text)
        self.assertIn("const workspace_bytes: usize = 8 * 1024 * 1024;", text)
        self.assertIn("fn workspaceFor(", text)

    def test_start_pair_script_syntax_and_sanitization(self):
        script = PATCH_DIR / "start-pair.sh"
        self.assertTrue(script.is_file())
        text = script.read_text(encoding="utf-8")
        self.assertIsNone(PRIVATE_PAT.search(text), "private string found in start-pair.sh")
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_docs_have_no_private_strings(self):
        for rel in (
            "README.md",
            "docs/wave14-2-derisked-25bpw.zh-TW.md",
            "docs/verification.zh-TW.md",
            "patches/wave14-2-derisked-cublaslt/README.zh-TW.md",
        ):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(PRIVATE_PAT.search(text), f"private string found in {rel}")


if __name__ == "__main__":
    unittest.main()
