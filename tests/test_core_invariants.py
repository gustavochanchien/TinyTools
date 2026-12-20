"""Core invariant tests for TinyTools (run via `python -m unittest discover -s tests -v`).

Fast (<10s) safety net asserting:
  1. Byte-safe tokenizer roundtrip (0 <unk>) across v2048, v4096, and byte256.
  2. Strict leak-free disjointness of TinyStories train/val and MASSIVE splits.
  3. Compact DSL formatting/parsing roundtrip and error-bucket classification.
  4. SpanTrie FSM 100% syntax validity and verbatim contiguous-span invariant.
  5. Q4_0 simulated weight quantization determinism and tied-embedding preservation.
  6. MTP-3 self-speculative decoding 100% bit-exactness vs standard 1-token greedy.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from constrained_decode import CompactSpanConstraint, generate_batch_gptneo_constrained
from evaluate import apply_simulated_weight_quantization, load_jsonl, load_trained_run
from helpers.run_mtp_study import load_mtp_run
from mtp_model import generate_speculative_mtp, generate_standard_single
from qat import disable_q4_qat, enable_q4_qat, fake_quant_q4_0_ste
from tool_schema import (
    NO_TOOL_LABEL,
    classify_error,
    format_target_compact,
    format_target_json,
    parse_prediction,
    score_prediction,
)
from vocab_prune import PrunedByteBPETokenizer


class TestDataAndTokenizerInvariants(unittest.TestCase):
    def test_tinystories_train_val_strictly_disjoint(self) -> None:
        val_p = ROOT / "data" / "tinystories_val120.jsonl"
        tr_p = ROOT / "data" / "tinystories_train_4000.jsonl"
        self.assertTrue(val_p.exists() and tr_p.exists(), "TinyStories caches missing")
        val_set = {json.loads(l)["text"].strip() for l in val_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        tr_set = {json.loads(l)["text"].strip() for l in tr_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        self.assertEqual(len(val_set & tr_set), 0, "Leakage between TinyStories train and val!")

    def test_massive_splits_disjoint(self) -> None:
        tr = {r["id"] for r in load_jsonl(ROOT / "data" / "train.jsonl")}
        va = {r["id"] for r in load_jsonl(ROOT / "data" / "val.jsonl")}
        te = {r["id"] for r in load_jsonl(ROOT / "data" / "test_clean.jsonl")}
        self.assertEqual(len(tr & va), 0)
        self.assertEqual(len(tr & te), 0)
        self.assertEqual(len(va & te), 0)

    def test_byte_safe_tokenizer_roundtrip(self) -> None:
        probes = [
            "CMD: turn off the lights in the conservatory\nOUT: <CALL> <TOOL:iot_hue_lightoff> <SLOT:house_place> conservatory </CALL> <END>",
            "CMD: what's the weather in Reykjavik? café naïve 12:45pm!\nOUT: <NO_TOOL> <END>",
            "CMD: turnoff the kitchne lites asap\nOUT: <CALL> <TOOL:iot_hue_lightoff> </CALL> <END>",
        ]
        tok_paths = [
            ROOT / "runs" / "1m_compact_v2048_s42" / "tokenizer.json",
            ROOT / "runs" / "8m_compact_v4096_s42" / "tokenizer.json",
            ROOT / "runs" / "1m_compact_byte256_s42" / "tokenizer.json",
        ]
        for tp in tok_paths:
            if not tp.exists():
                continue
            tok = PrunedByteBPETokenizer.load(tp)
            for s in probes:
                ids = tok.encode(s, add_eos=False)
                dec = tok.decode(ids, skip_eos=True)
                self.assertEqual(dec, s, f"Roundtrip failed for {tp.parent.name}")

    def test_dsl_roundtrip_and_scoring(self) -> None:
        cases = [
            ("iot_hue_lightdim", {"change_amount": "twenty percent", "house_place": "bedroom"}),
            ("alarm_set", {"time": "7 am"}),
            (NO_TOOL_LABEL, {}),
        ]
        for tool, args in cases:
            c_str = format_target_compact(tool, args)
            j_str = format_target_json(tool, args)
            pc = parse_prediction(c_str, "compact")
            pj = parse_prediction(j_str, "json")
            self.assertTrue(pc.valid_syntax and pj.valid_syntax)
            self.assertEqual(pc.tool, tool)
            self.assertEqual(pc.args, args)
            self.assertEqual(pj.tool, tool)
            self.assertEqual(pj.args, args)
            self.assertEqual(score_prediction(pc, tool, args)["exact_match"], 1.0)
            self.assertEqual(classify_error(pc, tool, args), "correct")


class TestModelQuantFSMAndMTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.test_rows = load_jsonl(ROOT / "data" / "test_clean.jsonl")[:32]

    def test_quant_determinism_and_tied_weights(self) -> None:
        run_dir = ROOT / "runs" / "1m_compact_v2048_s42"
        model, tok, _ = load_trained_run(run_dir, self.device)
        q1 = apply_simulated_weight_quantization(model, "int4").to(self.device)
        q2 = apply_simulated_weight_quantization(model, "int4").to(self.device)

        self.assertEqual(
            q1.transformer.wte.weight.data_ptr(),
            q1.lm_head.weight.data_ptr(),
            "Tied wte/lm_head broken after simulated INT4 quantization",
        )
        ids = torch.tensor([tok.encode(self.test_rows[0]["prompt"], add_eos=False)], device=self.device)
        with torch.no_grad():
            l1 = q1(input_ids=ids).logits
            l2 = q2(input_ids=ids).logits
        self.assertTrue(torch.equal(l1, l2), "INT4 quantization is not deterministic")

    def test_spantrie_syntax_and_verbatim_copy_invariants(self) -> None:
        run_dir = ROOT / "runs" / "1m_compact_v2048_s42"
        model, tok, _ = load_trained_run(run_dir, self.device)
        q4 = apply_simulated_weight_quantization(model, "int4").to(self.device)
        gen = generate_batch_gptneo_constrained(q4, tok, self.test_rows, max_new_tokens=40, device=self.device)
        for row, gids in zip(self.test_rows, gen):
            txt = tok.decode(gids, skip_eos=True)
            parsed = parse_prediction(txt, "compact")
            self.assertTrue(parsed.valid_syntax, f"SpanTrie produced invalid syntax: {txt!r}")
            utt_lo = " ".join(row["utt"].strip().lower().split())
            for k, v in parsed.args.items():
                self.assertIn(
                    v,
                    utt_lo,
                    f"SpanTrie emitted non-verbatim slot {k}={v!r} not in {utt_lo!r}",
                )

    def test_mtp3_lossless_bit_exact_int4(self) -> None:
        run_dir = ROOT / "runs" / "1m_compact_v2048_mtp3_s42"
        mtp_model, tok, _ = load_mtp_run(run_dir, self.device)
        q4 = apply_simulated_weight_quantization(mtp_model, "int4").to(self.device)
        q4.eval()

        for use_trie in (False, True):
            for row in self.test_rows:
                std_ids, _ = generate_standard_single(
                    q4.backbone, tok, row, max_new_tokens=40, device=self.device, use_trie=use_trie
                )
                stats = generate_speculative_mtp(
                    q4, tok, row, max_new_tokens=40, device=self.device, use_trie=use_trie
                )
                self.assertEqual(
                    stats.gen_ids,
                    std_ids,
                    f"MTP-3 mismatch (use_trie={use_trie}) on {row['id']}: {stats.gen_ids} != {std_ids}",
                )
                self.assertGreater(len(stats.gen_ids), 0)

    def test_qat_ste_grad_and_unwrap(self) -> None:
        w = torch.randn(16, 64, requires_grad=True)
        wq = fake_quant_q4_0_ste(w, group_size=64)
        (wq.sum()).backward()
        self.assertIsNotNone(w.grad)
        self.assertTrue(torch.allclose(w.grad, torch.ones_like(w)))

        run_dir = ROOT / "runs" / "1m_compact_v2048_s42"
        model, tok, _ = load_trained_run(run_dir, self.device)
        n_w = enable_q4_qat(model, group_size=64)
        self.assertGreater(n_w, 40)
        # Tied weight pointer stays shared inside wrappers
        self.assertEqual(
            model.transformer.wte.orig.weight.data_ptr(),
            model.lm_head.orig.weight.data_ptr(),
        )
        n_u = disable_q4_qat(model)
        self.assertEqual(n_u, n_w)
        self.assertEqual(
            model.transformer.wte.weight.data_ptr(),
            model.lm_head.weight.data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
