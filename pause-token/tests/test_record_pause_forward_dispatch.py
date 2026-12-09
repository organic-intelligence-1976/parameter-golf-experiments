from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:  # pragma: no cover - local env may not have torch installed.
    torch = None
    F = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


ROOT = Path(__file__).resolve().parents[1]
RECORD_TRAIN = ROOT / "record_base" / "train_gpt.py"


def fake_flash_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True) -> torch.Tensor:
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    if k_t.size(1) != q_t.size(1):
        repeat = q_t.size(1) // k_t.size(1)
        k_t = k_t.repeat_interleave(repeat, dim=1)
        v_t = v_t.repeat_interleave(repeat, dim=1)
    y = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=causal)
    return y.transpose(1, 2).contiguous()


def load_record_module():
    fake_flash_module = types.ModuleType("flash_attn_interface")
    fake_flash_module.flash_attn_func = fake_flash_attn_func
    sys.modules["flash_attn_interface"] = fake_flash_module
    spec = importlib.util.spec_from_file_location("record_20260401_train_gpt", RECORD_TRAIN)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_hparams(module, *, pause_enabled: bool, pause_rope_mode: str, pause_every_n_tokens: int = 1):
    h = module.Hyperparameters()
    h.vocab_size = 32
    h.num_layers = 2
    h.xsa_last_n = 0
    h.num_kv_heads = 4
    h.model_dim = 16
    h.embedding_dim = 16
    h.num_heads = 4
    h.mlp_mult = 2.0
    h.skip_gates_enabled = True
    h.tie_embeddings = True
    h.logit_softcap = 30.0
    h.rope_base = 10000.0
    h.rope_dims = 4
    h.train_seq_len = 8
    h.ln_scale = False
    h.ve_enabled = False
    h.ve_dim = 8
    h.ve_layers = ""
    h.qk_gain_init = 1.5
    h.tied_embed_init_std = 0.02
    h.pause_enabled = pause_enabled
    h.pause_every_n_tokens = pause_every_n_tokens
    h.pause_rope_mode = pause_rope_mode
    return h


def make_model(module, *, pause_enabled: bool, pause_rope_mode: str, pause_every_n_tokens: int = 1):
    torch.manual_seed(123)
    return module.GPT(make_hparams(
        module,
        pause_enabled=pause_enabled,
        pause_rope_mode=pause_rope_mode,
        pause_every_n_tokens=pause_every_n_tokens,
    )).eval()


def manual_loop_over_positions(model, input_ids: torch.Tensor) -> torch.Tensor:
    logits = []
    for end in range(1, input_ids.size(1) + 1):
        logits.append(model.forward_logits(input_ids[:, :end])[:, -1:, :])
    return torch.cat(logits, dim=1)


@unittest.skipIf(IMPORT_ERROR is not None, f"missing dependency for record pause tests: {IMPORT_ERROR}")
class RecordPauseForwardDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_record_module()

    def assert_forward_logits_match_manual_loop(self, *, pause_enabled: bool, pause_rope_mode: str) -> None:
        model = make_model(self.module, pause_enabled=pause_enabled, pause_rope_mode=pause_rope_mode)
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)

        with torch.no_grad():
            full_logits = model.forward_logits(input_ids)
            manual_logits = manual_loop_over_positions(model, input_ids)

        torch.testing.assert_close(full_logits, manual_logits, rtol=1e-5, atol=1e-6)

    def assert_forward_loss_uses_forward_logits(self, *, pause_rope_mode: str) -> None:
        model = make_model(self.module, pause_enabled=True, pause_rope_mode=pause_rope_mode)
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)
        target_ids = torch.tensor([[5, 2, 9, 4, 1], [7, 8, 6, 0, 3]], dtype=torch.long)

        with torch.no_grad():
            logits = model.forward_logits(input_ids)
            manual_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
            forward_loss = model(input_ids, target_ids)

        torch.testing.assert_close(forward_loss, manual_loss, rtol=1e-6, atol=1e-6)

    def assert_pause_shapes_and_loss_alignment(self, *, pause_rope_mode: str) -> None:
        model = make_model(self.module, pause_enabled=True, pause_rope_mode=pause_rope_mode)
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)
        target_ids = torch.tensor([[5, 2, 9, 4, 1], [7, 8, 6, 0, 3]], dtype=torch.long)

        with torch.no_grad():
            hidden = model._forward_hidden(input_ids)
            logits = model.forward_logits(input_ids)
            pause_logits = model._project_logits(hidden[:, 1::2, :])
            loss = model(input_ids, target_ids)

        self.assertEqual(hidden.shape, (2, 10, 16))
        self.assertEqual(logits.shape, (2, 5, 32))
        self.assertEqual(loss.ndim, 0)
        torch.testing.assert_close(logits, pause_logits, rtol=1e-6, atol=1e-6)

    def assert_sparse_pause_shapes_and_loss_alignment(self, *, pause_rope_mode: str) -> None:
        model = make_model(
            self.module,
            pause_enabled=True,
            pause_rope_mode=pause_rope_mode,
            pause_every_n_tokens=2,
        )
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)
        target_ids = torch.tensor([[5, 2, 9, 4, 1], [7, 8, 6, 0, 3]], dtype=torch.long)

        with torch.no_grad():
            hidden = model._forward_hidden(input_ids)
            logits = model.forward_logits(input_ids)
            positions = model._prediction_internal_positions(input_ids.size(1), input_ids.device)
            manual_logits = model._project_logits(hidden.index_select(1, positions))
            loss = model(input_ids, target_ids)

        self.assertEqual(hidden.shape, (2, 7, 16))
        self.assertEqual(logits.shape, (2, 5, 32))
        self.assertEqual(loss.ndim, 0)
        torch.testing.assert_close(logits, manual_logits, rtol=1e-6, atol=1e-6)

    def assert_tiny_overfit(self, *, pause_rope_mode: str) -> None:
        model = make_model(self.module, pause_enabled=True, pause_rope_mode=pause_rope_mode).train()
        input_ids = torch.tensor([[1, 5, 2, 9], [3, 7, 8, 6]], dtype=torch.long)
        target_ids = torch.tensor([[5, 2, 9, 4], [7, 8, 6, 0]], dtype=torch.long)
        opt = torch.optim.Adam(model.parameters(), lr=0.05)

        initial = float(model(input_ids, target_ids).item())
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids, target_ids)
            loss.backward()
            opt.step()
        final = float(model(input_ids, target_ids).item())

        self.assertLess(final, initial)

    def test_normal_forward_logits_match_manual_loop(self) -> None:
        self.assert_forward_logits_match_manual_loop(pause_enabled=False, pause_rope_mode="interleaved")

    def test_pause_interleaved_forward_logits_match_manual_loop(self) -> None:
        self.assert_forward_logits_match_manual_loop(pause_enabled=True, pause_rope_mode="interleaved")

    def test_pause_shared_forward_logits_match_manual_loop(self) -> None:
        self.assert_forward_logits_match_manual_loop(pause_enabled=True, pause_rope_mode="shared")

    def test_pause_interleaved_loss_uses_forward_logits(self) -> None:
        self.assert_forward_loss_uses_forward_logits(pause_rope_mode="interleaved")

    def test_pause_shared_loss_uses_forward_logits(self) -> None:
        self.assert_forward_loss_uses_forward_logits(pause_rope_mode="shared")

    def test_pause_interleaved_shapes_and_loss_alignment(self) -> None:
        self.assert_pause_shapes_and_loss_alignment(pause_rope_mode="interleaved")

    def test_pause_shared_shapes_and_loss_alignment(self) -> None:
        self.assert_pause_shapes_and_loss_alignment(pause_rope_mode="shared")

    def test_sparse_pause_interleaved_forward_logits_match_manual_loop(self) -> None:
        model = make_model(
            self.module,
            pause_enabled=True,
            pause_rope_mode="interleaved",
            pause_every_n_tokens=2,
        )
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)

        with torch.no_grad():
            full_logits = model.forward_logits(input_ids)
            manual_logits = manual_loop_over_positions(model, input_ids)

        torch.testing.assert_close(full_logits, manual_logits, rtol=1e-5, atol=1e-6)

    def test_sparse_pause_shared_forward_logits_match_manual_loop(self) -> None:
        model = make_model(
            self.module,
            pause_enabled=True,
            pause_rope_mode="shared",
            pause_every_n_tokens=2,
        )
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)

        with torch.no_grad():
            full_logits = model.forward_logits(input_ids)
            manual_logits = manual_loop_over_positions(model, input_ids)

        torch.testing.assert_close(full_logits, manual_logits, rtol=1e-5, atol=1e-6)

    def test_sparse_pause_interleaved_shapes_and_loss_alignment(self) -> None:
        self.assert_sparse_pause_shapes_and_loss_alignment(pause_rope_mode="interleaved")

    def test_sparse_pause_shared_shapes_and_loss_alignment(self) -> None:
        self.assert_sparse_pause_shapes_and_loss_alignment(pause_rope_mode="shared")

    def test_pause_interleaved_tiny_overfit(self) -> None:
        self.assert_tiny_overfit(pause_rope_mode="interleaved")

    def test_pause_shared_tiny_overfit(self) -> None:
        self.assert_tiny_overfit(pause_rope_mode="shared")


if __name__ == "__main__":
    unittest.main()
