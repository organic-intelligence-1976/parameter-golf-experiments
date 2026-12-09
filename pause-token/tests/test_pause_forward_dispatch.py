from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import torch
    import torch.nn.functional as F
    from train_gpt import GPT, dequantize_state_dict_int8, quantize_state_dict_int8
except ModuleNotFoundError as exc:  # pragma: no cover - local env may not have torch installed.
    torch = None
    F = None
    GPT = None
    dequantize_state_dict_int8 = None
    quantize_state_dict_int8 = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def make_model(*, pause_enabled: bool, pause_rope_mode: str, pause_every_n_tokens: int = 1) -> GPT:
    torch.manual_seed(123)
    model = GPT(
        vocab_size=32,
        num_layers=2,
        model_dim=16,
        num_heads=4,
        num_kv_heads=4,
        mlp_mult=2,
        tie_embeddings=True,
        tied_embed_init_std=0.02,
        logit_softcap=30.0,
        rope_base=10000.0,
        qk_gain_init=1.5,
        pause_enabled=pause_enabled,
        pause_every_n_tokens=pause_every_n_tokens,
        pause_rope_mode=pause_rope_mode,
    )
    return model.eval()


def manual_loop_over_positions(model: GPT, input_ids: torch.Tensor) -> torch.Tensor:
    logits = []
    for end in range(1, input_ids.size(1) + 1):
        logits.append(model.forward_logits(input_ids[:, :end])[:, -1:, :])
    return torch.cat(logits, dim=1)


@unittest.skipIf(IMPORT_ERROR is not None, f"missing dependency for pause dispatch tests: {IMPORT_ERROR}")
class PauseForwardDispatchTest(unittest.TestCase):
    def assert_forward_logits_match_manual_loop(self, *, pause_enabled: bool, pause_rope_mode: str) -> None:
        model = make_model(pause_enabled=pause_enabled, pause_rope_mode=pause_rope_mode)
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)

        with torch.no_grad():
            full_logits = model.forward_logits(input_ids)
            manual_logits = manual_loop_over_positions(model, input_ids)

        torch.testing.assert_close(full_logits, manual_logits, rtol=1e-5, atol=1e-6)

    def assert_forward_loss_uses_forward_logits(self, *, pause_enabled: bool, pause_rope_mode: str) -> None:
        model = make_model(pause_enabled=pause_enabled, pause_rope_mode=pause_rope_mode)
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)
        target_ids = torch.tensor([[5, 2, 9, 4, 1], [7, 8, 6, 0, 3]], dtype=torch.long)

        with torch.no_grad():
            logits = model.forward_logits(input_ids)
            manual_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
            forward_loss = model(input_ids, target_ids)

        torch.testing.assert_close(forward_loss, manual_loss, rtol=1e-6, atol=1e-6)

    def assert_pause_shapes_and_loss_alignment(self, *, pause_rope_mode: str) -> None:
        model = make_model(pause_enabled=True, pause_rope_mode=pause_rope_mode)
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
        model = make_model(pause_enabled=True, pause_rope_mode=pause_rope_mode).train()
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
        self.assert_forward_loss_uses_forward_logits(pause_enabled=True, pause_rope_mode="interleaved")

    def test_pause_shared_loss_uses_forward_logits(self) -> None:
        self.assert_forward_loss_uses_forward_logits(pause_enabled=True, pause_rope_mode="shared")

    def test_pause_interleaved_shapes_and_loss_alignment(self) -> None:
        self.assert_pause_shapes_and_loss_alignment(pause_rope_mode="interleaved")

    def test_pause_shared_shapes_and_loss_alignment(self) -> None:
        self.assert_pause_shapes_and_loss_alignment(pause_rope_mode="shared")

    def test_sparse_pause_interleaved_forward_logits_match_manual_loop(self) -> None:
        model = make_model(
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

    def test_pause_quantized_state_dict_roundtrip_loads(self) -> None:
        model = make_model(pause_enabled=True, pause_rope_mode="shared")
        input_ids = torch.tensor([[1, 5, 2, 9, 4], [3, 7, 8, 6, 0]], dtype=torch.long)

        with torch.no_grad():
            logits_before = model.forward_logits(input_ids)
        quant_obj, _ = quantize_state_dict_int8(model.state_dict())
        roundtrip_state = dequantize_state_dict_int8(quant_obj)

        self.assertIn("think_emb", roundtrip_state)
        reloaded = make_model(pause_enabled=True, pause_rope_mode="shared")
        reloaded.load_state_dict(roundtrip_state, strict=True)
        reloaded.eval()
        with torch.no_grad():
            logits_after = reloaded.forward_logits(input_ids)

        torch.testing.assert_close(logits_after, logits_before, rtol=5e-3, atol=5e-3)


if __name__ == "__main__":
    unittest.main()
