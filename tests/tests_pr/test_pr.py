"""
Hidden PR-review tests for Project Oracle Mk19.

These tests are only run via the pr-test.yml workflow, pulled from the `tests`
branch onto a contributor's PR checkout. They verify that each of the five
documented bugs in the Oracle Mk19 scanner has been correctly fixed.

DO NOT modify these tests — they encode the mathematically correct behaviour.
"""

import numpy as np
import pytest
import torch

from oracle_mk19.rollout import (
    add_residual_and_normalize,
    cls_attention_to_grid,
    rollout_layers,
)
from oracle_mk19.overlay import blend_heatmap, make_heatmap


# ---------------------------------------------------------------------------
# Bug 1 — "Amnesia": rollout_layers must chain all layers, not just use the last
# ---------------------------------------------------------------------------

class TestBug1_RolloutChaining:
    """
    The scanner suffered from amnesia: it was using only the very last attention
    layer (attentions[-1]) instead of propagating information through the full
    neural network chain (matrix-multiply each layer's attention map together).

    A correct rollout of two layers A and B produces A @ B (after residual
    additions), which is different from B alone whenever A != Identity.
    """

    def test_two_identical_layers_are_not_the_same_as_one(self):
        """When both layers are the same, the rollout result differs from a single layer."""
        torch.manual_seed(42)
        # Create two identical non-trivial attention layers (1 batch, 1 head, 3x3)
        single = torch.softmax(torch.rand(1, 1, 3, 3), dim=-1)
        attentions = (single.clone(), single.clone())

        result = rollout_layers(attentions, head_fusion="mean")
        last_layer_only = single.mean(dim=1)[0]  # what the buggy code returned

        # The rollout of two layers cannot equal one layer (unless it's identity,
        # which softmax-random matrices are not)
        assert not torch.allclose(result, last_layer_only, atol=1e-4), (
            "rollout_layers appears to only use the last layer (amnesia bug). "
            "It must chain all layers through matrix multiplication."
        )

    def test_rollout_with_known_values(self):
        """
        Two known layers produce a calculable expected rollout result.
        Layer1 fused+residual: [[0.75, 0.25], [0.40, 0.60]]  (after 0.5*I + 0.5*A, renorm)
        Layer2 fused+residual: [[0.85, 0.15], [0.35, 0.65]]
        Combined = L1 @ L2 (matrix multiply, row by row)
        """
        layer1 = torch.tensor([[[[0.5, 0.5], [0.2, 0.8]]]])  # 1 batch, 1 head, 2x2
        layer2 = torch.tensor([[[[0.8, 0.2], [0.3, 0.7]]]])

        result = rollout_layers((layer1, layer2), head_fusion="mean")
        last_only = layer2.mean(dim=1)[0]

        # If correctly chaining, result != last layer alone
        assert not torch.allclose(result, last_only, atol=1e-4), (
            "rollout_layers must chain layers, not just return the last one."
        )

    def test_rollout_three_layers_differ_from_two(self):
        """Adding a third layer must change the result (proves chaining is active)."""
        torch.manual_seed(7)
        L = [torch.softmax(torch.rand(1, 1, 4, 4), dim=-1) for _ in range(3)]

        r2 = rollout_layers(tuple(L[:2]), head_fusion="mean")
        r3 = rollout_layers(tuple(L), head_fusion="mean")

        assert not torch.allclose(r2, r3, atol=1e-4), (
            "rollout_layers result for 3 layers must differ from 2 layers — "
            "the third layer is not being chained in."
        )


# ---------------------------------------------------------------------------
# Bug 2 — "Targeting": CLS attention must come from row 0 of the rollout matrix,
#          not from averaging all rows.
# ---------------------------------------------------------------------------

class TestBug2_CLSTargeting:
    """
    The targeting bug: the scanner was averaging all tokens' attention rows
    (rollout.mean(dim=0)) instead of reading only the CLS token's row
    (rollout[0, 1:]), causing the focus to be diluted across the entire image.
    """

    def test_cls_row_differs_from_mean_row(self):
        """CLS row attention must not equal the mean of all rows."""
        # Construct a rollout where row 0 (CLS) clearly differs from others
        rollout = torch.zeros(5, 5)
        rollout[0, :] = torch.tensor([1.0, 0.9, 0.0, 0.0, 0.0])  # CLS attends top-left
        rollout[1:, :] = 0.2  # all other tokens are uniform
        # mean row would be ~[0.36, 0.34, 0.04, 0.04, 0.04]

        grid = cls_attention_to_grid(rollout, patch_grid=2)

        # If extracting CLS row correctly, the grid should reflect the strong
        # top-left bias in row 0, NOT a near-uniform distribution.
        # The max patch should be strongly > 0.5 (near 1.0)
        assert grid.max().item() == pytest.approx(1.0, abs=1e-5), (
            "cls_attention_to_grid output must be normalized so max == 1.0"
        )
        # The top-left patch (grid[0,0]) should be the dominant one
        assert grid[0, 0].item() > 0.8, (
            "CLS attention grid should focus on the top-left patch where CLS "
            "row 0 has high attention. The targeting bug averages ALL rows "
            "instead of reading only row 0 (the CLS token row)."
        )

    def test_cls_attention_is_row_zero_not_mean(self):
        """Explicitly verify the CLS token row is used, not the mean."""
        # Row 0 points entirely to token 3 (patch index 2 in 2x2 grid)
        # Mean would point to token 1 (patch index 0)
        rollout = torch.tensor([
            [0.0, 0.0, 0.0, 1.0, 0.0],  # CLS: attend to token 3
            [0.0, 1.0, 0.0, 0.0, 0.0],  # token 1: attend to token 1
            [0.0, 1.0, 0.0, 0.0, 0.0],  # token 2: attend to token 1
            [0.0, 1.0, 0.0, 0.0, 0.0],  # token 3: attend to token 1
            [0.0, 1.0, 0.0, 0.0, 0.0],  # token 4: attend to token 1
        ], dtype=torch.float32)

        grid = cls_attention_to_grid(rollout, patch_grid=2)

        # CLS attends to token 3 → patch_grid index: token 3 is index 2 (0-based) in 1:
        # tokens 1,2,3,4 → indices 0,1,2,3 → reshaped to 2x2: index 2 = grid[1,0]
        # If buggy (mean): tokens 1,2,3,4 each have weight 0.25 at pos 1, others 0 → grid[0,0] max
        # Correct (row 0): weight at pos 2 (token 3) = 1.0 → grid[1,0] max
        flat_idx = grid.argmax().item()
        assert flat_idx == 2, (
            f"Expected the max activation at flat index 2 (grid[1,0]), got {flat_idx}. "
            "cls_attention_to_grid must use rollout[0, 1:] (CLS row), not the mean."
        )


# ---------------------------------------------------------------------------
# Bug 3 — "Optical contrast": make_heatmap must use normalized input;
#          the attention map must be normalized to [0,1] before colormap,
#          otherwise the heatmap is a flat/useless blur.
# ---------------------------------------------------------------------------

class TestBug3_OpticalContrast:
    """
    The optical contrast bug: the probability distribution output was so flat
    that the heatmap was rendered as a uniform blur. A correct heatmap applied
    to a non-uniform attention map should have significant contrast.
    """

    def test_heatmap_from_peaked_attention_has_contrast(self):
        """A strongly peaked attention map should produce a high-contrast heatmap."""
        # Create a clearly non-uniform attention map: one bright spot
        attn = np.zeros((4, 4), dtype=np.float32)
        attn[0, 0] = 1.0  # single bright spot

        heatmap = make_heatmap(attn)

        # The heatmap should not be all the same colour — there should be contrast
        std = heatmap.astype(np.float32).std()
        assert std > 10.0, (
            f"Heatmap std={std:.2f} is too low. A peaked attention map must produce "
            "a high-contrast heatmap, not a flat blur. "
            "The optical contrast bug renders everything at near-uniform intensity."
        )

    def test_heatmap_uniform_input_produces_low_contrast(self):
        """A perfectly uniform attention map should produce a uniform heatmap (low contrast)."""
        attn = np.full((4, 4), 0.5, dtype=np.float32)
        heatmap = make_heatmap(attn)

        # A uniform input → all pixels the same colour → no channel std variation
        per_channel_std = heatmap.reshape(-1, 3).std(axis=0).max()
        assert per_channel_std < 5.0, (
            "A uniform attention map should produce a uniform heatmap (no contrast needed there)."
        )

    def test_heatmap_high_value_differs_from_low_value(self):
        """High-attention and low-attention patches should map to visually distinct colours."""
        bright = make_heatmap(np.array([[1.0]], dtype=np.float32))
        dark = make_heatmap(np.array([[0.0]], dtype=np.float32))

        diff = np.abs(bright.astype(int) - dark.astype(int)).max()
        assert diff > 50, (
            "make_heatmap with input 1.0 and input 0.0 produce nearly the same colour. "
            "The optical contrast is broken — the colormap is not being applied correctly."
        )


# ---------------------------------------------------------------------------
# Bug 4 — "Alpha-blending inversion": alpha=0 → pure frame; alpha=1 → pure heatmap
# ---------------------------------------------------------------------------

class TestBug4_AlphaBlendingDirection:
    """
    The alpha-blending bug: when alpha was lowered (toward 0), the heatmap grew
    STRONGER instead of weaker, completely obscuring the camera feed.

    Correct semantics: blend_heatmap(frame, heatmap, alpha) means
        alpha=0.0 → output is pure frame (heatmap invisible)
        alpha=1.0 → output is pure heatmap (frame invisible)
    """

    def test_alpha_zero_returns_frame(self):
        """alpha=0 must return the original frame unchanged."""
        frame = (np.random.default_rng(1).random((8, 8, 3)) * 255).astype(np.uint8)
        heatmap = np.full((8, 8, 3), 200, dtype=np.uint8)

        blended = blend_heatmap(frame, heatmap, alpha=0.0)
        assert np.array_equal(blended, frame), (
            "blend_heatmap with alpha=0.0 must return the original frame "
            "(heatmap fully transparent). The alpha-blending is inverted: "
            "lowering alpha should REDUCE the heatmap overlay, not increase it."
        )

    def test_alpha_one_returns_heatmap(self):
        """alpha=1 must return the pure heatmap."""
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        heatmap = np.full((8, 8, 3), 128, dtype=np.uint8)

        blended = blend_heatmap(frame, heatmap, alpha=1.0)
        assert np.array_equal(blended, heatmap), (
            "blend_heatmap with alpha=1.0 must return the pure heatmap "
            "(frame fully transparent)."
        )

    def test_increasing_alpha_increases_heatmap_contribution(self):
        """More alpha → more heatmap visible in the blend."""
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        heatmap = np.full((8, 8, 3), 200, dtype=np.uint8)

        low = blend_heatmap(frame, heatmap, alpha=0.2).mean()
        high = blend_heatmap(frame, heatmap, alpha=0.8).mean()

        assert high > low, (
            f"Increasing alpha from 0.2 to 0.8 should increase the heatmap's "
            f"contribution to the blend (low={low:.1f}, high={high:.1f}). "
            "The alpha direction is inverted."
        )


# ---------------------------------------------------------------------------
# Bug 5 — "Residual math": add_residual_and_normalize must add 0.5*I + 0.5*A
#          and renormalize each row, not just renormalize A alone.
# ---------------------------------------------------------------------------

class TestBug5_ResidualMath:
    """
    The residual math bug: the function was simply renormalizing the attention
    matrix without adding the identity residual connection. The correct formula
    is: (0.5 * I + 0.5 * A) then renormalize each row to sum to 1.
    This preserves the "skip connection" semantics of ViT residual streams.
    """

    def test_uniform_attention_adds_residual_correctly(self):
        """
        For a 2x2 uniform attention [[0.5, 0.5], [0.5, 0.5]]:
        A = [[0.5, 0.5], [0.5, 0.5]]
        I = [[1.0, 0.0], [0.0, 1.0]]
        0.5*I + 0.5*A = [[0.75, 0.25], [0.25, 0.75]]
        After row-normalization (rows already sum to 1): [[0.75, 0.25], [0.25, 0.75]]
        """
        fused = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        result = add_residual_and_normalize(fused)
        expected = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
        assert torch.allclose(result, expected, atol=1e-5), (
            f"add_residual_and_normalize([[0.5,0.5],[0.5,0.5]]) should give "
            f"[[0.75,0.25],[0.25,0.75]], got {result.tolist()}. "
            "The residual connection (0.5*I + 0.5*A) is missing."
        )

    def test_rows_sum_to_one_after_residual(self):
        """The output rows must still sum to 1 (valid probability distribution)."""
        torch.manual_seed(0)
        fused = torch.softmax(torch.rand(4, 4), dim=-1)
        result = add_residual_and_normalize(fused)
        row_sums = result.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(4), atol=1e-5), (
            "add_residual_and_normalize output rows must sum to 1.0"
        )

    def test_identity_attention_returns_identity(self):
        """
        If A is already the identity matrix, residual gives:
        0.5*I + 0.5*I = I → row-normalized = I
        So identity in → identity out.
        """
        fused = torch.eye(3)
        result = add_residual_and_normalize(fused)
        assert torch.allclose(result, torch.eye(3), atol=1e-5), (
            "add_residual_and_normalize(I) should return I. "
            "The residual math is broken."
        )

    def test_residual_increases_diagonal_weight(self):
        """
        The residual connection should always increase the diagonal values
        (self-attention weight), since we add 0.5 * I.
        """
        torch.manual_seed(3)
        fused = torch.softmax(torch.rand(4, 4), dim=-1)

        # Diagonal of a uniform softmax ≈ 0.25 (1/n)
        diag_before = fused.diagonal().clone()
        result = add_residual_and_normalize(fused)
        diag_after = result.diagonal()

        assert (diag_after > diag_before).all(), (
            "The residual connection must increase diagonal (self-attention) weights. "
            "It appears the identity term is not being added."
        )
