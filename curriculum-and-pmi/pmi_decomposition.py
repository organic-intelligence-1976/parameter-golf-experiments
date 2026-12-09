"""rho_1(d) curve for FineWeb sp1024 bigram PMI.

Implements the script from section 7 of an internal design note (not included here).
Outputs: rho_1^low-rank(d) for d in {8, 16, 32, 64, 128, 256, 512} and the implied
d* at thresholds tau in {0.90, 0.95, 0.99}.

Result interpretation per that note:
  d* in [32, 64] with rho > 0.95: factored head is a strong bet (>=90% W_out savings)
  d* in [128, 256]: marginal -- 50% savings at small expressive cost
  d* >= 500: structural prior does not usefully compress; path fails
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "datasets" / "fineweb10B_sp1024" / "fineweb_train_000000.bin"
TOK = ROOT / "data" / "tokenizers" / "fineweb_1024_bpe.model"
HEADER_BYTES = 256 * 4  # 256 int32 shard header


def load_tokens(path: Path) -> np.ndarray:
    size = path.stat().st_size
    n = (size - HEADER_BYTES) // 2
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(HEADER_BYTES), dtype="<i4")
        assert header[0] == 20240520 and header[1] == 1, "unexpected shard header"
        n_decl = int(header[2])
        assert n_decl == n, (n_decl, n)
        return np.frombuffer(f.read(n * 2), dtype="<u2")


def main() -> None:
    t0 = time.time()
    sp = spm.SentencePieceProcessor(model_file=str(TOK))
    V = int(sp.GetPieceSize())
    print(f"vocab V = {V}")

    tokens = load_tokens(DATA)
    print(f"loaded {len(tokens):,} tokens from {DATA.name}")

    t = time.time()
    prev = tokens[:-1].astype(np.int64)
    cur = tokens[1:].astype(np.int64)
    flat = prev * V + cur
    counts = np.bincount(flat, minlength=V * V).reshape(V, V).astype(np.float64)
    print(f"bigram counts in {time.time() - t:.1f}s; "
          f"nnz/{V*V} = {(counts > 0).sum():,} / {V*V} "
          f"({(counts > 0).mean() * 100:.2f}%)")

    # PMI smoothing: epsilon-floor to avoid log(0). Use tight eps so smoothing
    # doesn't dominate; 1e-6 of the joint mass still leaves bigrams informative.
    eps = 1e-6
    total = counts.sum()
    joint = (counts + eps) / (total + eps * V * V)
    p_a = joint.sum(axis=1)  # marginal over second token
    p_b = joint.sum(axis=0)  # marginal over first
    log_joint = np.log(joint)
    log_a = np.log(p_a)
    log_b = np.log(p_b)
    PMI = log_joint - log_a[:, None] - log_b[None, :]
    PMI_sym = 0.5 * (PMI + PMI.T)

    t = time.time()
    lam, W = np.linalg.eigh(PMI_sym)  # ascending eigenvalues
    print(f"eigh in {time.time() - t:.1f}s; lam range [{lam[0]:.3f}, {lam[-1]:.3f}]")

    total_norm_sq = float((PMI_sym ** 2).sum())
    # Frobenius norm of the rank-d truncation by largest |lam|: sum of lam_i^2 over the chosen i.
    order = np.argsort(-np.abs(lam))
    print(f"||PMI_sym||_F^2 = {total_norm_sq:.3f}  (= sum lam_i^2 = {(lam ** 2).sum():.3f})")

    # cumulative captured-mass when keeping the top-k by |lam|
    lam_sorted_sq = (lam[order] ** 2)
    cum = np.cumsum(lam_sorted_sq)

    print()
    print("rho_1^low-rank(d) -- fraction of ||PMI_sym||_F^2 captured by top-d eigenpairs:")
    print(f"  {'d':>5}  {'rho':>8}  {'positive eigs in top-d':>24}")
    grid = [4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1023]
    for d in grid:
        if d > V:
            continue
        rho = float(cum[d - 1] / total_norm_sq)
        pos = int((lam[order[:d]] > 0).sum())
        print(f"  {d:5d}  {rho:8.4f}  {pos:>10d} / {d}")

    print()
    print("d* at thresholds tau:")
    for tau in (0.80, 0.90, 0.95, 0.99):
        idx = int(np.searchsorted(cum / total_norm_sq, tau) + 1)
        idx = min(idx, V)
        captured = float(cum[idx - 1] / total_norm_sq)
        print(f"  tau={tau:.2f}: d* = {idx:5d}  (rho = {captured:.4f})")

    # Bytes math at sp8192-scale -- speculative since we're measuring on sp1024.
    # Direct comparison is on sp1024.
    print()
    print("byte budget @ V=1024 for tied W_out at d*:")
    print(f"  full V*d_model for d_model=512:  {1024 * 512 * 6 / 8 / 1e6:.3f} MB at int6")
    for tau in (0.90, 0.95, 0.99):
        idx = int(np.searchsorted(cum / total_norm_sq, tau) + 1)
        idx = min(idx, V)
        savings = (512 - idx) / 512 * 100
        print(f"  tau={tau:.2f}: d*={idx:4d}  saving {savings:5.1f}% on output head")

    print(f"\ntotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
