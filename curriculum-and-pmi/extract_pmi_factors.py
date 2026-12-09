"""Extract top-d PMI eigenpairs and save as a tok_emb-ready .npz.

Companion to pmi_decomposition.py. Where pmi_decomposition reports rho_1(d)
curves for diagnosis, this script writes the actual tensor we will use to
initialize tok_emb in our modified GPT.

Output layout (saved as .npz):
  embed_init   shape (V, d_star)  -- tok_emb.weight initial value
                                     (V x d_star, in line with model.tok_emb)
  out_init     shape (V, d_star)  -- lm_head initial value when untied
                                     (= signed embed_init for symmetric PMI eigendecomp)
  meta         small JSON-as-bytes with diagnostics

When tie_embeddings=True (the default in Kevin Clark's 2026-04-05 record, PR #1394), we use embed_init
for both directions; the asymmetry of sign(lambda) is folded into the head
via training. When tie_embeddings=False, we use embed_init for tok_emb and
out_init for lm_head, and the sign asymmetry is exact at init.

Usage:
    python extract_pmi_factors.py \
        --variant sp1024 --d-star 64 --output results/pmi_sp1024_factors_d64.npz
    python extract_pmi_factors.py \
        --variant sp8192 --d-star 64 --output results/pmi_sp8192_factors_d64.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm


ROOT = Path(__file__).resolve().parent.parent
HEADER_BYTES = 256 * 4


def load_tokens(path: Path) -> np.ndarray:
    n = (path.stat().st_size - HEADER_BYTES) // 2
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(HEADER_BYTES), dtype="<i4")
        assert header[0] == 20240520 and header[1] == 1
        assert int(header[2]) == n
        return np.frombuffer(f.read(n * 2), dtype="<u2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="sp1024", choices=["sp1024", "sp8192"])
    ap.add_argument("--d-star", type=int, default=64)
    ap.add_argument("--eps", type=float, default=1e-6, help="add-eps smoothing on joint")
    ap.add_argument("--output", required=True)
    ap.add_argument("--all-shards", action="store_true",
                    help="aggregate over all available train shards (default: shard 0 only)")
    args = ap.parse_args()

    if args.variant == "sp1024":
        data_dir = ROOT / "data/datasets/fineweb10B_sp1024"
        tok_path = ROOT / "data/tokenizers/fineweb_1024_bpe.model"
    else:
        data_dir = ROOT / "data/datasets/fineweb10B_sp8192"
        tok_path = ROOT / "data/tokenizers/fineweb_8192_bpe.model"
        if not tok_path.exists():
            raise FileNotFoundError(
                f"sp8192 tokenizer not found at {tok_path}. Download with:\n"
                "  rm -f data/manifest.json && \\\n"
                "  MATCHED_FINEWEB_REPO_ID=kevclark/parameter-golf python3 \\\n"
                "    data/cached_challenge_fineweb.py --variant sp8192 --train-shards 128"
            )

    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    V = int(sp.GetPieceSize())
    print(f"[extract] V = {V}, d_star = {args.d_star}")

    shards = sorted(data_dir.glob("fineweb_train_*.bin"))
    if not args.all_shards:
        shards = shards[:1]
    print(f"[extract] aggregating over {len(shards)} train shard(s)")

    counts = np.zeros((V, V), dtype=np.float64)
    t = time.time()
    for sh in shards:
        toks = load_tokens(sh)
        flat = toks[:-1].astype(np.int64) * V + toks[1:].astype(np.int64)
        counts += np.bincount(flat, minlength=V * V).reshape(V, V).astype(np.float64)
        print(f"  + {sh.name}: {len(toks):,} tokens (cum total: {counts.sum():,.0f})")
    print(f"[extract] bigram count in {time.time() - t:.1f}s; "
          f"nnz = {(counts > 0).sum():,} / {V*V}")

    eps = args.eps
    total = counts.sum()
    joint = (counts + eps) / (total + eps * V * V)
    p_a = joint.sum(axis=1)
    p_b = joint.sum(axis=0)
    PMI = np.log(joint) - np.log(p_a)[:, None] - np.log(p_b)[None, :]
    PMI_sym = 0.5 * (PMI + PMI.T)

    t = time.time()
    lam, W = np.linalg.eigh(PMI_sym)
    print(f"[extract] eigh in {time.time() - t:.1f}s")

    order = np.argsort(-np.abs(lam))[:args.d_star]
    lam_top = lam[order]                   # signed top-d eigenvalues
    W_top = W[:, order]                    # V x d
    abs_sqrt = np.sqrt(np.abs(lam_top))    # length d
    sign = np.sign(lam_top)                # length d

    # Tied: use signed-sqrt scaling so that <embed_i, embed_j> ~ PMI_sym(i,j)
    # for the dominant components (modulo sign indefiniteness).
    embed_init = (W_top * abs_sqrt[None, :]).astype(np.float32)             # V x d
    # Untied: send the sign through to the output side instead.
    out_init = (W_top * (abs_sqrt * sign)[None, :]).astype(np.float32)      # V x d

    # rho diagnostics for the chosen d_star
    total_norm_sq = float((PMI_sym ** 2).sum())
    captured = float((lam[order] ** 2).sum())
    rho = captured / total_norm_sq

    meta = {
        "variant": args.variant,
        "V": V,
        "d_star": int(args.d_star),
        "rho_at_d_star": float(rho),
        "lam_top": lam_top.tolist(),
        "n_train_shards": len(shards),
        "n_tokens": int(counts.sum()),
        "smoothing_eps": float(eps),
    }
    print(f"[extract] rho_1(d_star={args.d_star}) = {rho:.4f}")
    print(f"[extract] {int((lam_top > 0).sum())}/{args.d_star} eigenvalues positive")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        embed_init=embed_init,
        out_init=out_init,
        meta=json.dumps(meta).encode("utf-8"),
    )
    print(f"[extract] wrote {args.output}")
    print(f"[extract] embed_init shape: {embed_init.shape}, dtype: {embed_init.dtype}")
    print(f"[extract] embed_init norm: ||.||_F = {np.linalg.norm(embed_init):.3f}")


if __name__ == "__main__":
    main()
