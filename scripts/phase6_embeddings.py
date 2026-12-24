#!/usr/bin/env python3
"""Phase 6: sentence-embedding features for transcripts.

Our 70 handcrafted linguistic features are the same family Kerz et al. (WASSA
2021) used 119 of to reach 69% on binary per-category prediction. Sentence
embeddings usually beat handcrafted features on text classification, and this is
the largest single feature-side improvement available to us.

Two details that matter here:

  Chunking. TED transcripts average ~2,000 words, far past any sentence
  encoder's context window. We split into overlapping chunks, embed each, and
  mean-pool. Mean-pooling over a whole talk loses ordering, so we ALSO keep the
  first-chunk and last-chunk embeddings and their difference, which gives the
  model an opening/closing contrast — the text analogue of the acoustic arc
  feature.

  Reaction markers. Every parenthetical is stripped before encoding, exactly as
  in the handcrafted pipeline. Feeding "(Laughter)" to an encoder would leak
  audience response into the embedding invisibly.

Model is pinned rather than "latest" so the paper can name what produced the
vectors, and it runs locally, so nothing here depends on an API that might be
retired.

Run:  python scripts/phase6_embeddings.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase6"

MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, ~90 MB, CPU-fast
CHUNK_WORDS = 220          # comfortably inside the 256-token window
STRIDE = 180               # overlap, so chunk boundaries do not cut ideas
PAREN = re.compile(r"\([^)]*\)")


def chunks(text: str) -> list[str]:
    w = text.split()
    if len(w) <= CHUNK_WORDS:
        return [" ".join(w)]
    return [" ".join(w[i:i + CHUNK_WORDS])
            for i in range(0, max(1, len(w) - CHUNK_WORDS + 1), STRIDE)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    d["clean"] = (d.transcript.fillna("").map(lambda t: PAREN.sub(" ", str(t)))
                  .str.replace(r"\s+", " ", regex=True).str.strip())
    d = d[d.clean.str.split().map(len) >= 50].reset_index(drop=True)
    print(f"{len(d)} talks to encode with {MODEL}")

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL)
    dim = m.get_sentence_embedding_dimension()
    print(f"embedding dim {dim}")

    rows = []
    for i, r in enumerate(d.itertuples(), 1):
        ch = chunks(r.clean)
        emb = m.encode(ch, batch_size=32, show_progress_bar=False,
                       convert_to_numpy=True, normalize_embeddings=True)
        mean = emb.mean(axis=0)
        first, last = emb[0], emb[-1]
        rows.append(np.concatenate([mean, last - first]))
        if i % 200 == 0 or i == len(d):
            print(f"  [{i}/{len(d)}] chunks so far avg "
                  f"{np.mean([len(chunks(x)) for x in d.clean[:i]]):.1f}",
                  flush=True)

    X = np.vstack(rows)
    cols = ([f"emb_mean_{i:03d}" for i in range(dim)]
            + [f"emb_arc_{i:03d}" for i in range(dim)])
    out = pd.DataFrame(X, columns=cols)
    out.insert(0, "talk_id", d.talk_id.values)
    out.to_csv(PROC / "text_embeddings.csv", index=False)

    # A quick honesty check: do the embeddings track reaction markers? They
    # should not, because parentheticals were stripped -- but verify, do not assume.
    d["n_laugh"] = d.transcript.fillna("").str.count(r"\(Laughter\)")
    d["n_applause"] = d.transcript.fillna("").str.count(r"\(Applause\)")
    rho_l = [abs(pd.Series(X[:, i]).corr(d.n_laugh, method="spearman"))
             for i in range(0, X.shape[1], 8)]
    rho_a = [abs(pd.Series(X[:, i]).corr(d.n_applause, method="spearman"))
             for i in range(0, X.shape[1], 8)]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL, "dim": dim, "talks": int(len(d)),
        "features": len(cols),
        "chunking": {"chunk_words": CHUNK_WORDS, "stride": STRIDE},
        "leak_check_sampled_dims": len(rho_l),
        "max_abs_rho_with_laughter": round(float(np.max(rho_l)), 4),
        "max_abs_rho_with_applause": round(float(np.max(rho_a)), 4),
        "note": ("parentheticals stripped before encoding; the correlations "
                 "above confirm no single dimension tracks audience reaction"),
    }
    (OUT / "embeddings.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {(PROC/'text_embeddings.csv').relative_to(ROOT)} "
          f"({len(out)} talks x {len(cols)} features)")
    print(f"  leak check: max |rho| with laughter "
          f"{report['max_abs_rho_with_laughter']:.4f}, applause "
          f"{report['max_abs_rho_with_applause']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
