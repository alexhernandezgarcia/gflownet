"""
Compare the append-only and bidirectional GFlowNets from their exact distribution
CSVs (written by exact_distribution_metrics in gflownet/utils/tf8/lr_tests.py).

Each CSV has one row per 8-mer (65,536 rows):
    string, score, log_p_model, log_p_target
where p_model is the trained GFlowNet's probability of generating the sequence and
p_target = R(x) / Z is the probability it should have.

Usage (from the repo root):
    python test.py
    python test.py path\\to\\distribution_append_only.csv path\\to\\distribution_bidir.csv

Everything printed is exact: it is computed from the full distributions, with no
sampling.
"""

import sys

import numpy as np
import pandas as pd

DEFAULT_APPEND = r"C:\GFlowNets_Project\gflownet\distribution_append_only.csv"
DEFAULT_BIDIR = r"C:\GFlowNets_Project\gflownet\distribution_bidir.csv"
N_BINS = 25     # bins across all scores (section 3a)
TOP_BINS = 20   # bins inside the top 10% (section 3b)
MOTIFS = ["GATA", "TATC", "ATAC", "GATAC", "TATCA"]
LETTERS = "ACGT"


# ----------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------
def load(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    expected = {"string", "score", "log_p_model", "log_p_target"}
    missing = expected - set(d.columns)
    if missing:
        sys.exit(f"{path} is missing columns {sorted(missing)}")
    return d.sort_values("string").reset_index(drop=True)


# ----------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------
def metrics(lp, lt):
    """Exact divergences between model (log p) and target (log pi)."""
    p, t = np.exp(lp), np.exp(lt)
    m = 0.5 * (p + t)
    lm = np.log(m)
    diff = lt - lp  # = log R - log p up to a constant
    return {
        "sum p(model)": p.sum(),
        "KL(target || model)": max(0.0, np.sum(t * (lt - lp))),
        "KL(model || target)": max(0.0, np.sum(p * (lp - lt))),
        "JSD": max(0.0, 0.5 * np.sum(t * (lt - lm)) + 0.5 * np.sum(p * (lp - lm))),
        "Total variation": 0.5 * np.abs(p - t).sum(),
        "Hellinger distance": np.sqrt(max(0.0, 1 - np.sum(np.sqrt(p * t)))),
        "Var(log R - log p), all seqs": diff.var(),
        "Var(log R - log p), target-weighted": np.sum(t * (diff - np.sum(t * diff)) ** 2),
        "Entropy of model (nats)": -np.sum(p * lp),
        "Entropy of target (nats)": -np.sum(t * lt),
        "Pearson corr(log p, log target)": np.corrcoef(lp, lt)[0, 1],
        "Spearman corr(log p, log target)": pd.Series(lp).corr(pd.Series(lt), method="spearman"),
    }


def fmt(v):
    return f"{v:.4f}" if abs(v) < 1000 else f"{v:,.1f}"


def header(title):
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def winner(a, b, lower_is_better=True):
    if np.isclose(a, b, rtol=1e-3, atol=1e-6):
        return "tie"
    better_append = (a < b) if lower_is_better else (a > b)
    return "append" if better_append else "bidir"


def bin_table(masks, labels, t, probs, models, lt):
    """Print the per-bin comparison for a list of boolean masks."""
    print(f"{'bin':>4} {'score range':>15} {'#seqs':>6} | {'target':>7} {'append':>7} {'bidir':>7} | "
          f"{'mean diff A':>11} {'mean diff B':>11} | {'var diff A':>10} {'var diff B':>10} | "
          f"{'KL part A':>9} {'KL part B':>9}")
    for k, (m, label) in enumerate(zip(masks, labels)):
        if m.sum() == 0:
            continue
        da, db = lt[m] - models["append"][m], lt[m] - models["bidir"][m]
        print(f"{k + 1:>4} {label:>15} {m.sum():>6} | "
              f"{t[m].sum():>7.2%} {probs['append'][m].sum():>7.2%} {probs['bidir'][m].sum():>7.2%} | "
              f"{da.mean():>11.3f} {db.mean():>11.3f} | {da.var():>10.3f} {db.var():>10.3f} | "
              f"{np.sum(t[m] * da):>9.4f} {np.sum(t[m] * db):>9.4f}")
    print("A = append-only, B = bidirectional. For a perfect model, every 'mean diff' is "
          "the same and every 'var diff' is 0.")


def equal_count_bins(values, n_bins):
    """Masks for n_bins bins with (almost) the same number of sequences, lowest first."""
    order = np.argsort(values, kind="stable")
    masks, labels = [], []
    for chunk in np.array_split(order, n_bins):
        m = np.zeros(len(values), dtype=bool)
        m[chunk] = True
        masks.append(m)
        labels.append(f"{values[chunk].min():6.3f}-{values[chunk].max():6.3f}")
    return masks, labels


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main():
    path_a = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_APPEND
    path_b = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_BIDIR
    A, B = load(path_a), load(path_b)

    if not (A.string.equals(B.string) and np.allclose(A.log_p_target, B.log_p_target)):
        sys.exit("The two files do not have the same sequences and target - "
                 "were they made with the same proxy and beta?")

    lt = A.log_p_target.values
    t = np.exp(lt)
    score = A.score.values
    strings = A.string.values
    models = {"append": A.log_p_model.values, "bidir": B.log_p_model.values}
    probs = {k: np.exp(v) for k, v in models.items()}
    n = len(t)
    print(f"Append-only:   {path_a}")
    print(f"Bidirectional: {path_b}")
    print(f"{n:,} sequences; uniform sampling would give each {1 / n:.2e}")

    # ------------------------------------------------------------------ overall
    header("1. Overall metrics (exact, all sequences)")
    ma, mb = metrics(models["append"], lt), metrics(models["bidir"], lt)
    higher_better = {"Pearson corr(log p, log target)", "Spearman corr(log p, log target)"}
    neutral = {"sum p(model)", "Entropy of model (nats)", "Entropy of target (nats)"}
    print(f"{'metric':<40} {'append-only':>14} {'bidirectional':>14} {'better':>8}")
    for k in ma:
        w = "" if k in neutral else winner(ma[k], mb[k], lower_is_better=k not in higher_better)
        print(f"{k:<40} {fmt(ma[k]):>14} {fmt(mb[k]):>14} {w:>8}")
    print("  (lower is better for divergences and variances; higher for correlations;"
          " entropy closer to the target's is better)")

    # ------------------------------------------------------------------ top-k mass
    header("2. Probability on the best sequences (by true score)")
    order = np.argsort(-score)
    print(f"{'top-k':>8} {'target':>9} {'append':>9} {'bidir':>9}   (share of all probability)")
    for k in [1, 10, 100, 1000, 6554]:
        idx = order[:k]
        label = f"{k}" if k != 6554 else "top 10%"
        print(f"{label:>8} {t[idx].sum():>9.2%} {probs['append'][idx].sum():>9.2%} "
              f"{probs['bidir'][idx].sum():>9.2%}")

    # ------------------------------------------------------------------ by score bin
    # Deciles, used by sections 4 and 5
    edges = np.quantile(score, np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, 9)

    header(f"3a. Breakdown by score: {N_BINS} bins with the same number of sequences, lowest first")
    print("Probability mass in each bin, and how well each model matches the target there.")
    print("mean diff = average of log target - log model in the bin: higher than the other "
          "bins = model under-samples it, lower = over-samples.")
    print("KL part = the bin's contribution to KL(target || model).\n")
    masks, labels = equal_count_bins(score, N_BINS)
    bin_table(masks, labels, t, probs, models, lt)

    header(f"3b. Zoom into the top 10% of scores ({TOP_BINS} bins), where most of the "
           f"target probability is")
    top_idx = np.argsort(-score)[: len(score) // 10]
    top_mask = np.zeros(len(score), dtype=bool)
    top_mask[top_idx] = True
    print(f"The top 10% hold {t[top_mask].sum():.2%} of the target probability, "
          f"{probs['append'][top_mask].sum():.2%} of append-only's and "
          f"{probs['bidir'][top_mask].sum():.2%} of bidirectional's.\n")
    sub_masks, sub_labels = equal_count_bins(score[top_mask], TOP_BINS)
    full_masks = []
    for m in sub_masks:
        fm = np.zeros(len(score), dtype=bool)
        fm[np.where(top_mask)[0][m]] = True
        full_masks.append(fm)
    bin_table(full_masks, sub_labels, t, probs, models, lt)

    header("3c. Zoom into the top 1% of scores (10 bins)")
    top1_idx = np.argsort(-score)[: max(10, len(score) // 100)]
    top1_mask = np.zeros(len(score), dtype=bool)
    top1_mask[top1_idx] = True
    print(f"The top 1% hold {t[top1_mask].sum():.2%} of the target probability, "
          f"{probs['append'][top1_mask].sum():.2%} of append-only's and "
          f"{probs['bidir'][top1_mask].sum():.2%} of bidirectional's.\n")
    sub_masks, sub_labels = equal_count_bins(score[top1_mask], 10)
    full_masks = []
    for m in sub_masks:
        fm = np.zeros(len(score), dtype=bool)
        fm[np.where(top1_mask)[0][m]] = True
        full_masks.append(fm)
    bin_table(full_masks, sub_labels, t, probs, models, lt)

    # ------------------------------------------------------------------ where the variance comes from
    header("4. Where Var(log R - log p) comes from")
    for name, lp in models.items():
        diff = lt - lp
        dev2 = (diff - diff.mean()) ** 2
        low = bins <= 2
        high = bins >= 7
        print(f"{name:>7}: lowest-30%-score sequences contribute {dev2[low].sum() / dev2.sum():.1%} "
              f"of the variance, highest-30% contribute {dev2[high].sum() / dev2.sum():.1%}")

    # ------------------------------------------------------------------ head to head
    header("5. Head to head: which model is closer to the target, sequence by sequence")
    err_a = np.abs(models["append"] - lt - np.mean(models["append"] - lt))
    err_b = np.abs(models["bidir"] - lt - np.mean(models["bidir"] - lt))
    closer_b = err_b < err_a
    print(f"(error = |log model - log target|, after removing each model's average offset)")
    print(f"Bidirectional is closer on {closer_b.mean():.1%} of all sequences "
          f"(unweighted), and on sequences holding {t[closer_b].sum():.1%} of the target probability.")
    for lo, hi, label in [(0, 3, "lowest 30% scores"), (3, 7, "middle 40%"), (7, 10, "highest 30%")]:
        m = (bins >= lo) & (bins < hi)
        print(f"  {label:<18}: bidirectional closer on {closer_b[m].mean():.1%}")

    # ------------------------------------------------------------------ biggest mistakes
    header("6. Biggest mistakes (ratio = model probability / target probability)")
    for name, lp in models.items():
        p = probs[name]
        ratio = lp - lt
        over = np.argsort(-(p - t))[:5]
        under = np.argsort(-(t - p))[:5]
        print(f"\n{name} - most OVER-sampled (by probability mass):")
        for i in over:
            print(f"   {strings[i]}  score {score[i]:.3f}  model {p[i]:.2e}  target {t[i]:.2e}  "
                  f"ratio {np.exp(ratio[i]):6.2f}x")
        print(f"{name} - most UNDER-sampled (by probability mass):")
        for i in under:
            print(f"   {strings[i]}  score {score[i]:.3f}  model {p[i]:.2e}  target {t[i]:.2e}  "
                  f"ratio {np.exp(ratio[i]):6.2f}x")

    # ------------------------------------------------------------------ motifs
    header("7. Probability on sequences containing known motifs")
    print(f"{'motif':>7} {'#seqs':>6} | {'target':>8} {'append':>8} {'bidir':>8}")
    s = pd.Series(strings)
    for motif in MOTIFS:
        m = s.str.contains(motif).values
        print(f"{motif:>7} {m.sum():>6} | {t[m].sum():>8.2%} {probs['append'][m].sum():>8.2%} "
              f"{probs['bidir'][m].sum():>8.2%}")

    # ------------------------------------------------------------------ letters by position
    header("8. Letter frequency by position (probability-weighted)")
    pos_letters = np.array([list(x) for x in strings])
    for name, w in [("target", t), ("append", probs["append"]), ("bidir", probs["bidir"])]:
        print(f"\n{name}:   " + "  ".join(f"pos{i + 1}" for i in range(pos_letters.shape[1])))
        for letter in LETTERS:
            cells = [np.sum(w[pos_letters[:, i] == letter]) for i in range(pos_letters.shape[1])]
            print(f"   {letter}     " + "  ".join(f"{c:4.0%}" for c in cells))
    print("\nTotal variation per position (how far each model's letter mix is from the target's):")
    print("          " + "  ".join(f"pos{i + 1}" for i in range(pos_letters.shape[1])))
    for name in ["append", "bidir"]:
        tvs = []
        for i in range(pos_letters.shape[1]):
            tv = 0.5 * sum(abs(np.sum(probs[name][pos_letters[:, i] == L]) -
                               np.sum(t[pos_letters[:, i] == L])) for L in LETTERS)
            tvs.append(tv)
        print(f"{name:>8}  " + "  ".join(f"{v:4.3f}" for v in tvs))

    print()


if __name__ == "__main__":
    main()