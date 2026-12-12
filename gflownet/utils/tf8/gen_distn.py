"""
Expected reward of every TF Bind 8 state.

A "state" is a partial DNA sequence of length 1 to 8 (e.g. "TATC"). In the bidirectional
environment, letters can be added on either side, so a state can end up anywhere inside the
final 8-letter sequence. For example, "TATC" can grow into "TATCxxxx", "xTATCxxx", ...,
"xxxxTATC", where each x is any of A, C, G, T.

For every state s, this script looks at all the full sequences x that s can grow into and
summarises their scores. The most important output is

    E[R | s] = average of R(x) over every full sequence x that s can grow into,
    with R(x) = exp(beta * score(x)),  beta = 20 as in tf8.yaml

which the oracle backward policy uses (column log_mean_reward = log E[R | s]).

Usage, from the gflownet folder (no arguments needed):
    python tf8_scripts\\state_reward_distributions.py

Input:  any CSV with the columns  string,score  for all 65,536 sequences
        (e.g. a distribution_*.csv written at the end of training)
Output: state_reward_distributions.csv next to this script (87,380 rows, one per state)
        and state_reward_distributions_bins.csv (the histogram bin edges)
"""

import os

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------ settings
HERE = os.path.dirname(os.path.abspath(__file__))
SCORES_CSV = r"C:\GFlowNets_Project\gflownet\myresults\distribution_bidir.csv"
OUTPUT_CSV = os.path.join(HERE, "state_reward_distributions.csv")
BETA = 20.0       # reward R(x) = exp(BETA * score(x)); must match tf8.yaml
N_BINS = 20       # number of histogram bins for the score distribution of each state

LETTERS = "ACGT"
SEQ_LEN = 8
N_SEQS = 4 ** SEQ_LEN  # 65,536 full sequences


# --------------------------------------------------------------- sequences <-> numbers
# Each sequence is stored as a number in base 4 (A=0, C=1, G=2, T=3), e.g. "CG" = 1*4 + 2 = 6.
# This lets us cut every full sequence into its substrings with fast array operations.
def to_number(seq):
    number = 0
    for letter in seq:
        number = number * 4 + LETTERS.index(letter)
    return number


def to_string(number, length):
    letters = []
    for _ in range(length):
        letters.append(LETTERS[number % 4])
        number //= 4
    return "".join(reversed(letters))


def substring_at(full_seqs, start, length):
    """The substring of `length` letters starting at position `start`, for every full sequence."""
    letters_after = SEQ_LEN - start - length
    return (full_seqs >> (2 * letters_after)) % (4 ** length)


# ---------------------------------------------------------------------- per-length work
def summarise_states_of_length(length, score, bin_edges, top1_cutoff):
    """One row per state of this length, summarising the scores of all its completions."""
    all_seqs = np.arange(N_SEQS)
    n_positions = SEQ_LEN - length + 1  # where the state can sit inside the full sequence

    # 1. List every (state, completion score) pair: for each position, cut every full
    #    sequence at that position. A completion is counted once per position it fits in.
    state_of_pair = np.concatenate([substring_at(all_seqs, p, length) for p in range(n_positions)])
    score_of_pair = np.tile(score, n_positions)

    # 2. Group the pairs by state (and sort the scores inside each group, for the quantiles).
    order = np.lexsort((score_of_pair, state_of_pair))
    state_of_pair, score_of_pair = state_of_pair[order], score_of_pair[order]
    all_states = np.arange(4 ** length)
    first = np.searchsorted(state_of_pair, all_states)                # first pair of each state
    last = np.searchsorted(state_of_pair, all_states, side="right")   # one past its last pair
    n = last - first                                                  # completions per state

    def per_state_mean(values):
        return np.add.reduceat(values, first) / n

    def quantile(fraction):
        return score_of_pair[np.minimum(first + np.floor(fraction * (n - 1)).astype(int), last - 1)]

    # 3. Score statistics for each state
    mean = per_state_mean(score_of_pair)
    std = np.sqrt(np.maximum(per_state_mean(score_of_pair ** 2) - mean ** 2, 0))
    frac_top1 = per_state_mean((score_of_pair >= top1_cutoff).astype(float))

    # 4. log E[R | s] with R = exp(BETA * score). Subtracting the max score before exp()
    #    avoids overflow; it is added back afterwards.
    m = score.max()
    log_mean_reward = np.log(per_state_mean(np.exp(BETA * (score_of_pair - m)))) + BETA * m

    # 5. Histogram of completion scores for each state
    pair_bin = np.clip(np.digitize(score_of_pair, bin_edges) - 1, 0, N_BINS - 1)
    hist = np.zeros((4 ** length, N_BINS), dtype=int)
    np.add.at(hist, (state_of_pair, pair_bin), 1)

    table = pd.DataFrame({
        "state": [to_string(s, length) for s in all_states],
        "length": length,
        "n_completions": n,
        "mean_score": mean,
        "std_score": std,
        "min_score": score_of_pair[first],
        "max_score": score_of_pair[last - 1],
        "q10": quantile(0.1),
        "q50": quantile(0.5),
        "q90": quantile(0.9),
        "frac_top1pct": frac_top1,
        "log_mean_reward": log_mean_reward,
    })
    for b in range(N_BINS):
        table[f"h{b:02d}"] = hist[:, b]
    return table


# --------------------------------------------------------------------------------- main
def main():
    # Score of every full sequence, indexed by its base-4 number
    scores_df = pd.read_csv(SCORES_CSV)
    if len(scores_df) != N_SEQS:
        raise SystemExit(f"{SCORES_CSV} needs all {N_SEQS} sequences, found {len(scores_df)}")
    score = np.empty(N_SEQS)
    score[[to_number(s) for s in scores_df["string"]]] = scores_df["score"].to_numpy()

    bin_edges = np.linspace(score.min(), score.max(), N_BINS + 1)
    top1_cutoff = np.quantile(score, 0.99)

    tables = []
    for length in range(1, SEQ_LEN + 1):
        table = summarise_states_of_length(length, score, bin_edges, top1_cutoff)
        tables.append(table)
        print(f"length {length}: {len(table):>6} states, "
              f"{table.n_completions.min()} completions each")

    result = pd.concat(tables, ignore_index=True)
    result.to_csv(OUTPUT_CSV, index=False, float_format="%.5f")
    bins_csv = OUTPUT_CSV.replace(".csv", "_bins.csv")
    pd.DataFrame({"bin": range(N_BINS), "lo": bin_edges[:-1], "hi": bin_edges[1:]}).to_csv(
        bins_csv, index=False, float_format="%.5f")
    print(f"\nwrote {OUTPUT_CSV} ({len(result)} states) and {os.path.basename(bins_csv)}")


if __name__ == "__main__":
    main()