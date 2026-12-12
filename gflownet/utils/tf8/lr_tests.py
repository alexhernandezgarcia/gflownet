"""
Left vs right analysis for a bidirectional sequence GFlowNet.

Terminology (matches BidirectionalSequence / TF8Sequence actions):
    (1, token) = RIGHT -> token added on the right end (append)
    (0, token) = LEFT  -> token added on the left end (prepend)
    (-1, -1)   = EOS
In append-only mode (env.bidirectional False, i.e. right_only) only right actions exist.

Two analyses:
1. exact_build_orders(): for a given sequence x, computes p(x) EXACTLY by summing
   over every build order, using dynamic programming over its substrings. It also
   splits p(x) into:
     - pure left-to-right    (every token appended on the right)
     - pure right-to-left  (last token first, then every token added on the left)
     - mixed orders        (everything else)
   and reports the expected number of left (front) additions when x is built.

2. side_usage_by_step(): samples trajectories from the forward policy and reports,
   at each step t, the average probability the policy puts on adding to the left
   vs the right, and how often each side was actually chosen.

Both only need `env` and `logits_fn`, a function that maps a list of states to the
forward policy's raw outputs (logits), shape (n_states, n_actions).
"""

import math
from collections import defaultdict

import torch

# Sides in BidirectionalSequence actions, which are (side, token)
RIGHT = 1
LEFT = 0


def _right(token):
    """Action that adds `token` on the right end."""
    return (RIGHT, token)


def _left(token):
    """Action that adds `token` on the left end."""
    return (LEFT, token)


# ----------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------
def _masked_log_probs(env, logits_fn, states):
    """Log forward-policy probabilities over actions for a batch of states."""
    with torch.no_grad():
        logits = logits_fn(states).detach().float().clone()
    masks = torch.tensor(
        [env.get_mask_invalid_actions_forward(s, False) for s in states],
        dtype=torch.bool,
        device=logits.device,
    )
    logits[masks] = -torch.inf
    return torch.log_softmax(logits, dim=1).cpu()


def _state_from_tokens(env, tokens):
    """Left-aligned, padded state tensor from a list of token indices."""
    return torch.tensor(env._pad(list(tokens)), dtype=torch.long, device=env.device)


def _logsumexp(values):
    values = [v for v in values if v != -math.inf]
    if not values:
        return -math.inf
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


# ----------------------------------------------------------------------------------
# 1. Exact build-order decomposition of p(x)
# ----------------------------------------------------------------------------------
def exact_build_orders(env, logits_fn, x):
    """
    Exact p(x) and its split by build order, for one complete sequence x.

    Parameters
    ----------
    env : TF8Sequence (BidirectionalSequence) with bidirectional=True
    logits_fn : callable, list of states -> logits (n_states, n_actions)
    x : list of token indices (e.g. [4, 1, 3, 2, ...]) or a state tensor

    Returns
    -------
    dict with log p(x) and the fractions of p(x) coming from pure left-to-right,
    pure right-to-left and mixed build orders, plus the expected number of tokens
    added on the left.
    """
    assert env.bidirectional, "Use an env created with bidirectional=True"
    if torch.is_tensor(x):
        x = env._unpad(x.tolist())
    x = list(x)
    n = len(x)

    # All contiguous substrings x[i:j] (j exclusive), plus the empty source state
    spans = [(i, j) for length in range(1, n + 1) for i in range(n - length + 1)
             for j in [i + length]]
    states = [env.source.clone()] + [_state_from_tokens(env, x[i:j]) for i, j in spans]
    logp = _masked_log_probs(env, logits_fn, states)
    row = {(0, 0): 0}  # empty state (any (i, i)) uses row 0
    for k, span in enumerate(spans, start=1):
        row[span] = k

    def lp(span, action):
        r = row[(0, 0)] if span[0] == span[1] else row[span]
        return logp[r, env.action_space.index(action)].item()

    # Dynamic programming over substrings.
    # F[(i, j)]    = log prob of reaching substring x[i:j] (summed over all orders)
    # L[(i, j)]    = expected number of LEFT additions so far, given we reached x[i:j]
    F, L = {}, {}
    for i in range(n):  # first token: always added on the right from empty
        F[(i, i + 1)] = lp((0, 0), _right(x[i]))
        L[(i, i + 1)] = 0.0
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length
            # came from x[i:j-1] by adding x[j-1] on the RIGHT
            a = F[(i, j - 1)] + lp((i, j - 1), _right(x[j - 1]))
            # came from x[i+1:j] by adding x[i] on the LEFT
            b = F[(i + 1, j)] + lp((i + 1, j), _left(x[i]))
            F[(i, j)] = _logsumexp([a, b])
            if F[(i, j)] == -math.inf:
                L[(i, j)] = 0.0
            else:
                wa = math.exp(a - F[(i, j)]) if a != -math.inf else 0.0
                wb = math.exp(b - F[(i, j)]) if b != -math.inf else 0.0
                L[(i, j)] = wa * L[(i, j - 1)] + wb * (L[(i + 1, j)] + 1)

    log_eos = lp((0, n), env.eos)
    log_p = F[(0, n)] + log_eos

    # Pure left-to-right: x[0], then append x[1], ..., x[n-1] on the right
    log_l2r = lp((0, 0), _right(x[0]))
    for j in range(1, n):
        log_l2r += lp((0, j), _right(x[j]))
    log_l2r += log_eos

    # Pure right-to-left: x[n-1], then add x[n-2], ..., x[0] on the left
    log_r2l = lp((0, 0), _right(x[n - 1]))
    for i in range(n - 2, -1, -1):
        log_r2l += lp((i + 1, n), _left(x[i]))
    log_r2l += log_eos

    frac_l2r = math.exp(log_l2r - log_p) if log_p != -math.inf else float("nan")
    frac_r2l = math.exp(log_r2l - log_p) if log_p != -math.inf else float("nan")
    return {
        "sequence": env.state2readable(_state_from_tokens(env, x)),
        "log_p": log_p,
        "frac_left_to_right": frac_l2r,
        "frac_right_to_left": frac_r2l,
        "frac_mixed": 1.0 - frac_l2r - frac_r2l,
        "expected_left_additions": L[(0, n)],
        "n_build_orders": 2 ** (n - 1),
    }


# ----------------------------------------------------------------------------------
# 1b. Parent split: did x[i:j] come from x[i:j-1] (added on the right) or from
#     x[i+1:j] (added on the left)?
# ----------------------------------------------------------------------------------
def parent_split(env, logits_fn, x, backward_logits_fn=None, min_length=2):
    """
    For every substring s = x[i:j] of x (length >= min_length), the probability that
    the forward policy reached s from each of its two parents:

        P(right) = P(x[i:j-1] -> s, adding x[j-1] on the RIGHT | reached s)
        P(left)  = P(x[i+1:j] -> s, adding x[i]   on the LEFT  | reached s)

    computed exactly as  F(parent) * PF(s | parent) / F(s),  where F is the total
    forward probability of reaching a state. Example, for s = "A B":
        P(right) = P(A -> AB),  P(left) = P(B -> AB).

    If backward_logits_fn is given (the backward policy's outputs, same format as
    logits_fn), also reports the learned backward policy's split PB(parent | s).
    With trajectory balance fully trained, the two splits should agree.
    """
    assert env.bidirectional, "Use an env created with bidirectional=True"
    if torch.is_tensor(x):
        x = env._unpad(x.tolist())
    x = list(x)
    n = len(x)

    spans = [(i, i + length) for length in range(1, n + 1) for i in range(n - length + 1)]
    states = [env.source.clone()] + [_state_from_tokens(env, x[i:j]) for i, j in spans]
    logp = _masked_log_probs(env, logits_fn, states)
    row = {span: k for k, span in enumerate(spans, start=1)}

    def lp(span, action):
        r = 0 if span[0] == span[1] else row[span]
        return logp[r, env.action_space.index(action)].item()

    pb = None
    if backward_logits_fn is not None:
        with torch.no_grad():
            b_logits = backward_logits_fn(states).detach().float().clone()
        b_masks = torch.tensor(
            [env.get_mask_invalid_actions_backward(s, False) for s in states],
            dtype=torch.bool,
            device=b_logits.device,
        )
        b_logits[b_masks] = -torch.inf
        pb = torch.softmax(b_logits, dim=1).cpu()

    F = {(i, i + 1): lp((0, 0), _right(x[i])) for i in range(n)}
    rows = []
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length
            a = F[(i, j - 1)] + lp((i, j - 1), _right(x[j - 1]))  # from the right
            b = F[(i + 1, j)] + lp((i + 1, j), _left(x[i]))  # from the left
            F[(i, j)] = _logsumexp([a, b])
            if length < min_length:
                continue
            p_right = math.exp(a - F[(i, j)]) if F[(i, j)] != -math.inf else float("nan")
            entry = {
                "state": env.state2readable(_state_from_tokens(env, x[i:j])),
                "parent_right": env.state2readable(_state_from_tokens(env, x[i : j - 1])),
                "parent_left": env.state2readable(_state_from_tokens(env, x[i + 1 : j])),
                "P(right)": p_right,
                "P(left)": 1.0 - p_right,
            }
            if pb is not None:
                r = row[(i, j)]
                entry["PB(right)"] = pb[r, env.action_space.index(_right(x[j - 1]))].item()
                entry["PB(left)"] = pb[r, env.action_space.index(_left(x[i]))].item()
            rows.append(entry)
    return rows


def print_parent_split(env, logits_fn, x, backward_logits_fn=None, min_length=2):
    """Print parent_split() as a table."""
    rows = parent_split(env, logits_fn, x, backward_logits_fn, min_length)
    has_pb = backward_logits_fn is not None
    header = f"{'state':<17} {'from (right add)':<17} {'from (left add)':<17} {'P(right)':>8} {'P(left)':>8}"
    if has_pb:
        header += f" {'PB(right)':>9} {'PB(left)':>9}"
    print(header)
    for r in rows:
        line = (f"{r['state']:<17} {r['parent_right']:<17} {r['parent_left']:<17} "
                f"{r['P(right)']:>8.3f} {r['P(left)']:>8.3f}")
        if has_pb:
            line += f" {r['PB(right)']:>9.3f} {r['PB(left)']:>9.3f}"
        print(line)
    return rows


# ----------------------------------------------------------------------------------
# 1c. Probability of reaching a string from s0, and its right-append-only part
# ----------------------------------------------------------------------------------
def letters_to_tokens(env, s):
    """'GAT' or 'G A T' -> [4, 1, 3] using the env's token numbering."""
    letters = s.split() if " " in s else list(s)
    return [env.token2idx[env.dtype(c)] for c in letters]


def reach_probability(env, logits_fn, x):
    """
    Probability that the forward policy, starting from the empty state s0, passes
    through the state x (a string of any length up to max_length).

    Works for both modes:
      - bidirectional=False: one route only (right appends), so
            P_reach = PF(x1 | s0) * PF(x2 | x1) * ... (exact)
      - bidirectional=True: summed exactly over every route, plus:
            P_via_right / P_via_left: P(last step was x[:-1] -> x by a right append)
                                      vs P(x[1:] -> x by a left add), as fractions
            P_right_only: probability of the single route that only uses right
                          appends (x1, then x2 on the right, ...)

    With min_length = max_length, every trajectory passes through exactly one
    state of each length, so P_reach over all strings of one length sums to 1.
    """
    if torch.is_tensor(x):
        x = env._unpad(x.tolist())
    x = list(x)
    n = len(x)
    readable = env.state2readable(_state_from_tokens(env, x))

    if not env.bidirectional:
        states = [_state_from_tokens(env, x[:j]) for j in range(n)]
        logp = _masked_log_probs(env, logits_fn, states)
        log_reach = sum(
            logp[j, env.action_space.index(_right(x[j]))].item() for j in range(n)
        )
        return {"string": readable, "length": n, "P_reach": math.exp(log_reach),
                "log_P_reach": log_reach}

    spans = [(i, i + length) for length in range(1, n + 1) for i in range(n - length + 1)]
    states = [env.source.clone()] + [_state_from_tokens(env, x[i:j]) for i, j in spans]
    logp = _masked_log_probs(env, logits_fn, states)
    row = {span: k for k, span in enumerate(spans, start=1)}

    def lp(span, action):
        r = 0 if span[0] == span[1] else row[span]
        return logp[r, env.action_space.index(action)].item()

    F = {(i, i + 1): lp((0, 0), _right(x[i])) for i in range(n)}
    a = b = -math.inf
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length
            a = F[(i, j - 1)] + lp((i, j - 1), _right(x[j - 1]))  # right append
            b = F[(i + 1, j)] + lp((i + 1, j), _left(x[i]))  # left add
            F[(i, j)] = _logsumexp([a, b])
    log_reach = F[(0, n)]

    log_right_only = lp((0, 0), _right(x[0]))
    for j in range(1, n):
        log_right_only += lp((0, j), _right(x[j]))

    if n == 1:  # a single letter has only one parent (s0), via a right append
        via_right = 1.0
    else:
        via_right = math.exp(a - log_reach) if log_reach != -math.inf else float("nan")
    return {
        "string": readable,
        "length": n,
        "P_reach": math.exp(log_reach),
        "log_P_reach": log_reach,
        "P_via_right": via_right,
        "P_via_left": 1.0 - via_right,
        "P_right_only": math.exp(log_right_only),
        "frac_right_only": math.exp(log_right_only - log_reach)
        if log_reach != -math.inf else float("nan"),
    }


def reach_table(env, logits_fn, strings, csv_path=None):
    """
    reach_probability() for many strings. `strings` can be letter strings ('GAT')
    or token lists. Optionally writes a CSV, which is how to compare two separately
    trained models: run this once in each run with the same strings, then merge the
    two CSVs on the 'string' column (see merge_reach_tables).
    """
    rows = []
    for s in strings:
        x = letters_to_tokens(env, s) if isinstance(s, str) else s
        rows.append(reach_probability(env, logits_fn, x))
    if csv_path is not None:
        import csv

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def merge_reach_tables(bidir_csv, append_only_csv, out_csv):
    """
    Join the bidirectional and the append-only tables on 'string' and add
    ratio = P_reach(bidirectional) / P_reach(append-only model).
    """
    import csv

    def load(path):
        with open(path, encoding="utf-8-sig") as fh:
            return {r["string"]: r for r in csv.DictReader(fh)}

    bi, ao = load(bidir_csv), load(append_only_csv)
    rows = []
    for s, r in bi.items():
        if s not in ao:
            continue
        p_bi, p_ao = float(r["P_reach"]), float(ao[s]["P_reach"])
        rows.append({
            "string": s,
            "length": r["length"],
            "P_reach_bidir": p_bi,
            "P_via_right": r["P_via_right"],
            "P_via_left": r["P_via_left"],
            "P_right_only_in_bidir": r["P_right_only"],
            "frac_right_only_in_bidir": r["frac_right_only"],
            "P_reach_append_only_model": p_ao,
            "ratio_bidir_over_append_only": p_bi / p_ao if p_ao > 0 else float("inf"),
        })
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def all_strings(env, length):
    """Every string of a given length, as letter strings (4**length of them)."""
    import itertools

    return ["".join(str(t) for t in combo)
            for combo in itertools.product(env.tokens, repeat=length)]


# ----------------------------------------------------------------------------------
# 1d. Every trajectory from s0 to a string, with its probability
# ----------------------------------------------------------------------------------
def trajectories_to(env, logits_fn, x):
    """
    All trajectories from the empty state s0 to the string x, with the forward
    policy's probability of each one.

    Bidirectional env: 2**(n-1) trajectories (each letter after the first is added
    on the left or on the right). Append-only env: exactly one (left to right).

    Each row has:
        string        the target string
        trajectory    the states visited, e.g. "B → AB"
        actions       what was added, e.g. "B, A left"
        P             probability of this exact trajectory
        share         P / (sum of P over all trajectories to x)
        right_only    True for the trajectory that only appends on the right
    """
    if torch.is_tensor(x):
        x = env._unpad(x.tolist())
    x = list(x)
    n = len(x)
    letter = {i: str(env.idx2token[t]) for i, t in enumerate(x)}

    def name(i, j):
        return "".join(letter[k] for k in range(i, j))

    if env.bidirectional:
        spans = [(i, i + L) for L in range(1, n + 1) for i in range(n - L + 1)]
    else:
        spans = [(0, j) for j in range(1, n + 1)]
    states = [env.source.clone()] + [_state_from_tokens(env, x[i:j]) for i, j in spans]
    logp = _masked_log_probs(env, logits_fn, states)
    row = {span: k for k, span in enumerate(spans, start=1)}

    def lp(span, action):
        r = 0 if span[0] == span[1] else row[span]
        return logp[r, env.action_space.index(action)].item()

    paths = []

    def extend(i, j, logp_so_far, visited, actions):
        if j - i == n:
            paths.append((logp_so_far, visited, actions))
            return
        if j < n:  # add x[j] on the right
            a = _right(x[j])
            extend(i, j + 1, logp_so_far + lp((i, j), a),
                   visited + [name(i, j + 1)], actions + [f"{letter[j]} right"])
        if env.bidirectional and i > 0:  # add x[i-1] on the left
            extend(i - 1, j, logp_so_far + lp((i, j), _left(x[i - 1])),
                   visited + [name(i - 1, j)], actions + [f"{letter[i - 1]} left"])

    start_positions = range(n) if env.bidirectional else [0]
    for i in start_positions:
        extend(i, i + 1, lp((0, 0), _right(x[i])), [name(i, i + 1)], [letter[i]])

    total = sum(math.exp(p) for p, _, _ in paths)
    rows = []
    for p, visited, actions in sorted(paths, key=lambda t: -t[0]):
        rows.append({
            "string": name(0, n),
            "trajectory": "s0 → " + " → ".join(visited),
            "actions": ", ".join(actions),
            "P": math.exp(p),
            "share": math.exp(p) / total if total > 0 else float("nan"),
            "right_only": all(not a.endswith("left") for a in actions),
            # Side of each addition after the first letter: R = right, L = left
            "sides": "".join("L" if a.endswith("left") else "R" for a in actions[1:]),
        })
    return rows


def trajectory_report(env, logits_fn, strings, csv_path=None, max_rows=10):
    """
    Print (and optionally save) the trajectories to each string. Prints the
    max_rows most likely trajectories per string plus the right-append-only one;
    the CSV always has all of them.
    """
    all_rows = []
    for s in strings:
        x = letters_to_tokens(env, s) if isinstance(s, str) else s
        rows = trajectories_to(env, logits_fn, x)
        all_rows += rows
        total = sum(r["P"] for r in rows)
        print(f"\n{rows[0]['string']}   (P of reaching it = {total:.4g}, "
              f"{len(rows)} trajectories)")
        shown = rows[:max_rows] + [r for r in rows[max_rows:] if r["right_only"]]
        for r in shown:
            tag = "   <- right-append only" if r["right_only"] else ""
            print(f"  {r['P']:.3e}  ({r['share']*100:5.1f}%)  {r['sides']:<{len(r['string'])}}  "
                  f"{r['trajectory']}{tag}")
    if csv_path is not None:
        import csv

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    return all_rows


def tf8_trajectory_report(env, logits_fn, proxy, n_best=3, n_worst=3, csv_path=None,
                          max_rows=10):
    """
    Trajectory report for the n_best highest- and n_worst lowest-scoring TF8
    8-mers (true scores from the TFBind8Scorer table).

    For each sequence it prints the max_rows most likely trajectories from s0 plus
    the right-append-only one, and the CSV holds all of them (128 per 8-mer in the
    bidirectional model, 1 in the append-only model), with the sequence's true
    rank (1 = best) and score.
    """
    if env.max_length != 8:
        print(f"\nSkipping the TF8 trajectory report: it lists build orders of 8-letter "
              f"sequences, and these sequences are {env.max_length} long.")
        return []
    n_total = proxy.table.shape[0]
    ranks = list(range(n_best)) + list(range(n_total - n_worst, n_total))
    seqs = tf8_sequences_by_rank(proxy, ranks)
    scores = torch.sort(proxy.table, descending=True).values.cpu()

    all_rows = []
    for rank, x in zip(ranks, seqs):
        group = "best" if rank < n_best else "worst"
        rows = trajectories_to(env, logits_fn, x)
        total = sum(r["P"] for r in rows)
        if rank == ranks[0]:
            print("\nEach line: probability, share, sides (R = added on the right, "
                  "L = added on the left, one letter per step after the first), trajectory")
        print(f"\n[{group}] true rank {rank + 1} of {n_total}, score "
              f"{scores[rank].item():.3f}:  {rows[0]['string']}   "
              f"(P of generating it = {total:.3e}, {len(rows)} trajectories)")
        shown = rows[:max_rows] + [r for r in rows[max_rows:] if r["right_only"]]
        for r in shown:
            tag = "   <- right-append only" if r["right_only"] else ""
            print(f"  {r['P']:.3e}  ({r['share']*100:5.1f}%)  {r['sides']:<{len(r['string'])}}  "
                  f"{r['trajectory']}{tag}")
        for r in rows:
            all_rows.append({"group": group, "true_rank": rank + 1,
                             "score": scores[rank].item(), **r})
    if csv_path is not None:
        import csv

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved trajectory report to {csv_path}")
    return all_rows


# ----------------------------------------------------------------------------------
# 1f. Exact distribution metrics over ALL 4^8 sequences: KL, JSD, total variation
# ----------------------------------------------------------------------------------
MAX_EXACT_LENGTH = 12  # 4^12 = 16.7M sequences; beyond this the exact pass is too large


def exact_distribution_metrics(env, logits_fn, proxy, beta, batch_size=4096,
                               csv_path=None, best_orders_csv=None):
    """
    Compare the GFlowNet's sampling distribution p(x) with the target
    pi(x) = R(x) / Z over all 4^8 = 65,536 TF8 sequences, exactly (no sampling).

    Longer sequences (min_length = max_length = L > 8, with the proxy's motif_start
    set): only 8 positions (the motif) are scored, so the comparison is on the motif.
    p(motif) = sum of p(x) over all 4^(L-8) choices of the ignored letters, compared
    with the usual TF8 target pi(motif). The CSV then has one row per motif (65,536),
    in the same format as for L = 8. Exact for L up to MAX_EXACT_LENGTH.

    p(x) is computed with one dynamic-programming pass over every intermediate
    string (lengths 0..7, 21,845 states):
      append-only:    F(s) = F(s[:-1]) * PF(add last letter on the right)
      bidirectional:  F(s) = F(s[:-1]) * PF(right) + F(s[1:]) * PF(add first letter on the left)
    With min_length = max_length = 8 the stop action is forced, so p(x) = F(x).

    pi(x) uses the exponential reward R(x) = alpha * exp(beta * score(x)); alpha
    cancels out after normalising.

    Reports (all exact):
      KL(pi || p)   how much the model misses where the target puts probability
      KL(p || pi)   how much the model puts probability where the target does not
      JSD           symmetric version, between 0 and log(2)
      TV            total variation, 0.5 * sum |pi - p|, between 0 and 1
      Var(log R - log p) over all 65,536 sequences (same idea as the evaluator's)
    """
    import itertools

    import numpy as np

    n = env.max_length
    assert env.min_length == n, "Expects min_length = max_length"
    MOTIF = 8
    if n < MOTIF:
        raise ValueError(f"Sequences must be at least {MOTIF} long, got {n}.")
    if n > MAX_EXACT_LENGTH:
        print(f"\nSkipping exact distribution metrics: length {n} has 4^{n} sequences, "
              f"too many to enumerate (limit: length {MAX_EXACT_LENGTH}).")
        return None
    if n > MOTIF:
        motif_start = getattr(proxy, "motif_start", None)
        if motif_start is None:
            raise ValueError(f"Length {n} > 8: set proxy.motif_start (which 8 positions are scored).")
        motif_start = (n - MOTIF) // 2 if motif_start == "middle" else int(motif_start)
    else:
        motif_start = 0
    n_tok = env.n_tokens
    idx_eos = env.action_space.index(env.eos)

    right_idx = torch.tensor([env.action_space.index(_right(t)) for t in range(1, n_tok + 1)])
    left_idx = (torch.tensor([env.action_space.index(_left(t)) for t in range(1, n_tok + 1)])
                if env.bidirectional else None)

    def strings_of_length(L):
        # Row r is the string whose base-4 digits (token - 1), most significant
        # first, spell r. Shape (4^L, L), tokens in 1..4.
        if L == 0:
            return torch.zeros((1, 0), dtype=torch.long)
        r = torch.arange(n_tok ** L)
        powers = n_tok ** torch.arange(L - 1, -1, -1)
        return (r[:, None] // powers) % n_tok + 1

    def tokens_of_rows(rows, L):
        """Tokens (1..4) of the length-L strings with the given row numbers."""
        powers = n_tok ** torch.arange(L - 1, -1, -1)
        return (rows[:, None] // powers) % n_tok + 1

    def log_pf(L):
        """Masked log forward probabilities for every string of length L (in chunks,
        so long sequences don't need all states in memory at once)."""
        n_rows = n_tok ** L
        out = []
        for start in range(0, n_rows, batch_size):
            rows = torch.arange(start, min(start + batch_size, n_rows))
            seqs = tokens_of_rows(rows, L) if L > 0 else torch.zeros((len(rows), 0), dtype=torch.long)
            pad = torch.full((len(rows), n - L), env.pad_idx, dtype=torch.long)
            states = torch.cat([seqs, pad], dim=1).to(env.device)
            out.append(_masked_log_probs(env, logits_fn, list(states)))
        return torch.cat(out).double()

    # log F for the empty string, then every length up to n.
    # logV / back are the Viterbi twin of logF: instead of summing over the two
    # parents, keep the better one and remember which it was, so the single most
    # likely build order of every sequence can be reconstructed afterwards. This
    # rides along on the same forward passes, so it costs nothing extra.
    logF = torch.zeros(1, dtype=torch.float64)
    logV = torch.zeros(1, dtype=torch.float64)
    back = {}  # back[L][r] = True if the best order's last step added the FIRST letter on the LEFT
    for L in range(1, n + 1):
        lpf = log_pf(L - 1)                       # (4^(L-1), n_actions)
        r = torch.arange(n_tok ** L)              # row r = string whose base-4 digits spell r
        last_tok = r % n_tok + 1                  # last letter of each string
        first_tok = r // (n_tok ** (L - 1)) + 1   # first letter of each string
        # Right parent: drop the last letter -> index r // 4; action adds the last letter
        par_r = r // n_tok
        step_r = lpf[par_r, right_idx[last_tok - 1]]
        a = logF[par_r] + step_r
        a_v = logV[par_r] + step_r
        if env.bidirectional and L >= 2:
            # Left parent: drop the first letter -> index r % 4^(L-1); action adds the first letter
            par_l = r % (n_tok ** (L - 1))
            step_l = lpf[par_l, left_idx[first_tok - 1]]
            b = logF[par_l] + step_l
            b_v = logV[par_l] + step_l
            logF = torch.logaddexp(a, b)
            took_left = b_v > a_v
            logV = torch.where(took_left, b_v, a_v)
            back[L] = took_left
        else:
            logF = a
            logV = a_v
            back[L] = torch.zeros(n_tok ** L, dtype=torch.bool)
    log_v = logV.clone()
    # Stop action at full length: with min_length = max_length it is the only valid
    # action, so its log-probability is exactly 0 (not recomputed for 4^n states).
    log_p = logF

    # Longer sequences: add up p(x) over the ignored letters -> p(motif)
    if n > MOTIF:
        # The motif's row is the base-4 number formed by digits motif_start..+7
        r = torch.arange(n_tok ** n)
        motif_row = (r // (n_tok ** (n - motif_start - MOTIF))) % (n_tok ** MOTIF)
        log_p_motif = np.full(n_tok ** MOTIF, -np.inf)
        np.logaddexp.at(log_p_motif, motif_row.numpy(), log_p.numpy())
        log_p = torch.from_numpy(log_p_motif)
        del r, motif_row

    # Target distribution from the proxy table, in the same sequence order
    seqs8 = strings_of_length(MOTIF)
    t2b = proxy.token2base.cpu()
    pows = proxy.pows.cpu()
    table_idx = (t2b[seqs8] * pows).sum(dim=1)
    scores = proxy.table.detach().cpu().double()[table_idx]
    log_r = beta * scores
    log_pi = log_r - torch.logsumexp(log_r, dim=0)

    p, pi = log_p.exp().numpy(), log_pi.exp().numpy()
    lp, lpi = log_p.numpy(), log_pi.numpy()
    # KL and JSD are >= 0; max() only removes tiny negative rounding errors
    kl_pi_p = max(0.0, float(np.sum(pi * (lpi - lp))))
    kl_p_pi = max(0.0, float(np.sum(p * (lp - lpi))))
    m = 0.5 * (p + pi)
    lm = np.log(m)
    jsd = max(0.0, float(0.5 * np.sum(pi * (lpi - lm)) + 0.5 * np.sum(p * (lp - lm))))
    tv = float(0.5 * np.abs(pi - p).sum())
    diff = (log_r - log_p).numpy()

    mode = "bidirectional" if env.bidirectional else "append-only"
    what = (f"all {len(p):,} sequences" if n == MOTIF else
            f"all {len(p):,} motifs (positions {motif_start + 1}-{motif_start + MOTIF} "
            f"of length-{n} sequences, other letters summed out)")
    print(f"\n=== Exact distribution metrics over {what} ({mode}) ===")
    print(f"  sum of p(x)          = {p.sum():.6f}   (should be 1)")
    print(f"  KL(target || model)  = {kl_pi_p:.4f}   (0 = perfect; model misses target probability)")
    print(f"  KL(model || target)  = {kl_p_pi:.4f}   (0 = perfect; model puts probability where it shouldn't)")
    print(f"  JSD                  = {jsd:.4f}   (0 = perfect, max {np.log(2):.4f})")
    print(f"  Total variation      = {tv:.4f}   (0 = perfect, max 1)")
    print(f"  Var(log R - log p)   = {diff.var():.3f}   over all sequences")
    top = np.argsort(-pi)[:100]
    print(f"  Top-100 sequences: target gives them {pi[top].sum():.1%}, model gives them {p[top].sum():.1%}")

    if csv_path is not None:
        import csv

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["string", "score", "log_p_model", "log_p_target"])
            for k in range(len(p)):
                w.writerow(["".join(str(env.idx2token[int(t)]) for t in seqs8[k]),
                            float(scores[k]), float(lp[k]), float(lpi[k])])
        print(f"\nSaved per-sequence model and target log-probabilities to {csv_path}")

    # ---- the single most likely build order of every sequence ----------------
    # One row per sequence: the sides string (R = added on the right, L = on the
    # left, one letter per step after the first) and the letters in the order they
    # were added. Defaults to <csv_path>_best_orders.csv so no call site changes.
    if best_orders_csv is None and csv_path is not None:
        best_orders_csv = csv_path.replace(".csv", "") + "_best_orders.csv"
    if best_orders_csv is not None and n == MOTIF:
        import csv

        def letter(t):
            return str(env.idx2token[int(t)])

        with open(best_orders_csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["string", "score", "log_p_model", "log_p_best_traj",
                        "share_best", "sides", "actions"])
            for idx in range(n_tok ** n):
                row, L, steps = idx, n, []
                while L >= 2:
                    if bool(back[L][row]):  # last step added the first letter on the left
                        steps.append(("L", row // (n_tok ** (L - 1)) + 1))
                        row = row % (n_tok ** (L - 1))
                    else:                   # last step appended the last letter on the right
                        steps.append(("R", row % n_tok + 1))
                        row = row // n_tok
                    L -= 1
                steps.reverse()             # now in the order they were taken
                seed_tok = row + 1          # the letter placed first
                w.writerow([
                    "".join(letter(t) for t in seqs8[idx]),
                    float(scores[idx]),
                    float(lp[idx]),
                    float(log_v[idx]),
                    float(np.exp(log_v[idx].item() - lp[idx])),
                    "".join(s for s, _ in steps),
                    ", ".join([letter(seed_tok)]
                              + [f"{letter(t)} {'left' if s == 'L' else 'right'}"
                                 for s, t in steps]),
                ])
        print(f"Saved the best build order for {n_tok ** n:,} sequences to "
              f"{best_orders_csv}")
    elif best_orders_csv is not None:
        print(f"Skipping best build orders: they are written for length 8 only, "
              f"and these sequences are {n} long.")

    return {"kl_target_model": kl_pi_p, "kl_model_target": kl_p_pi, "jsd": jsd, "tv": tv,
            "var_diff": float(diff.var())}


# ----------------------------------------------------------------------------------
# 2. Left vs right usage at each step, from sampled trajectories
# ----------------------------------------------------------------------------------
def side_usage_by_step(env, logits_fn, n_trajectories=1000, seed=0):
    """
    Sample trajectories from the forward policy (no random actions, temperature 1)
    and report, per step, the mean probability put on left vs right additions and
    the fraction of times each side was chosen.

    Step 0 is the first token (always 'right', since left is masked from empty).
    """
    assert env.bidirectional, "Use an env created with bidirectional=True"
    generator = torch.Generator().manual_seed(seed)
    front_idx = [k for k, a in enumerate(env.action_space) if a != env.eos and a[0] == LEFT]
    back_idx = [k for k, a in enumerate(env.action_space) if a != env.eos and a[0] == RIGHT]
    eos_idx = env.action_space.index(env.eos)

    stats = defaultdict(lambda: {"p_left": 0.0, "p_right": 0.0, "p_eos": 0.0,
                                 "chose_left": 0, "chose_right": 0, "n": 0})
    envs = [env.copy().reset() for _ in range(n_trajectories)]
    step = 0
    while envs:
        states = [e.state.clone() for e in envs]
        probs = _masked_log_probs(env, logits_fn, states).exp()
        actions = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        s = stats[step]
        s["p_left"] += probs[:, front_idx].sum().item()
        s["p_right"] += probs[:, back_idx].sum().item()
        s["p_eos"] += probs[:, eos_idx].sum().item()
        s["n"] += len(envs)
        remaining = []
        for e, a in zip(envs, actions.tolist()):
            action = env.action_space[a]
            if a in front_idx:
                s["chose_left"] += 1
            elif a in back_idx:
                s["chose_right"] += 1
            e.step(action)
            if not e.done:
                remaining.append(e)
        envs = remaining
        step += 1

    rows = []
    for t in sorted(stats):
        s = stats[t]
        rows.append({
            "step": t,
            "mean_P(left)": s["p_left"] / s["n"],
            "mean_P(right)": s["p_right"] / s["n"],
            "mean_P(stop)": s["p_eos"] / s["n"],
            "chose_left": s["chose_left"] / s["n"],
            "chose_right": s["chose_right"] / s["n"],
        })
    return rows


# ----------------------------------------------------------------------------------
# TF8 helper: pick sequences by their true / proxy score
# ----------------------------------------------------------------------------------
def tf8_sequences_by_rank(proxy, ranks):
    """
    Token-index lists for the sequences at the given score ranks (0 = best), using
    the TFBind8Scorer lookup table. Works for both "exact" and "offline" modes
    (in offline mode the ranking is by the ridge proxy's prediction).
    """
    order = torch.argsort(proxy.table, descending=True).cpu()
    # proxy.token2base maps env token -> base index (A=0, C=1, G=2, T=3)
    base2token = {int(b): t for t, b in enumerate(proxy.token2base.tolist()) if t > 0}
    pows = proxy.pows.cpu()
    seqs = []
    for r in ranks:
        idx = int(order[r])
        digits = [(idx // int(p)) % 4 for p in pows]
        seqs.append([base2token[d] for d in digits])
    return seqs


# ----------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------
def report(env, logits_fn, sequences, n_trajectories=1000):
    """Print both analyses. `sequences` is a list of token-index lists or states."""
    print("\n=== Left vs right usage per step (sampled) ===")
    print(f"{'step':>4} {'P(left)':>8} {'P(right)':>9} {'P(stop)':>8} "
          f"{'chose L':>8} {'chose R':>8}")
    for r in side_usage_by_step(env, logits_fn, n_trajectories):
        print(f"{r['step']:>4} {r['mean_P(left)']:>8.3f} {r['mean_P(right)']:>9.3f} "
              f"{r['mean_P(stop)']:>8.3f} {r['chose_left']:>8.3f} {r['chose_right']:>8.3f}")

    print("\n=== Exact build-order split of p(x) ===")
    print(f"{'sequence':<17} {'log p(x)':>9} {'L->R':>7} {'R->L':>7} {'mixed':>7} "
          f"{'E[#left]':>9}")
    results = [exact_build_orders(env, logits_fn, x) for x in sequences]
    for r in results:
        print(f"{r['sequence']:<17} {r['log_p']:>9.3f} {r['frac_left_to_right']:>7.3f} "
              f"{r['frac_right_to_left']:>7.3f} {r['frac_mixed']:>7.3f} "
              f"{r['expected_left_additions']:>9.2f}")
    return results