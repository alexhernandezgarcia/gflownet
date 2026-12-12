"""
Shared training code for the TF Bind 8 experiments.

Each method has its own small script in tf8_scripts/ that only chooses settings and then
calls run() below:

    train_append_only.py       Append-only
    train_bidirectional.py     Bidirectional
    train_uniform_fixed.py     Uniform P_B - fixed
    train_oracle_fixed.py      Oracle P_B - fixed      (P_B = oracle, never changes)
    train_oracle_learned.py    Oracle P_B - learned    (P_B = oracle + learned residual)

The only method whose logic is written here is the oracle backward policy. The other
methods are options of the gflownet library that the scripts switch on in the config.

The oracle backward policy
--------------------------
A state s (a partial DNA sequence) has two parents:
    s_L = s without its first letter,   s_R = s without its last letter.
The oracle prefers the parent whose completions have the higher expected reward:

    P_B(s_L | s) = sigmoid( (log E[R | s_L] - log E[R | s_R]) / tau(s) )
    P_B(s_R | s) = 1 - P_B(s_L | s)

log E[R | s] is read from state_reward_distributions.csv. The temperature tau(s) is either
one value for every state, or state-dependent:

    tau(s) = tau_small * (tau_big / tau_small) ** (1 - q(s) ** power)

where q(s) is the percentile of E[R | s] among states of the same length (1 = best).
"""

import copy
import itertools
import os
import pickle
import random
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf, open_dict

from gflownet.utils.common import gflownet_from_config

LETTERS = "ACGT"
MAX_LEN = 8
CLIP = 1e-4  # keep oracle probabilities inside [CLIP, 1 - CLIP] so their logs are finite


# ======================================================================================
# 1. The oracle's probabilities, from the expected-reward table
# ======================================================================================
def make_temperature(settings, table):
    """Return a function tau(state) following the settings ("fixed" or "continuous")."""
    if settings["mode"] == "fixed":
        return lambda state: settings["tau"]

    # q(s): percentile of E[R | s] among states of the same length (0 = worst, 1 = best)
    percentile = dict(zip(table.state, table.groupby("length").log_mean_reward.rank(pct=True)))
    tau_small, tau_big, power = settings["tau_small"], settings["tau_big"], settings["power"]

    def tau(state):
        q = percentile[state] ** power
        return tau_small * (tau_big / tau_small) ** (1 - q)

    return tau


def make_oracle_probability(settings):
    """Return (p_remove_first, tau): the oracle's P_B(s_L | s) and the temperature it uses."""
    table = pd.read_csv(settings["lookup_csv"], usecols=["state", "length", "log_mean_reward"])
    log_expected_reward = dict(zip(table.state, table.log_mean_reward))
    tau = make_temperature(settings, table)

    def p_remove_first(state):
        without_first, without_last = state[1:], state[:-1]
        delta = log_expected_reward[without_first] - log_expected_reward[without_last]
        if delta == 0:
            return 0.5
        t = tau(state)
        if t == 0:  # zero temperature: always pick the better parent
            p = 1.0 if delta > 0 else 0.0
        else:
            p = 1.0 / (1.0 + np.exp(-delta / t))
        return float(np.clip(p, CLIP, 1 - CLIP))

    return p_remove_first, tau


# ======================================================================================
# 2. Translating between DNA strings and the environment's states and actions
# ======================================================================================
class StateHelper:
    """Small helpers to go from "GATAC" to environment states, and to find the actions
    that remove the first or the last letter of a state."""

    def __init__(self, gflownet):
        self.env = gflownet.env
        self.proxy = gflownet.proxy
        # Depending on the environment, readable states look like "GATAC" or "G A T A C"
        for fmt in (lambda s: s, " ".join):
            try:
                if self.to_string(self.env.readable2state(fmt("GATAC"))) == "GATAC":
                    self.format = fmt
                    break
            except Exception:
                pass
        else:
            sys.exit("[oracle] could not build states from strings via env.readable2state.")

    def to_state(self, string):
        return self.env.readable2state(self.format(string))

    def to_string(self, state):
        return self.proxy.states_to_strings(self.env.states2proxy([state]))[0]

    def remove_first_and_last_actions(self, string, state):
        """Indices (in the action space) of the backward actions that lead to
        string[1:] (first letter removed) and string[:-1] (last letter removed)."""
        remove_first = remove_last = None
        parents, actions = self.env.get_parents(copy.deepcopy(state), done=False)
        for parent, action in zip(parents, actions):
            index = self.env.action_space.index(tuple(action) if isinstance(action, list) else action)
            parent_string = self.to_string(parent)
            if parent_string == string[1:]:
                remove_first = index
            elif parent_string == string[:-1]:
                remove_last = index
        return remove_first, remove_last


# ======================================================================================
# 3. The oracle as a backward policy: a lookup table of logits for every state
# ======================================================================================
class OracleLogits:
    """Called like the policy network: takes a batch of states (in the policy's input
    format) and returns the oracle's backward logits for each of them. A state's logits
    are log P_B for its two backward actions and 0 for every other action."""

    def __init__(self, gflownet, helper, p_remove_first):
        env = gflownet.env
        self.n_actions = len(env.action_space)
        self.logits_of = {}  # policy-input bytes of a state -> its logits
        n_failed = 0

        for length in range(1, MAX_LEN + 1):
            strings = ["".join(letters) for letters in itertools.product(LETTERS, repeat=length)]
            states = [helper.to_state(s) for s in strings]
            policy_inputs = env.states2policy(states).detach().cpu().numpy()
            for string, state, policy_input in zip(strings, states, policy_inputs):
                logits = np.zeros(self.n_actions)  # all zeros = uniform
                # Length-1 states have one parent; states like "AAAA" have two identical ones
                if length >= 2 and string[1:] != string[:-1]:
                    first, last = helper.remove_first_and_last_actions(string, state)
                    if first is None or last is None:
                        n_failed += 1
                    else:
                        p = p_remove_first(string)
                        logits[first], logits[last] = np.log(p), np.log(1 - p)
                self.logits_of[policy_input.tobytes()] = logits

        if n_failed > 0.01 * len(self.logits_of):
            sys.exit(f"[oracle] could not find the remove-first/last actions for {n_failed} states.")
        self.warned = False

    def __call__(self, policy_inputs):
        rows = []
        for policy_input in policy_inputs.detach().cpu().numpy():
            logits = self.logits_of.get(policy_input.tobytes())
            if logits is None:  # should not happen for TF Bind 8
                if not self.warned:
                    print("[oracle] WARNING: state not in the oracle table, using uniform for it.")
                    self.warned = True
                logits = np.zeros(self.n_actions)
            rows.append(logits)
        return torch.as_tensor(np.stack(rows), dtype=policy_inputs.dtype, device=policy_inputs.device)


class OracleWithResidual(torch.nn.Module):
    """Oracle P_B - learned: backward logits = learned network + oracle logits.
    The network's last layer starts at zero, so at step 0 P_B is exactly the oracle and
    training learns a correction (the residual) on top of it."""

    def __init__(self, network, oracle_logits):
        super().__init__()
        self.network = network
        self.oracle_logits = oracle_logits

        last_layer = [m for m in network.modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            last_layer.weight.zero_()
            if last_layer.bias is not None:
                last_layer.bias.zero_()

    def forward(self, policy_inputs):
        learned = self.network(policy_inputs)
        return learned + self.oracle_logits(policy_inputs).to(learned.dtype)


def install_oracle_pb(gflownet, settings):
    """Replace the backward policy by the oracle (fixed), or by oracle + residual (learned)."""
    env = gflownet.env
    if not getattr(env, "bidirectional", False):
        sys.exit("[oracle] the oracle needs the bidirectional environment.")
    has_network = isinstance(getattr(gflownet.backward_policy, "model", None), torch.nn.Module)
    if settings["learned"] and not has_network:
        sys.exit("[oracle] Oracle P_B - learned needs a learned backward policy network.")
    if not settings["learned"] and has_network:
        sys.exit("[oracle] Oracle P_B - fixed needs policy.backward.type=uniform.")

    p_remove_first, tau = make_oracle_probability(settings)
    helper = StateHelper(gflownet)
    oracle_logits = OracleLogits(gflownet, helper, p_remove_first)

    if settings["learned"]:
        gflownet.backward_policy.model = OracleWithResidual(gflownet.backward_policy.model, oracle_logits)
    else:
        gflownet.backward_policy.model = oracle_logits

    check_oracle(gflownet, helper, p_remove_first, tau)
    kind = "oracle + learned residual" if settings["learned"] else "fixed oracle"
    print(f"[oracle] installed: {kind}, tau mode = {settings['mode']}, "
          f"{len(oracle_logits.logits_of)} states.\n")


def check_oracle(gflownet, helper, p_remove_first, tau):
    """At the start of training P_B must equal the oracle (for both oracle methods)."""
    env = gflownet.env
    for string in ["GATA", "TATC", "TGATACCT", "CCTGATAC", "CCGGCCGG"]:
        state = helper.to_state(string)
        logits = gflownet.backward_policy(env.states2policy([state]))[0].detach().cpu().double()
        invalid = torch.tensor(env.get_mask_invalid_actions_backward(state, done=False))
        probs = torch.softmax(logits.masked_fill(invalid, float("-inf")), dim=-1)
        first, _ = helper.remove_first_and_last_actions(string, state)
        expected, actual = p_remove_first(string), float(probs[first])
        print(f"[oracle] check {string:<9} tau={tau(string):<6.2f} "
              f"P_B(remove first): expected {expected:.3f}  policy {actual:.3f}")
        if abs(actual - expected) > 1e-3:
            sys.exit("[oracle] P_B does not return the oracle values: "
                     "the backward policy doesn't compute its output via `.model`.")


# ======================================================================================
# 4. After training: exact evaluation and samples
# ======================================================================================
def evaluate_tf8(gflownet, config, method):
    """Exact KL / correlations over all 65,536 sequences, and example trajectories.
    Writes distribution_<method>.csv and trajectories_<method>.csv."""
    from gflownet.utils.tf8.lr_tests import exact_distribution_metrics, tf8_trajectory_report

    env = gflownet.env
    forward = lambda states: gflownet.forward_policy(env.states2policy(states))
    tf8_trajectory_report(
        env, forward, gflownet.proxy, n_best=3, n_worst=3,
        csv_path=os.path.join(os.getcwd(), f"trajectories_{method}.csv"),
    )
    metrics = exact_distribution_metrics(
        env, forward, gflownet.proxy,
        beta=config.proxy.reward_function_kwargs.beta,
        csv_path=os.path.join(os.getcwd(), f"distribution_{method}.csv"),
    )
    print(f"KL(target || model) = {metrics['kl_target_model']:.4f}")


def save_samples(gflownet, n):
    """Sample n sequences from the trained GFlowNet and save them with their scores."""
    batch, _ = gflownet.sample_batch(n_forward=n, train=False)
    scores = gflownet.proxy(batch.get_terminating_states(proxy=True))
    sequences = batch.get_terminating_states()
    out = Path("./samples/")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "readable": [gflownet.env.state2readable(s) for s in sequences],
        "energies": scores.tolist(),
    }).to_csv(out / "gfn_samples.csv")
    with open(out / "gfn_samples.pkl", "wb") as f:
        pickle.dump({"x": sequences, "energy": scores}, f)


def set_seeds(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ======================================================================================
# 5. One training run
# ======================================================================================
def run(config, method, settings, oracle=None):
    """Apply the method's settings, build the GFlowNet, train it and evaluate it.

    method:   short name used in the run name and output files, e.g. "oracle_learned"
    settings: {"dotted.config.key": value} written into the Hydra config before building
    oracle:   None, or the oracle settings (only for the two oracle methods)
    """
    # 1. Write the method's settings into the config
    with open_dict(config):
        config.logger.logdir.path = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        for key, value in settings.items():
            OmegaConf.update(config, key, value, force_add=True)
        if config.logger.get("run_name") in (None, "TFBind8 exact TB"):
            config.logger.run_name = f"TF8 {method} seed{config.seed}"

    print(f"\n[{method}] working directory: {os.getcwd()}")
    for key in settings:
        print(f"[{method}] {key} = {OmegaConf.select(config, key)}")
    if oracle:
        print(f"[{method}] oracle: {oracle}")
    print()

    random.seed(None)  # fresh job names in Hydra multirun
    set_seeds(config.seed)

    # 2. Build the GFlowNet (environment, policies, loss) from the config
    gflownet = gflownet_from_config(config)

    # 3. Oracle methods only: replace the backward policy
    if oracle:
        install_oracle_pb(gflownet, oracle)

    # 4. Train, counting the GATA / TATC motifs in the sampled sequences along the way
    is_tf8 = hasattr(gflownet.proxy, "table")
    monitor = None
    if is_tf8:
        from gflownet.utils.tf8.motif_monitor import MotifMonitor

        monitor = MotifMonitor(gflownet, out_dir=os.getcwd(), name=method, plot_every=50)
    try:
        gflownet.train()
    finally:
        if monitor is not None:
            monitor.finish()  # save the final motif plot even if training stopped early

    # 5. Evaluate and save
    if is_tf8:
        evaluate_tf8(gflownet, config, method)
    if 0 < config.n_samples <= 1e5:
        save_samples(gflownet, config.n_samples)
    if gflownet.has_replay_reward and len(gflownet.buffers.replay_reward.replay) > 0:
        print("\nReplay buffer:")
        print(gflownet.buffers.replay_reward.replay)

    gflownet.logger.end()