"""
Oracle P_B - fixed: bidirectional; P_B is the oracle lookup table and never learns

Run from your gflownet folder, e.g.
    python tf8_scripts\train_oracle_fixed.py +experiments=tf8/tf8 seed=1

Output: distribution_oracle_fixed.csv, trajectories_oracle_fixed.csv and motif plots in the run folder.
"""

import os
import sys

import hydra

# this script is in gflownet/tf8_scripts/; train_tf8.py and the gflownet package are one folder up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_tf8 import run  # noqa: E402

STEPS = 2000     # training steps
EXPLORE = 0.1    # random action probability

# Oracle settings
LOOKUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_reward_distributions.csv")  # next to this script
MODE = "continuous"   # "continuous" = state-dependent tau(s);  "fixed" = one TAU for every state
TAU = 1.0             # only used when MODE = "fixed"
TAU_SMALL = 0.5       # tau at the best states (continuous)
TAU_BIG = 20.0        # tau at the worst states (continuous)
POWER = 10            # exponent on the percentile q(s)


@hydra.main(config_path="../config", config_name="train", version_base="1.1")
def main(config):
    run(config, method="oracle_fixed", settings={
        "env.bidirectional": True,
        "policy.backward.type": "uniform",
        "policy.backward.shared_weights": False,
        "gflownet.random_action_prob": EXPLORE,
        "gflownet.optimizer.n_train_steps": STEPS,
    }, oracle=dict(
        lookup_csv=LOOKUP, mode=MODE, tau=TAU,
        tau_small=TAU_SMALL, tau_big=TAU_BIG, power=POWER, learned=False,
    ))


if __name__ == "__main__":
    main()