"""
Append-only: only appends letters to the right (env.bidirectional=False)

Run from your gflownet folder, e.g.
    python tf8_scripts\train_append_only.py seed=1

Output: distribution_append_only.csv, trajectories_append_only.csv and motif plots in the run folder.
"""

import os
import sys

import hydra

# this script and train_tf8.py are in gflownet/tf8_scripts/; the gflownet package is one folder up
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_tf8 import run  # noqa: E402

# Always run the TF Bind 8 experiment, even if +experiments=tf8/tf8 is left out of the command
if not any(arg.startswith("+experiments=") for arg in sys.argv[1:]):
    sys.argv.append("+experiments=tf8/tf8")

STEPS = 2000     # training steps
EXPLORE = 0.1    # random action probability


@hydra.main(config_path="../config", config_name="train", version_base="1.1")
def main(config):
    run(config, method="append_only", settings={
        "env.bidirectional": False,
        "gflownet.random_action_prob": EXPLORE,
        "gflownet.optimizer.n_train_steps": STEPS,
    })


if __name__ == "__main__":
    main()