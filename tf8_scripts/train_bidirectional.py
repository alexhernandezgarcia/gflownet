"""
Bidirectional: letters added on either side; P_B is a learned network

Run from your gflownet folder, e.g.
    python tf8_scripts\train_bidirectional.py +experiments=tf8/tf8 seed=1

Output: distribution_bidirectional.csv, trajectories_bidirectional.csv and motif plots in the run folder.
"""

import hydra

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_tf8 import run  # noqa: E402

STEPS = 2000     # training steps
EXPLORE = 0.1    # random action probability


@hydra.main(config_path="../config", config_name="train", version_base="1.1")
def main(config):
    run(config, method="bidirectional", settings={
        "env.bidirectional": True,
        "gflownet.random_action_prob": EXPLORE,
        "gflownet.optimizer.n_train_steps": STEPS,
    })


if __name__ == "__main__":
    main()