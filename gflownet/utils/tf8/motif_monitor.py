"""
Live motif monitor for TF Bind 8 (SIX6) GFlowNet training.

At every training step, it looks at the full sequences the GFlowNet sampled in that step's
training batch and checks which of them contain each motif (by default GATA and TATC).
It keeps running totals over training, for each motif:
    - count:         how many sampled sequences contained the motif so far
    - total reward:  the sum of their SIX6 binding scores (from gflownet.proxy.table)


"""

import csv
import os
import warnings

import matplotlib

matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt

LETTERS = "ACGT"  # the proxy table is indexed with A=0, C=1, G=2, T=3
MOTIF_COLORS = {"GATA": "tab:blue", "TATC": "tab:orange"}


def table_index(seq):
    """Row of a sequence in the proxy's score table: the sequence read as a base-4 number."""
    index = 0
    for letter in seq:
        index = index * 4 + LETTERS.index(letter)
    return index


class MotifMonitor:
    def __init__(self, gflownet, motifs=("GATA", "TATC"), out_dir=".", name="run",
                 plot_every=50, seq_len=8):
        if not hasattr(gflownet.proxy, "table"):
            raise RuntimeError("MotifMonitor needs the TF8 proxy (gflownet.proxy.table).")
        self.gflownet = gflownet
        self.proxy = gflownet.proxy
        self.scores = gflownet.proxy.table.detach().cpu().double()  # SIX6 score of every sequence
        self.motifs = list(motifs)
        self.seq_len = seq_len
        self.plot_every = plot_every
        self.name = name

        # Running totals, and their value after every step (for the plot)
        self.step = 0
        self.count = {m: 0 for m in self.motifs}
        self.total_score = {m: 0.0 for m in self.motifs}
        self.steps = []
        self.count_history = {m: [] for m in self.motifs}
        self.score_history = {m: [] for m in self.motifs}

        # Output files: start the CSV with its header
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, f"motif_counts_{name}.csv")
        self.png_path = os.path.join(out_dir, f"motif_counts_{name}.png")
        header = (["step"] + [f"{m}_count" for m in self.motifs]
                  + [f"{m}_total_reward" for m in self.motifs])
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(header)

        # Hook into sampling: every call to gflownet.sample_batch now also counts motifs
        self.original_sample_batch = gflownet.sample_batch
        gflownet.sample_batch = self.sample_batch_and_count

    # --------------------------------------------------------------------- the hook
    def sample_batch_and_count(self, *args, **kwargs):
        result = self.original_sample_batch(*args, **kwargs)
        is_training_batch = kwargs.get("train", True)  # skip evaluation/test sampling
        if is_training_batch:
            batch = result[0] if isinstance(result, tuple) else result
            try:
                self.count_motifs(batch)
            except Exception as e:  # a counting problem must never stop training
                warnings.warn(f"[MotifMonitor] skipped step {self.step + 1}: {e}")
        return result

    # ----------------------------------------------------------------- one step
    def count_motifs(self, batch):
        # 1. Add this batch's sequences to the running totals
        finished = batch.get_terminating_states(proxy=True)
        if len(finished) > 0:
            for seq in self.proxy.states_to_strings(finished):
                if len(seq) != self.seq_len:  # not a full sequence
                    continue
                for motif in self.motifs:
                    if motif in seq:
                        self.count[motif] += 1
                        self.total_score[motif] += self.scores[table_index(seq)].item()

        # 2. Record the totals after this step
        self.step += 1
        self.steps.append(self.step)
        for m in self.motifs:
            self.count_history[m].append(self.count[m])
            self.score_history[m].append(self.total_score[m])

        # 3. Write them to the CSV, and redraw the plot every `plot_every` steps
        row = ([self.step] + [self.count[m] for m in self.motifs]
               + [round(self.total_score[m], 4) for m in self.motifs])
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        if self.step % self.plot_every == 0:
            self.plot()

    # ------------------------------------------------------------------- output
    def plot(self):
        if not self.steps:
            return
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
        for m in self.motifs:
            top.plot(self.steps, self.count_history[m], color=MOTIF_COLORS.get(m), label=m)
            bottom.plot(self.steps, self.score_history[m], color=MOTIF_COLORS.get(m), label=m)
        top.set_ylabel("Sequences with motif (cumulative)")
        top.set_title(f"Motif sequences during training ({self.name})")
        bottom.set_ylabel("Total reward of those sequences (cumulative)")
        bottom.set_xlabel("Training step")
        for ax in (top, bottom):
            ax.legend()
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.png_path, dpi=120)
        plt.close(fig)

    def finish(self):
        """Save the final plot and give gflownet its original sample_batch back."""
        self.plot()
        self.gflownet.sample_batch = self.original_sample_batch
        rounded = {m: round(s, 3) for m, s in self.total_score.items()}
        print(f"[MotifMonitor] {self.step} steps. Counts: {self.count}  Total rewards: {rounded}")
        print(f"[MotifMonitor] wrote {self.csv_path} and {self.png_path}")