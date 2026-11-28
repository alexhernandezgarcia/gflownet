from gflownet.envs.sequences.bidirectional import BidirectionalSequence
import torch.nn.functional as F
from gflownet.utils.common import tlong


class TF8Sequence(BidirectionalSequence):
    def __init__(self, bidirectional=False, right_only=False, left_only=False,
                 proxy_fmt="onehot-np", **kwargs):
        if not bidirectional and not left_only:
            right_only = True
        self.bidirectional = not (right_only or left_only)
        super().__init__(
                tokens=("A", "C", "T", "G"),
                right_only=right_only,
                left_only=left_only,
                pad_token="0",
                **kwargs
                )

    def states2proxy(self, states):
        states = tlong(states, device=self.device)
        return (
            F.one_hot(states, self.n_tokens + 1)
            .reshape(states.shape[0], -1)
            .to(self.float)
            .cpu()
            .numpy()
        )