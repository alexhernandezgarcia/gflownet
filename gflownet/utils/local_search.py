"""
Local search of the terminating states sampled by a GFlowNet.

Local search GFlowNet (LS-GFN) was proposed by Kim et al. (2024):

    .. _a link: https://arxiv.org/abs/2310.02710
"""

from typing import List, Tuple

import torch
from torchtyping import TensorType

from gflownet.utils.batch import Batch
from gflownet.utils.common import tbool, tfloat


class LocalSearch:
    """
    Revises the terminating states of a batch by undoing their last actions with the
    backward policy and sampling new ones with the forward policy.
    """

    def __init__(
        self,
        n_revisions: int = 7,
        n_backtrack: int = 3,
        filtering: str = "deterministic",
    ):
        """
        n_revisions is I in the paper and n_backtrack is K. The filtering criterion is
        deterministic (the reward improves) or stochastic (Metropolis-Hastings).
        """
        assert filtering in ["deterministic", "stochastic"]
        self.n_revisions = n_revisions
        self.n_backtrack = n_backtrack
        self.filtering = filtering

    def set_agent(self, agent):
        """Sets the GFlowNet agent whose samples are revised."""
        self.agent = agent
        self.device = agent.device
        self.float = agent.float

    def sample_batch(self, batch: Batch) -> Batch:
        """
        Revises the terminating states n_revisions times and returns the trajectories
        of all the revisions, accepted or not.
        """
        states = batch.get_terminating_states(sort_by="trajectory")
        logrewards = batch.get_terminating_rewards(sort_by="trajectory", log=True)
        batch_local_search = Batch(
            env=self.agent.env,
            proxy=self.agent.proxy,
            device=self.device,
            float_type=self.float,
        )
        for _ in range(self.n_revisions):
            batch_revisions, delta_logprobs = self._revise(states)
            states_new = batch_revisions.get_terminating_states(sort_by="trajectory")
            logrewards_new = batch_revisions.get_terminating_rewards(
                sort_by="trajectory", log=True
            )
            # Accepted revisions are the starting point of the next revision
            accepted = self._filter(logrewards_new - logrewards, delta_logprobs)
            states = [
                state_new if accept else state
                for state, state_new, accept in zip(states, states_new, accepted)
            ]
            logrewards = torch.where(accepted, logrewards_new, logrewards)
            batch_local_search.merge(batch_revisions)
        return batch_local_search

    def _revise(self, states: List) -> Tuple[Batch, TensorType["n_states"]]:
        """
        Backtracks n_backtrack actions and reconstructs the trajectories, returning
        them and the log ratio of the reverse revision, needed by the MH filtering.
        """
        actions_backward, logprobs_revision, logprobs_reverse = self._backtrack(states)
        batch = Batch(
            env=self.agent.env,
            proxy=self.agent.proxy,
            device=self.device,
            float_type=self.float,
            collect_forwards_masks=True,
            collect_backwards_masks=self.agent.collect_backwards_masks,
        )
        envs = [
            env.reset(idx)
            for idx, env in enumerate(self.agent.get_env_instances(len(states)))
        ]
        # Replay the actions that are not undone, up to the backtracked states
        actions_prefix = [
            actions[self.n_backtrack + 1 :][::-1] for actions in actions_backward
        ]
        while any(actions_prefix):
            envs_prefix = [env for env, actions in zip(envs, actions_prefix) if actions]
            actions = [actions.pop(0) for actions in actions_prefix if actions]
            logprobs = self._logprobs(envs_prefix, actions, backward=False)
            envs_prefix, actions, valids = self.agent.step(envs_prefix, actions)
            batch.add_to_batch(
                envs_prefix, actions, logprobs, [None] * len(actions), valids
            )
        # Reconstruct the trajectories from the backtracked states
        while envs:
            actions, logprobs, _ = self.agent.sample_actions(envs, batch)
            envs, actions, valids = self.agent.step(envs, actions)
            batch.add_to_batch(envs, actions, logprobs, [None] * len(actions), valids)
            if self.filtering == "stochastic":
                indices = [env.id for env in envs]
                logprobs_revision[indices] += logprobs.detach()
                logprobs_reverse[indices] += self._logprobs(
                    envs, actions, backward=True
                ).detach()
            envs = [env for env in envs if not env.done]
        return batch, logprobs_reverse - logprobs_revision

    @torch.no_grad()
    def _backtrack(self, states: List) -> Tuple[List, TensorType, TensorType]:
        """
        Samples a backward trajectory from each terminating state, returning its
        actions and, for the MH filtering, the logprobs of the undone transitions.
        """
        envs = [
            env.reset(idx).set_state(state, done=True)
            for idx, (env, state) in enumerate(
                zip(self.agent.get_env_instances(len(states)), states)
            )
        ]
        actions_backward = [[] for _ in states]
        logprobs_revision = torch.zeros(
            len(states), device=self.device, dtype=self.float
        )
        logprobs_reverse = torch.zeros(
            len(states), device=self.device, dtype=self.float
        )
        step = 0
        while envs:
            actions, logprobs, _ = self.agent.sample_actions(envs, backward=True)
            envs, actions, valids = self.agent.step(envs, actions, backward=True)
            indices = [env.id for env in envs]
            for index, action in zip(indices, actions):
                actions_backward[index].append(action)
            # The first transitions, including the EOS, are the ones undone
            if step <= self.n_backtrack and self.filtering == "stochastic":
                logprobs_revision[indices] += logprobs
                logprobs_reverse[indices] += self._logprobs(
                    envs, actions, backward=False
                )
            envs = [env for env in envs if not env.equal(env.state, env.source)]
            step += 1
        return actions_backward, logprobs_revision, logprobs_reverse

    def _logprobs(
        self, envs: List, actions: List[Tuple], backward: bool
    ) -> TensorType["n_states"]:
        """Log probabilities of the actions, according to the chosen policy."""
        states = [env.state for env in envs]
        policy = self.agent.backward_policy if backward else self.agent.forward_policy
        policy_outputs = policy(
            tfloat(
                self.agent.env.states2policy(states),
                device=self.device,
                float_type=self.float,
            )
        )
        return self.agent.env.get_logprobs(
            policy_outputs=policy_outputs,
            actions=actions,
            mask=tbool(
                [env.get_mask(backward=backward) for env in envs], device=self.device
            ),
            states_from=states,
            is_backward=backward,
        )

    def _filter(
        self,
        delta_logrewards: TensorType["n_states"],
        delta_logprobs: TensorType["n_states"],
    ) -> TensorType["n_states"]:
        """Accepts the revisions that improve the reward, or with the MH probability."""
        if self.filtering == "deterministic":
            return delta_logrewards > 0.0
        return torch.bernoulli(torch.sigmoid(delta_logrewards + delta_logprobs)).bool()
