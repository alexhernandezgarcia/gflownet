"""
Node of a decision tree that can split on numeric and categorical features.

A DecisionTreeNodeMixed is a Stack of three stages:

0. ``feature``: a Choice over all features.
1. ``threshold``: a Choice over ``n_thresholds`` discrete thresholds, as in
 `DecisionTreeNodeDiscreteChoice`. Only used if the chosen feature is
 numeric. Split: ``x[f] <= t``.
2. ``category``: a SubsetSequential that builds the left set ``L`` one category at
   a time, as in `DecisionTreeNodeCategoricalSequential`. Only used if
   the chosen feature is categorical. Split: ``x[f] in L``.

Only one of stages 1 and 2 is used by a node, the other one stays at its source:

- numeric feature:      stage 0 -> stage 1 -> done (the threshold EOS ends the node)
- categorical feature:  stage 0 -> stage 2 -> done (stage 1 is skipped and the category EOS ends the node)

States are those of the Stack, where ``"_active"`` is the current stage. A done
numeric node has ``"_active" == 1`` and a done categorical node has
``"_active" == 2``. The stage before stages 1 and 2 is always 0.

Consequence: the action that ends a node depends on its feature type (the
threshold EOS for a numeric feature, the subset STOP for a categorical one), so a
done numeric node does not end with ``self.eos`` (the Stack's EOS, that of the
last stage). The Tree does not rely on ``node_env.eos``: it uses
``node_env.done`` and the node's own masks and parents.

To do this, the Stack's stage bookkeeping is overridden: the steps (`step`,
`step_backwards`), the masks (`get_mask_invalid_actions_forward`,
`get_mask_invalid_actions_backward`, `get_valid_actions`), `get_parents` and the
dones (`_get_dones`, `_get_subdone`). Everything else (sampling, log-probs,
policy and proxy formats) is inherited from the Stack, which only relies on the
one-hot index of the relevant stage in the masks.

The categorical part (bitmasks, available categories, mirror rule, increasing
order) is inherited from `DecisionTreeNodeCategoricalSequential`.
"""

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import numpy.typing as npt

from gflownet.envs.choice import Choice
from gflownet.envs.composite.stack import Stack
from gflownet.envs.tree.categorical_node import DecisionTreeNodeCategoricalSequential
from gflownet.envs.tree.subset_sequential import SubsetSequential
from gflownet.utils.common import copy


class DecisionTreeNodeMixed(DecisionTreeNodeCategoricalSequential):

    # The Tree's all-categorical switch stays off: the split rule depends on the feature
    # see is_categorical_feature() and goes_left().
    is_categorical = False
    is_mixed = True

    def __init__(
        self,
        features: Sequence,
        categorical_features: Sequence = (),
        n_categories: Optional[Sequence] = None,
        n_thresholds: int = 9,
        cell_min: float = 0.0,
        cell_max: float = 1.0,
        **kwargs,
    ):
        """
        Parameters
        ----------
        features : any sequence
            The set of features.

        categorical_features : Sequence
            The categorical features, given by name (as in ``features``) or by
            0-based index. All other features are numeric.
            exemple :
            features = ["age", "color", "height", "city"]
            categorical_features = [1, 3] or ["color", "city"]

        n_categories : Sequence, optional
            Number of categories of each feature, in the same order as
            features. Feature ``f`` takes the integer codes
            ``0, ..., n_categories[f] - 1``. Entries of numeric features are
            ignored (they can be None). Required if there are categorical
            features.
            exemple, with the features above:
            n_categories = [None, 4, None, 3]

        n_thresholds : int
            Number of discrete thresholds for the numeric features, placed at
            the interior points of [cell_min, cell_max], as in
          `DecisionTreeNodeDiscreteChoice`.

        cell_min, cell_max : float
            Range of the (min-max scaled) numeric features.
        """

        self.features = features
        self.n_features = len(features)
        names = list(features)

        self.categorical_indices = sorted(
            {names.index(f) if f in names else int(f) for f in categorical_features}
        )  # get the index of the categorical features

        assert all(0 <= j < self.n_features for j in self.categorical_indices)

        if self.categorical_indices:
            assert (
                n_categories is not None and len(n_categories) == self.n_features
            ), "n_categories must have one entry per feature."  # If any feature is categorical, we want to make sure the caller pass n_categories,
            # None can be entered for numeric features
            missing = [
                features[j] for j in self.categorical_indices if n_categories[j] is None
            ]
            assert not missing, f"n_categories is missing for: {missing}"

        self.n_categories = [
            int(n_categories[j]) if j in self.categorical_indices else 0
            for j in range(self.n_features)
        ]  # this go through all features and set the number of categories for categorical features and 0 for numeric features

        assert all(self.n_categories[j] >= 1 for j in self.categorical_indices)
        self.max_categories = max(
            [self.n_categories[j] for j in self.categorical_indices] or [1]
        )
        assert self.max_categories <= self.MAX_CATEGORIES

        # thresholds (as in DecisionTreeNodeDiscreteChoice)
        assert n_thresholds >= 2, "n_thresholds must be >= 2."
        self.n_thresholds = n_thresholds
        self.cell_min = float(cell_min)
        self.cell_max = float(cell_max)
        step = (self.cell_max - self.cell_min) / (self.n_thresholds + 1)
        self._threshold_values = self.cell_min + step * np.arange(
            1, self.n_thresholds + 1
        )
        self._tb_lower: float = self.cell_min
        self._tb_upper: float = self.cell_max

        # the three stages
        self.stage_feature = 0
        self.stage_threshold = 1
        self.stage_category = 2
        self.feature = Choice(self.features, **kwargs)

        self.threshold = Choice(
            options=[f"{v:.6g}" for v in self._threshold_values], **kwargs
        )
        self.category = SubsetSequential(n_options=self.max_categories, **kwargs)
        self._available: List[Set[int]] = self._all_categories()

        # Skip DecisionTreeNodeCategoricalSequential.__init__ (two stages)
        Stack.__init__(
            self, subenvs=tuple([self.feature, self.threshold, self.category]), **kwargs
        )

    # Threshold sub-environment and values, as in the numeric node
    # (DecisionTreeNodeDiscreteChoice)
    @property
    def threshold_env(self) -> Choice:
        return self.subenvs[self.stage_threshold]

    @property
    def threshold_values(self) -> np.ndarray:
        return self._threshold_values

    @property
    def threshold_min(self) -> float:
        return self.cell_min

    @property
    def threshold_max(self) -> float:
        return self.cell_max

    # Feature types: new in the mixed node, they choose the path of a node
    # (threshold or subset) from its feature
    def is_categorical_feature(self, feature_idx: int) -> bool:
        """True if the feature (1-based, as in the feature Choice) is categorical."""
        return (feature_idx - 1) in self.categorical_indices

    def _split_stage(self, feature_idx: int) -> int:
        """Stage that builds the split of a feature: 1 (threshold) or 2 (subset)."""
        if self.is_categorical_feature(feature_idx):
            return self.stage_category
        return self.stage_threshold

    def _terminal_eos(self, state: Dict) -> Tuple:
        """
        The action that ends a node: the EOS of its split stage. For a numeric
        node this is the threshold EOS, not the Stack's EOS (that of stage 2).
        """
        stage = self._split_stage(self.get_feature(state))
        idx_unique = self._get_unique_idx_of_subenv(stage)
        return self._pad_action(self.subenvs[stage].eos, idx_unique)

    # Dones: only stage 0 can be done before the node is done (stages 1 and 2
    # are each either in progress or skipped)

    def _get_dones(self, state: Optional[Dict] = None) -> List[int]:
        state = self._get_state(state)
        active = self._get_active_subenv(state)
        return [int(active > self.stage_feature), 0, 0]

    def _get_subdone(self, idx_subenv: int, state: Optional[Dict] = None) -> bool:
        return bool(self._get_dones(state)[idx_subenv])

    def _get_max_trajectory_length(self) -> int:
        return self.feature.max_traj_length + max(
            self.threshold.max_traj_length, self.category.max_traj_length
        )

    # Split values

    def get_threshold(self, state: Optional[Dict] = None):
        """
        Split value of the node: the threshold ``t`` (float) for a numeric
        feature, the bitmask of ``L`` (int) for a categorical one, or None if the
        split is not set yet.
        """
        state = self._get_state(state)
        feature_idx = self.get_feature(state)
        if feature_idx is None:
            return None
        if self.is_categorical_feature(feature_idx):
            return self.get_category(state)
        if self._get_active_subenv(state) < self.stage_threshold:
            return None
        threshold_state = self._get_substate(state, self.stage_threshold)
        if self.threshold_env.is_source(threshold_state):
            return None
        return float(self._threshold_values[threshold_state[0] - 1])

    def threshold_to_choice_idx(self, value: float) -> int:
        """1-based index of the discrete threshold nearest to ``value``."""
        return int(np.argmin(np.abs(self._threshold_values - value))) + 1

    def goes_left(
        self, values: npt.NDArray, split_value, feature_idx: int
    ) -> npt.NDArray:
        """
        Routing rule of a split on ``feature_idx`` (1-based): ``x in L`` for a
        categorical feature (``split_value`` is the bitmask of L), ``x <= t``
        otherwise.
        """
        if self.is_categorical_feature(feature_idx):
            return super().goes_left(values, split_value)
        return np.asarray(values) <= split_value

    def format_split(self, split_value, feature_idx: int) -> str:
        if self.is_categorical_feature(feature_idx):
            return super().format_split(split_value)
        return f"<= {float(split_value):.4g}"

    def can_split(self, available: List[Set[int]]) -> bool:
        """
        A node can split if there is a numeric feature, or a categorical feature
        with at least 2 available categories.
        """
        if len(self.categorical_indices) < self.n_features:
            return True
        return super().can_split(available)

    # Readable format, with the active stage first (the feature can be selected
    # while its EOS is not taken yet, i.e. still in stage 0):
    #   "Stage: 1; Feature: age; Threshold: 0.3000"
    #   "Stage: 2; Feature: color; Subset: 0,2"

    def state2readable(self, state: Optional[Dict] = None) -> str:
        state = self._get_state(state)
        stage = f"Stage: {self._get_active_subenv(state)}; "
        feature_idx = self.get_feature(state)
        if feature_idx is None:
            return stage + "Feature: <pending>; Split: <pending>"
        name = str(self.features[feature_idx - 1])
        value = self.get_threshold(state)
        if self.is_categorical_feature(feature_idx):
            subset = (
                ",".join(map(str, sorted(self.mask_to_set(value))))
                if value is not None
                else "<pending>"
            )
            return stage + f"Feature: {name}; Subset: {subset}"
        threshold = f"{value:.4f}" if value is not None else "<pending>"
        return stage + f"Feature: {name}; Threshold: {threshold}"

    def readable2state(self, readable: str) -> Dict:
        stage_part, feature_part, split_part = readable.split("; ")
        name = feature_part.split(": ", 1)[1]
        kind, value = split_part.split(": ", 1)
        state = copy(self.source)
        state["_active"] = int(stage_part.split(": ", 1)[1])
        if name == "<pending>":
            return state
        feature_idx = list(self.features).index(name) + 1
        state[self.stage_feature] = [feature_idx]
        if value == "<pending>":
            return state
        if kind == "Subset":
            bits = copy(self.category.source)
            for c in value.split(","):
                bits[int(c)] = 1
            state[self.stage_category] = bits
        else:
            state[self.stage_threshold] = [self.threshold_to_choice_idx(float(value))]
        return state

    # Constraints set by the Tree: threshold bounds (numeric features) and
    # available categories (categorical features)

    # called just before building a node by the tree
    def set_threshold_bounds(self, lower: float, upper: float) -> None:
        self._tb_lower = float(lower)
        self._tb_upper = float(upper)

    # when moving to a new node threshold bounds are reset to full interval
    def clear_threshold_bounds(self) -> None:
        """Resets both the threshold bounds and the available categories."""
        self._tb_lower = self.cell_min
        self._tb_upper = self.cell_max
        self.clear_available_categories()

    def _invalid_thresholds(self) -> Set[int]:
        """1-based threshold options outside the active bounds."""
        return {
            i + 1
            for i, v in enumerate(self._threshold_values)
            if v < self._tb_lower or v > self._tb_upper
        }

    # Forward step and mask

    # overiding the bookkeeping of the Stack to handle the mixed node logic

    def step(
        self, action: Tuple, skip_mask_check: bool = False
    ) -> Tuple[Dict, Tuple, bool]:
        """
        Stack step, then fixes the stage after a stage EOS:

        - feature EOS on a categorical feature: go to stage 2 (skip stage 1);
        - threshold EOS: the node is done (it stays in stage 1).
        """
        active = self._get_active_subenv(self.state)
        # An action of another stage (e.g. a threshold for a categorical
        # feature) is invalid
        if action[0] != self._get_unique_idx_of_subenv(active):
            return self.state, action, False
        _, action, valid = super().step(action, skip_mask_check)
        if not valid or self.done or self._get_active_subenv(self.state) == active:
            return self.state, action, valid
        # A stage EOS was executed and the Stack moved to stage active + 1
        if active == self.stage_feature:
            stage = self._split_stage(
                self.get_feature()
            )  # return the stage of the split (1 or 2) depending on the feature type
            self._set_active_subenv(
                stage
            )  # active stage that will let us know which subenv to use for the next step
            # The split stage starts from its source and not done (its done flag
            # may be stale if the node was set done and then undone)
            self.subenvs[stage].set_state(self._get_substate(self.state, stage), False)
        elif active == self.stage_threshold:
            self._set_active_subenv(self.stage_threshold)
            self.done = True
        return self.state, action, valid

    def get_mask_invalid_actions_forward(
        self, state: Optional[Dict] = None, done: Optional[bool] = None
    ) -> List[bool]:
        """
        Stack mask of the active stage, plus:

        - stage 0: categorical features with fewer than 2 available categories;
        - stage 1: thresholds outside the active bounds;
        - stage 2: categories that are not valid for the chosen feature.
        """
        state = self._get_state(state)
        done = self._get_done(done)
        mask = list(Stack.get_mask_invalid_actions_forward(self, state, done))
        if done:
            return mask
        active = self._get_active_subenv(state)
        if active == self.stage_feature:
            choice = self.feature_env
            invalid = {
                j + 1 for j in self.categorical_indices if len(self._available[j]) < 2
            }
        elif active == self.stage_threshold:
            choice = self.threshold_env
            invalid = self._invalid_thresholds()
        else:
            choice = self.category_env
            valid = self.valid_choice_indices(self.get_feature(state), state)
            invalid = set(range(1, self.max_categories + 1)) - valid
        offset = self.n_subenvs
        for i, action in enumerate(choice.action_space):
            if action != choice.eos and action[0] in invalid:
                mask[offset + i] = True
        return mask

    # Backward: the stage before stages 1 and 2 is stage 0

    def _relevant_stage(
        self, state: Dict, done: bool, backward: bool = True
    ) -> Tuple[int, bool]:
        """
        Stage concerned by the next backward action, and its done flag. If the
        active stage (1 or 2) is still at its source, the backward action is the
        EOS of stage 0.
        """
        active = self._get_active_subenv(state)
        substate = self._get_substate(state, active)
        if (
            backward
            and active > self.stage_feature
            and not done
            and self.subenvs[active].is_source(substate)
        ):
            return self.stage_feature, True
        return active, done

    def get_mask_invalid_actions_backward(
        self, state: Optional[Dict] = None, done: Optional[bool] = None
    ) -> List[bool]:
        do_constraints = state is not None and id(state) != id(self.state)
        state = self._get_state(state)
        done = self._get_done(done)
        if do_constraints:
            do_constraints = self._apply_constraints(state=state)
        relevant, done_relevant = self._relevant_stage(state, done)
        subenv = self._get_unique_env_of_subenv(relevant)
        mask = subenv.get_mask_invalid_actions_backward(
            self._get_substate(state, relevant), done_relevant
        )
        if do_constraints:
            self._apply_constraints(state=self.state)
        return self._format_mask(mask, relevant)

    def get_valid_actions(
        self,
        mask: Optional[List[bool]] = None,
        state: Optional[Dict] = None,
        done: Optional[bool] = None,
        backward: Optional[bool] = False,
    ) -> List[Tuple]:
        state = self._get_state(state)
        done = self._get_done(done)
        if mask is None:
            mask = (
                self.get_mask_invalid_actions_backward(state, done)
                if backward
                else self.get_mask_invalid_actions_forward(state, done)
            )
        relevant, done_relevant = self._relevant_stage(state, done, backward)
        subenv = self._get_unique_env_of_subenv(relevant)
        idx_unique = self._get_unique_idx_of_subenv(relevant)
        return [
            self._pad_action(action, idx_unique)
            for action in subenv.get_valid_actions(
                self._unformat_mask(mask, relevant),
                self._get_substate(state, relevant),
                done_relevant,
                backward,
            )
        ]

    def get_parents(
        self,
        state: Optional[Dict] = None,
        done: Optional[bool] = None,
        action: Optional[Tuple] = None,
    ) -> Tuple[List, List]:
        state = self._get_state(state)
        done = self._get_done(done)
        if done:
            return [state], [self._terminal_eos(state)]
        relevant, done_relevant = self._relevant_stage(state, done)
        subenv = self._get_unique_env_of_subenv(relevant)
        parents_subenv, actions_subenv = subenv.get_parents(
            self._get_substate(state, relevant), done_relevant
        )
        parents = []
        for parent_subenv in parents_subenv:
            parent = copy(state)
            parent = self._set_active_subenv(relevant, parent)
            parent = self._set_substate(relevant, parent_subenv, parent)
            parents.append(parent)
        idx_unique = self._get_unique_idx_of_subenv(relevant)
        return parents, [self._pad_action(a, idx_unique) for a in actions_subenv]

    def step_backwards(
        self, action: Tuple, skip_mask_check: bool = False
    ) -> Tuple[Dict, Tuple, bool]:
        """
        As the Stack's step_backwards, except that undoing a stage transition
        (an EOS while the node is not done) always goes back to stage 0, and
        that a done numeric node is undone with the threshold EOS.
        """
        active = self._get_active_subenv(self.state)
        idx_unique = action[0]
        action_subenv = self._depad_action(action, idx_unique)
        env = self._get_env_unique(idx_unique)
        if action_subenv == env.eos and not self.done:
            if active == self.stage_feature:
                return self.state, action, False
            relevant = self.stage_feature
        else:
            relevant = active
        subenv = self.subenvs[relevant]
        if self._get_unique_idx_of_subenv(relevant) != idx_unique:
            return self.state, action, False

        if subenv.continuous:
            skip_mask_check = True
        do_step, _, _ = subenv._pre_step(
            subenv.action2representative(action_subenv),
            backward=True,
            skip_mask_check=(skip_mask_check or self.skip_mask_check),
        )
        if not do_step:
            return self.state, action, False
        _, _, valid = subenv.step_backwards(action_subenv)
        if not valid:
            return self.state, action, False

        self.n_actions += 1
        if self.done:
            self.done = False
        self._set_substate(relevant, subenv.state)
        self._set_active_subenv(relevant)
        if action_subenv == subenv.eos:
            self._apply_constraints(action=action, is_backward=True)
        return self.state, action, True
