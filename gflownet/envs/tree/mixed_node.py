"""
Node of a decision tree that can split on numeric and categorical features.

A DecisionTreeNodeMixed is a Stack of three stages:

0. ``feature``: a Choice over all features.
1. ``threshold``: a Choice over ``n_thresholds`` discrete thresholds, as in
 `DecisionTreeNodeDiscreteChoice`, or, with ``continuous_thresholds``, a
 one-dimensional ContinuousCube as in `DecisionTreeNode` (the threshold is
 then a real number in [0, 1], rescaled by the Tree to the bounds of the
 node). Only used if the chosen feature is numeric. Split: ``x[f] <= t``.
2. ``category``: a SubsetSequential that builds the left set ``L`` one category at
   a time, as in `DecisionTreeNodeCategoricalSequential`. Only used if
   the chosen feature is categorical. Split: ``x[f] in L``.

Only one of stages 1 and 2 is used by a node, the other one stays at its source:

- numeric feature:      stage 0 -> stage 1 -> done (the threshold EOS ends the node)
- categorical feature:  stage 0 -> stage 2 -> done (stage 1 is skipped and the
  category EOS ends the node)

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

from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import numpy.typing as npt

from gflownet.envs.choice import Choice
from gflownet.envs.composite.stack import Stack
from gflownet.envs.cube import ContinuousCube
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
        feature_thresholds: Optional[Sequence] = None,
        relative_thresholds: bool = False,
        continuous_thresholds: bool = False,
        cube_kwargs: Optional[Dict] = None,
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

        feature_thresholds : Sequence, optional
            Candidate thresholds of each numeric feature, one sorted sequence per
            feature (None for categorical features), in the same order as
            ``features``. If given, they replace the shared grid of
            ``n_thresholds`` values: option ``i`` of the threshold Choice means
            the ``i``-th threshold of the chosen feature. Built from the
            training data by the Tree with ``threshold_mode="data"`` (midpoints
            between consecutive distinct values), so that every threshold gives
            a different split. A feature has at most ``n_thresholds``
            thresholds, and fewer if it has fewer distinct values: k distinct
            values give at most k - 1 thresholds, and the options above them
            are masked. For example, a binary (0/1) feature has a single
            threshold, 0.5. A numeric feature without thresholds (constant in
            the data) cannot be chosen.

        relative_thresholds : bool
            If True (Tree with ``threshold_mode="node"``), option ``i`` of the
            threshold Choice (``i <= n_thresholds``) means the ``i``-th
            candidate threshold of the node, computed by the Tree from the
            training samples that reach the node. Its value depends on the
            node's ancestors, so the node alone cannot give it:
            ``get_threshold`` raises for a numeric feature, and the value
            is obtained with ``Tree.get_split_value``. The valid options are
            published by the Tree with ``set_valid_thresholds``.

        continuous_thresholds : bool
            If True (Tree with ``threshold_mode="cube"``), the threshold of a
            numeric feature is a real number sampled by a one-dimensional
            ContinuousCube, as in `DecisionTreeNode`, instead of a choice among
            discrete thresholds. The cube samples in [0, 1] and the Tree
            rescales the value to the bounds of the node when the node is done
            (see ``apply_threshold_rescale``). Exclusive with
            ``feature_thresholds`` and ``relative_thresholds``; ``n_thresholds``
            is then not used.

        cube_kwargs : dict, optional
            Keyword arguments of the ContinuousCube, with
            ``continuous_thresholds``.
        """

        self.features = features
        self.n_features = len(features)
        names = list(features)

        # Indices of the categorical features
        self.categorical_indices = sorted(
            {names.index(f) if f in names else int(f) for f in categorical_features}
        )

        assert all(0 <= j < self.n_features for j in self.categorical_indices)

        # With categorical features, n_categories is required, with one entry per
        # feature (None for the numeric ones)
        if self.categorical_indices:
            assert (
                n_categories is not None and len(n_categories) == self.n_features
            ), "n_categories must have one entry per feature."
            missing = [
                features[j] for j in self.categorical_indices if n_categories[j] is None
            ]
            assert not missing, f"n_categories is missing for: {missing}"

        # Number of categories of each feature, 0 for the numeric ones
        self.n_categories = [
            int(n_categories[j]) if j in self.categorical_indices else 0
            for j in range(self.n_features)
        ]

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
        # Evenly spaced thresholds strictly inside (cell_min, cell_max). With
        # min-max scaled features, (0, 1): step = 1 / (n_thresholds + 1)
        step = (self.cell_max - self.cell_min) / (self.n_thresholds + 1)
        self._threshold_values = self.cell_min + step * np.arange(
            1, self.n_thresholds + 1
        )
        self._tb_lower: float = self.cell_min
        self._tb_upper: float = self.cell_max

        # Per-feature thresholds, or None for the shared grid
        self._feature_thresholds: Optional[List[Optional[np.ndarray]]] = None

        n_threshold_options = self.n_thresholds
        threshold_labels = [f"{v:.6g}" for v in self._threshold_values]
        self.relative_thresholds = bool(relative_thresholds)
        if self.relative_thresholds:
            assert (
                feature_thresholds is None
            ), "relative_thresholds and feature_thresholds are exclusive."
            threshold_labels = [f"q{i}" for i in range(1, n_threshold_options + 1)]
        if feature_thresholds is not None:
            assert (
                len(feature_thresholds) == self.n_features
            ), "feature_thresholds must have one entry per feature."
            # One sorted array of thresholds per numeric feature, None for the
            # categorical ones
            self._feature_thresholds = [
                (
                    None
                    if j in self.categorical_indices
                    else np.sort(np.asarray(feature_thresholds[j] or [], dtype=float))
                )
                for j in range(self.n_features)
            ]
            # Most thresholds of any numeric feature (1 if there is none)
            n_threshold_options = max(
                [len(v) for v in self._feature_thresholds if v is not None] or [1]
            )
            threshold_labels = [f"t{i}" for i in range(1, n_threshold_options + 1)]
        self.n_threshold_options = n_threshold_options
        self.continuous_thresholds = bool(continuous_thresholds)
        self.cube_kwargs = cube_kwargs or {}
        if self.continuous_thresholds:
            assert (
                feature_thresholds is None and not self.relative_thresholds
            ), "continuous_thresholds excludes feature and relative thresholds."
        # Valid threshold options (1-based) of each numeric feature at the node
        # being built, published by the Tree with threshold_mode "data" or "node" (None:
        # no data constraint, only the bounds apply)
        self._valid_thresholds: Optional[List[Optional[Set[int]]]] = None

        # the three stages
        self.stage_feature = 0
        self.stage_threshold = 1
        self.stage_category = 2
        self.feature = Choice(self.features, **kwargs)

        if self.continuous_thresholds:
            # On the same device as the other stages, as in DecisionTreeNode
            self.threshold = ContinuousCube(
                n_dim=1,
                device=kwargs.get("device", "cpu"),
                float_precision=kwargs.get("float_precision", 32),
                **self.cube_kwargs,
            )
        else:
            self.threshold = Choice(options=threshold_labels, **kwargs)
        self.category = SubsetSequential(n_options=self.max_categories, **kwargs)
        self._available: List[Set[int]] = self._all_categories()

        # Skip DecisionTreeNodeCategoricalSequential.__init__ (two stages)
        Stack.__init__(
            self, subenvs=tuple([self.feature, self.threshold, self.category]), **kwargs
        )

    # Threshold sub-environment and values, as in the numeric node
    # (DecisionTreeNodeDiscreteChoice)
    @property
    def threshold_env(self) -> Union[Choice, ContinuousCube]:
        return self.subenvs[self.stage_threshold]

    @property
    def threshold_values(self) -> np.ndarray:
        """
        The shared threshold grid. Not used with ``feature_thresholds`` or
        ``relative_thresholds``.
        """
        return self._threshold_values

    @property
    def has_feature_thresholds(self) -> bool:
        return self._feature_thresholds is not None

    def feature_threshold_values(self, feature_idx: int) -> np.ndarray:
        """
        Returns the candidate thresholds of a numeric feature.

        Parameters
        ----------
        feature_idx : int
            Index of the feature, 1-based (0 is reserved by the feature Choice).

        Returns
        -------
        np.ndarray
            The sorted candidate thresholds of the feature (``feature_thresholds``),
            or the shared grid if there are no per-feature thresholds.
        """
        if self._feature_thresholds is None:
            return self._threshold_values
        return self._feature_thresholds[feature_idx - 1]

    def _numeric_features_without_thresholds(
        self, valid_thresholds: Optional[List[Optional[Set[int]]]] = None
    ) -> Set[int]:
        """
        Numeric features (1-based) that cannot be split: no valid option in
        ``valid_thresholds`` (by default, the ones published for the node being
        built), or, without such data constraints, no candidate threshold.
        """
        if valid_thresholds is None:
            valid_thresholds = self._valid_thresholds
        numeric = [
            j for j in range(self.n_features) if j not in self.categorical_indices
        ]
        if valid_thresholds is not None:
            return {j + 1 for j in numeric if not valid_thresholds[j]}
        if self._feature_thresholds is None:
            return set()
        return {j + 1 for j in numeric if len(self._feature_thresholds[j]) == 0}

    def set_valid_thresholds(self, valid: List[Optional[Set[int]]]) -> None:
        """
        Sets the valid threshold options of the node being built.

        Called by the Tree with ``threshold_mode`` "data" or "node": the valid
        options are those that split the training samples reaching the node,
        one per gap between their distinct values.

        Parameters
        ----------
        valid : list
            One entry per feature: the set of valid 1-based threshold options of
            a numeric feature, or None for a categorical feature.
        """
        self._valid_thresholds = [None if v is None else set(v) for v in valid]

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
        if self.continuous_thresholds:
            threshold_state = self._get_substate(state, self.stage_threshold)
            if threshold_state == self.threshold_env.source:
                return None
            return float(threshold_state[0])
        option = self.get_threshold_option(state)
        if option is None:
            return None
        if self.relative_thresholds:
            raise RuntimeError(
                "With relative thresholds, the value of a threshold depends on "
                "the node's ancestors: use Tree.get_split_value(k, state)."
            )
        values = self.feature_threshold_values(feature_idx)
        return float(values[option - 1])

    def get_threshold_option(self, state: Optional[Dict] = None) -> Optional[int]:
        """
        Returns the option chosen in the threshold Choice of a numeric node.

        Parameters
        ----------
        state : dict, optional
            A state of the node. If None, ``self.state`` is used.

        Returns
        -------
        int or None
            The 1-based threshold option, or None if the feature is categorical
            or is not chosen yet, if the threshold is not set yet, or with
            continuous thresholds (no options).
        """
        if self.continuous_thresholds:
            return None
        state = self._get_state(state)
        feature_idx = self.get_feature(state)
        if feature_idx is None or self.is_categorical_feature(feature_idx):
            return None
        if self._get_active_subenv(state) < self.stage_threshold:
            return None
        threshold_state = self._get_substate(state, self.stage_threshold)
        if self.threshold_env.is_source(threshold_state):
            return None
        return int(threshold_state[0])

    def threshold_to_choice_idx(
        self, value: float, feature_idx: Optional[int] = None
    ) -> int:
        """
        1-based index of the threshold nearest to ``value``, among the
        thresholds of ``feature_idx`` if per-feature thresholds are used.
        """
        values = (
            self.feature_threshold_values(feature_idx)
            if feature_idx is not None
            else self._threshold_values
        )
        return int(np.argmin(np.abs(values - value))) + 1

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
        return self.can_split_with(available, None)

    def can_split_with(
        self,
        available: List[Set[int]],
        valid_thresholds: Optional[List[Optional[Set[int]]]],
    ) -> bool:
        """
        Returns True if the node can be split, given its available categories
        and valid thresholds.

        As ``can_split``, but a numeric feature only counts if it has at
        least one valid threshold.

        Parameters
        ----------
        available : list
            One set per categorical feature: the categories available at the
            node.
        valid_thresholds : list or None
            The valid threshold options of each feature, as in
            ``set_valid_thresholds``. If None, all the thresholds of each
            feature are valid (no constraint from the samples reaching the
            node).

        Returns
        -------
        bool
            True if there is a numeric feature with at least one valid
            threshold, or a categorical feature with at least 2 available
            categories.
        """
        if valid_thresholds is None:
            # Not the thresholds published for the node being built
            valid_thresholds = (
                None
                if self._feature_thresholds is None
                else [
                    None if v is None else set(range(1, len(v) + 1))
                    for v in self._feature_thresholds
                ]
            )
        n_numeric = self.n_features - len(self.categorical_indices)
        if valid_thresholds is None:
            no_threshold = set()
        else:
            no_threshold = self._numeric_features_without_thresholds(valid_thresholds)
        if n_numeric > len(no_threshold):
            return True
        return DecisionTreeNodeCategoricalSequential.can_split(self, available)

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
        if self.relative_thresholds and not self.is_categorical_feature(feature_idx):
            option = self.get_threshold_option(state)
            threshold = f"#{option}" if option is not None else "<pending>"
            return stage + f"Feature: {name}; Threshold: {threshold}"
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
        elif value.startswith("#"):
            state[self.stage_threshold] = [int(value[1:])]
        elif self.continuous_thresholds:
            state[self.stage_threshold] = [float(value)]
        else:
            state[self.stage_threshold] = [
                self.threshold_to_choice_idx(float(value), feature_idx)
            ]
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
        self._valid_thresholds = None
        self.clear_available_categories()

    def apply_threshold_rescale(
        self, substate: Dict, lower: float, upper: float
    ) -> Dict:
        """
        With continuous thresholds, rescales the threshold of a done numeric
        node from the raw [0, 1] range of the cube to ``[lower, upper]``, as
        `DecisionTreeNode.apply_threshold_rescale`. No-op otherwise (discrete
        thresholds are masked to the bounds instead) and for a categorical
        feature.

        Returns the same ``substate`` reference, mutated in place.
        """
        raw = self._numeric_cube_threshold(substate)
        if raw is None or (lower == self.cell_min and upper == self.cell_max):
            return substate
        substate[self.stage_threshold] = [lower + raw * (upper - lower)]
        return substate

    def unapply_threshold_rescale(
        self, substate: Dict, lower: float, upper: float
    ) -> Dict:
        """
        Reverses :py:meth:`apply_threshold_rescale`: maps the threshold back
        from ``[lower, upper]`` to the raw [0, 1] range of the cube.

        Returns the same ``substate`` reference, mutated in place.
        """
        actual = self._numeric_cube_threshold(substate)
        if actual is None or (lower == self.cell_min and upper == self.cell_max):
            return substate
        span = upper - lower
        substate[self.stage_threshold] = [(actual - lower) / span if span > 0 else 0.0]
        return substate

    def _numeric_cube_threshold(self, substate: Dict) -> Optional[float]:
        """
        The cube value of a numeric node with continuous thresholds, or None
        (discrete thresholds, categorical or unchosen feature, threshold not
        set).
        """
        if not self.continuous_thresholds:
            return None
        feature_idx = self.get_feature(substate)
        if feature_idx is None or self.is_categorical_feature(feature_idx):
            return None
        return self.get_threshold(substate)

    def _invalid_thresholds(self, feature_idx: Optional[int] = None) -> Set[int]:
        """
        1-based threshold options outside the active bounds, plus, with
        per-feature thresholds, the options that ``feature_idx`` does not have.
        """
        if self.relative_thresholds:
            valid = set(range(1, self.n_threshold_options + 1))
            if self._valid_thresholds is not None and feature_idx is not None:
                valid = self._valid_thresholds[feature_idx - 1] or set()
            return set(range(1, self.n_threshold_options + 1)) - valid
        if self._feature_thresholds is None or feature_idx is None:
            values = self._threshold_values
        else:
            values = self.feature_threshold_values(feature_idx)
        invalid = {
            i + 1
            for i, v in enumerate(values)
            if v < self._tb_lower or v > self._tb_upper
        }
        invalid |= set(range(len(values) + 1, self.n_threshold_options + 1))
        if self._valid_thresholds is not None and feature_idx is not None:
            valid = self._valid_thresholds[feature_idx - 1] or set()
            invalid |= set(range(1, self.n_threshold_options + 1)) - valid
        return invalid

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
            # Split stage (1 for a numeric feature, 2 for a categorical one),
            # which becomes the active stage for the next steps
            stage = self._split_stage(self.get_feature())
            self._set_active_subenv(stage)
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
            } | self._numeric_features_without_thresholds()
        elif active == self.stage_threshold:
            if self.continuous_thresholds:
                # The cube samples in [0, 1]: the bounds of the node are applied
                # by rescaling, not by a mask (see apply_threshold_rescale)
                return mask
            choice = self.threshold_env
            invalid = self._invalid_thresholds(self.get_feature(state))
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
