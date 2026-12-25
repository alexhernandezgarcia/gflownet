"""
Tree composite environment for binary decision tree construction.

A Tree object represents a binary decision tree built incrementally by adding one
internal node at a time. Each internal node is a sub-environment (e.g. a
DecisionTreeNode = Stack(Choice, ContinuousCube)).

The construction follows a toggle pattern (analogous to SetBase with can_alternate_subenvs = False):
1. (Idle) Select a leaf position to expand via toggle meta-action → activates node.
2. (Building) Build the node via sub-environment actions until the subenv is done.
3. (Node done) Deactivate the completed node via toggle meta-action → back to idle.
4. Repeat from (1) or take global EOS.

Nodes are indexed using breadth-first ordering:
- Root: 0
- Left child of k: 2k + 1
- Right child of k: 2k + 2
- Parent of k: (k - 1) // 2
- Depth of k: floor(log2(k + 1))

State representation (dictionary):
- ``_active``: Index of the currently active node, or -1 if idle.
- ``_dones``: List of done flags for each possible node position (0 or 1).
- Integer keys (0, 1, ...): Sub-states of existing nodes.

Mask format (flat, prefix-free):
- First ``max_nodes + 1`` elements (meta section): toggle targets + EOS.
  All True when in building mode (no meta-actions valid).
- Next ``node_env.mask_dim`` elements (node section): node env action mask.
  All True when in meta-action mode (no node actions valid).
- Mode detection: building mode iff node section is not all True.

Action format:
- Toggle meta-actions: ``(-1, k, 0, ...)`` to activate/deactivate node k.
- Global EOS: ``(-1, -1, 0, ...)``.
- Node env actions: ``(0, *subenv_action, 0, ...)`` where 0 is the unique env index.
"""

import math
import pickle
import uuid
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import MinMaxScaler
from torchtyping import TensorType

from gflownet.envs.base import GFlowNetEnv
from gflownet.envs.composite.base import CompositeBase
from gflownet.envs.tree.categorical_node import DecisionTreeNodeCategoricalSequential
from gflownet.envs.tree.discrete_choice_node import DecisionTreeNodeDiscreteChoice
from gflownet.envs.tree.discrete_node import DecisionTreeNodeDiscrete
from gflownet.envs.tree.mixed_node import DecisionTreeNodeMixed
from gflownet.envs.tree.node import DecisionTreeNode
from gflownet.utils.common import tfloat

_NODE_CLASSES = {
    "continuous": DecisionTreeNode,
    "discrete": DecisionTreeNodeDiscrete,
    "discrete_choice": DecisionTreeNodeDiscreteChoice,
    "categorical_sequential": DecisionTreeNodeCategoricalSequential,  # handles categorical features with subset splits (x in L), L built one category at a time
    "mixed": DecisionTreeNodeMixed,  # numeric (x <= t, discrete thresholds) and categorical (x in L) features in the same tree
}


class Tree(CompositeBase):
    _node_kwargs_logged = False

    """
    Composite environment that constructs a binary decision tree by iteratively
    expanding leaf positions into internal nodes.

    Each internal node is a sub-environment (typically a DecisionTreeNode). The
    tree supports variable structure: not all leaves need to be expanded, and
    different branches can have different depths.

    Attributes
    ----------
    max_depth : int
        Maximum depth of the tree. Nodes at depth ``max_depth - 1`` are the
        deepest that can split.
    node_env : DecisionTreeNode
        Template (unique) environment used for each tree node.
    max_nodes : int
        Maximum number of internal nodes: ``2^max_depth - 1``.
    """

    def __init__(
        self,
        max_depth: int = 3,
        node_type: str = "continuous",
        rescale_thresholds: bool = True,
        node_kwargs: dict = None,
        X_train: Optional[npt.NDArray] = None,
        y_train: Optional[npt.NDArray] = None,
        X_test: Optional[npt.NDArray] = None,
        y_test: Optional[npt.NDArray] = None,
        data_path: Optional[str] = None,
        scale_data: bool = True,
        functional_isclose: bool = True,
        data_aware_features: bool = False,
        threshold_mode: str = "grid",
        mask_empty_splits: bool = False,
        **kwargs,
    ):
        """
        Parameters
        ----------
        max_depth : int
            Maximum depth of the decision tree. Internal nodes exist at depths
            0 through ``max_depth - 1``. By default: 3.
        node_kwargs : dict
            Optional arguments for the DecisionTreeNode sub-environments.
            Must contain a ``features`` key if no dataset is provided.
        X_train : np.ndarray, optional
            Training features array of shape ``(n_observations, n_features)``.
        y_train : np.ndarray, optional
            Training labels array of shape ``(n_observations,)``.
        X_test : np.ndarray, optional
            Test features array of shape ``(n_observations, n_features)``.
        y_test : np.ndarray, optional
            Test labels array of shape ``(n_observations,)``.
        data_path : str, optional
            Path to a dataset file. Supported formats:

            - ``*.pkl``: Pickled dict with keys ``X_train``, ``y_train``, and
              optionally ``X_test``, ``y_test``.
            - ``*.csv``: CSV file where the last column is the target variable.
              If a ``Split`` column is present as the last column (with values
              ``"train"`` and ``"test"``), the second-to-last column is taken
              as the target and the data is split accordingly. Feature names
              are read from the column headers.

            Ignored if ``X_train`` and ``y_train`` are provided directly.
        scale_data : bool
            Whether to apply min-max scaling to the features (scales to
            [0, 1] range). Only relevant when a dataset is provided.
            By default: True.
        functional_isclose : bool
            If True (default) and training data is available, ``isclose``
            compares two terminal tree states FUNCTIONALLY: they are
            considered duplicates iff they have the same done nodes with the
            same feature at each node and thresholds that route the training
            data identically (i.e. fall between the same two consecutive
            sorted values of that feature). Trees that differ only by
            threshold jitter within an inter-data-value gap have identical
            leaf partitions, hence identical likelihood and posterior, so
            e.g. the replay-buffer duplicate check treats them as one tree.
            If False, the generic elementwise ``isclose`` of the base
            environment is used (rtol 1e-5 on raw threshold values).
        data_aware_features : bool
            If True, the policy block of every node position is extended with
            statistics of the training samples that reach it (see
            ``_node_data_features``): the fraction of training samples
            and, for classification, the class proportions. Requires training
            data. By default: False.
        threshold_mode : str
            Candidate thresholds of the numeric features of a mixed node:

            - ``"grid"`` (default): the same ``n_thresholds`` evenly spaced
              values in [0, 1] for every feature and every node, restricted by
              the ancestors' thresholds on the same feature.
            - ``"data"``: per feature, thresholds from the (scaled) training
              data: the midpoints between consecutive distinct values,
              ``min(n_thresholds, number of midpoints)`` of them, picked at
              evenly spaced quantiles (see
              ``_data_thresholds``). The same at every node.
            - ``"node"``: per node and feature, the same construction applied to
              the training samples that reach the node: option ``i`` of the
              threshold Choice is the ``i``-th candidate of the node, so its
              value depends on the ancestors (see ``get_split_value``).
              Every node has up to ``n_thresholds`` thresholds within its own
              data, whatever its depth.

            With ``"data"`` and ``"node"``, each node only allows splits of the
            training samples that reach it into two non-empty parts, each
            counted once: for a numeric feature, at most one threshold per gap
            between the node's distinct values; for a categorical feature, only
            the categories present at the node (see
            ``_get_data_split_options``). Leaves whose samples cannot be
            split are not expandable. Every tree then corresponds to a distinct
            partition of the training data with no empty leaf. Both require
            training data and a mixed node.

            - ``"cube"``: the threshold of a numeric feature is a real number,
              sampled by a ContinuousCube in [0, 1] and rescaled to the bounds
              set by the ancestors that split on the same feature, as with
              ``node_type="continuous"``; categorical features keep their
              subset splits. Requires a mixed node. Without
              ``mask_empty_splits``, a threshold can send all the samples of a
              node to one side.
        mask_empty_splits : bool
            Only with ``threshold_mode="cube"``: every split sends training
            samples to both sides. The threshold of a numeric feature is
            rescaled to the range of the node's samples on that feature (which
            lies within the ancestors' bounds), a numeric feature whose samples
            at the node all have the same value cannot be chosen, and a
            categorical split only uses the categories present at the node, as
            with ``"data"``. Requires training data. By default: False.
        """
        if max_depth < 1 or not isinstance(max_depth, int):
            warnings.warn(
                f"Tree requires max_depth to be of type int (got {type(max_depth)}). "
                f"Tree requires max_depth >= 1 (got {max_depth}). ",
                UserWarning,
                stacklevel=2,
            )
            raise ValueError(f"Tree requires max_depth >= 1, got {max_depth}.")
        self.max_depth = max_depth
        self.rescale_thresholds = rescale_thresholds
        self.functional_isclose = functional_isclose
        # Lazy cache of per-feature sorted training values for the functional
        # isclose (built on first use, after X_train is final).
        self._sorted_feature_values = None

        # Dataset loading and preprocessing
        node_kwargs = node_kwargs or {}
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.scaler = None
        self.feature_names = None

        if X_train is not None and y_train is not None:
            self.X_train = np.asarray(X_train)
            self.y_train = np.asarray(y_train).astype(int)
            if X_test is not None and y_test is not None:
                self.X_test = np.asarray(X_test)
                self.y_test = np.asarray(y_test).astype(int)
        elif data_path is not None:
            self.X_train, self.y_train, self.X_test, self.y_test, self.feature_names = (
                Tree._load_dataset(data_path)
            )
            self.y_train = self.y_train.astype(int)
            if self.y_test is not None:
                self.y_test = self.y_test.astype(int)

        # Categorical nodes need to know which columns hold category codes
        is_categorical = getattr(_NODE_CLASSES.get(node_type), "is_categorical", False)
        is_mixed = getattr(_NODE_CLASSES.get(node_type), "is_mixed", False)
        if self.X_train is not None:
            # Derive features from dataset if not explicitly provided
            if "features" not in node_kwargs or node_kwargs["features"] == None:
                n_features = self.X_train.shape[1]
                if self.feature_names is not None:
                    node_kwargs["features"] = list(self.feature_names)
                else:
                    node_kwargs["features"] = [f"x{i}" for i in range(n_features)]
            # Categorical columns (0-based): all of them for a categorical node,
            # node_kwargs["categorical_features"] (names or indices) for a mixed
            # node, none otherwise
            if is_categorical:
                cat_columns = list(range(self.X_train.shape[1]))
            elif is_mixed:
                names = list(node_kwargs["features"])
                cat_columns = sorted(
                    names.index(f) if f in names else int(f)
                    for f in node_kwargs.get("categorical_features") or []
                )
            else:
                cat_columns = []
            num_columns = [
                j for j in range(self.X_train.shape[1]) if j not in cat_columns
            ]
            # Categorical columns hold integer codes: they are never scaled, only
            # the numeric columns are min-max scaled
            if scale_data and num_columns:
                self.X_train = self.X_train.astype(float)
                self.scaler = MinMaxScaler().fit(self.X_train[:, num_columns])
                self.X_train[:, num_columns] = self.scaler.transform(
                    self.X_train[:, num_columns]
                )
                if self.X_test is not None:
                    self.X_test = self.X_test.astype(float)
                    self.X_test[:, num_columns] = self.scaler.transform(
                        self.X_test[:, num_columns]
                    )
            # Derive the number of categories per feature from the codes
            # 0..k-1 present in the data, if not explicitly provided (None for
            # the numeric features of a mixed node)
            if cat_columns and node_kwargs.get("n_categories") is None:
                X_all = self.X_train
                if self.X_test is not None:
                    X_all = np.concatenate([self.X_train, self.X_test], axis=0)
                node_kwargs["n_categories"] = [
                    int(X_all[:, j].max()) + 1 if j in cat_columns else None
                    for j in range(X_all.shape[1])
                ]

        if threshold_mode not in ("grid", "data", "node", "cube"):
            raise ValueError(
                "threshold_mode must be 'grid', 'data', 'node' or 'cube', got "
                f"{threshold_mode}."
            )
        self.threshold_mode = threshold_mode
        if mask_empty_splits and threshold_mode != "cube":
            raise ValueError("mask_empty_splits requires threshold_mode='cube'.")
        self.mask_empty_splits = bool(mask_empty_splits)
        # Caches keyed by the splits on the path from the root to a node (all
        # that the samples reaching it, hence its allowed splits, depend on)
        self._path_samples_cache: Dict[Tuple, npt.NDArray] = {}
        self._node_candidates_cache: Dict[Tuple, List] = {}
        self._data_split_cache: Dict[Tuple, Tuple] = {}
        if threshold_mode != "grid":
            if not is_mixed:
                raise ValueError(
                    f"threshold_mode='{threshold_mode}' requires node_type='mixed'."
                )
            if self.X_train is None and (
                threshold_mode != "cube" or self.mask_empty_splits
            ):
                raise ValueError(
                    f"threshold_mode='{threshold_mode}' requires training data "
                    "(data_path or X_train/y_train)."
                )
        self._n_node_thresholds = int(node_kwargs.get("n_thresholds", 9))
        if threshold_mode == "node":
            node_kwargs["relative_thresholds"] = True
        if threshold_mode == "cube":
            node_kwargs["continuous_thresholds"] = True
        if threshold_mode == "data":
            node_kwargs["feature_thresholds"] = [
                (
                    None
                    if j in cat_columns
                    else Tree._data_thresholds(
                        self.X_train[:, j], node_kwargs.get("n_thresholds", 9)
                    ).tolist()
                )
                for j in range(self.X_train.shape[1])
            ]

        self.data_aware_features = data_aware_features
        if self.data_aware_features and (self.X_train is None or self.y_train is None):
            raise ValueError(
                "data_aware_features=True requires training data (data_path or "
                "X_train/y_train)."
            )
        # Number of classes for the class-proportion features. Computed here
        # (before any subclass may change y_train) and only used by the
        # classification features.
        self._n_classes_data = None
        if self.y_train is not None:
            y_all = self.y_train
            if self.y_test is not None:
                y_all = np.concatenate([self.y_train, self.y_test])
            self._n_classes_data = int(max(np.max(y_all), 0)) + 1

        if "features" not in node_kwargs:
            raise ValueError(
                "A Tree must be initialized with features. Provide either "
                "node_kwargs={'features': [...]}, or a dataset via data_path "
                "or X_train/y_train from which features can be derived."
            )

        node_cls = _NODE_CLASSES[node_type]
        # The sub-environment must live on the same device as the composite
        # env: states2policy() writes its policy encodings into tensors
        # created on self.device.
        self.node_env = node_cls(
            device=kwargs.get("device", "cpu"),
            float_precision=kwargs.get("float_precision", 32),
            **node_kwargs,
        )
        self.node_type = node_type

        if not Tree._node_kwargs_logged:
            print("\n", 20 * "*", "ARGUMENTS PASSED TO SUBENV", 20 * "*")
            print(f"Initialized node_env with the following arguments: {node_kwargs}")
            print(60 * "*", "\n")
            Tree._node_kwargs_logged = True

        self.subenvs = None  # Dynamic; nodes are created on demand

        # Max internal nodes: levels 0 to max_depth - 1
        self.max_nodes = 2**max_depth - 1
        self.max_elements = self.max_nodes

        # Single unique environment type (all nodes are the same kind)
        self.envs_unique = [self.node_env]
        self._n_unique_envs = len(self.envs_unique)
        assert (
            self._n_unique_envs == 1
        ), "Currenlty only a tree with a single env type as node is supported"

        # Source state: empty tree, idle
        self.source = {
            "_active": -1,
            "_dones": [0] * self.max_nodes,
            "_envs_unique": self._n_unique_envs,  # Useless?
        }

        # Cache for the policy encoding of the node source state, computed
        # lazily on the first call to states2policy()
        self._source_node_policy = None

        # Get action dimensionality by adding one to the action dim of the
        # sub-environment, where the prefix -1 indicates a meta action in
        # the Tree env and a 0 an action in the subenv
        self.action_dim = len(self.node_env.eos) + 1

        # EOS of the Tree: meta-action with target -1
        self.eos = self._pad_action((-1,), -1)

        # Policy distribution parameters
        kwargs["fixed_distr_params"] = [self.node_env.fixed_distr_params]
        kwargs["random_distr_params"] = [self.node_env.random_distr_params]

        # Base class init (CompositeBase → GFlowNetEnv)
        super().__init__(**kwargs)

        self.continuous = self.node_env.continuous

    # =========================================================================
    # Tree structure helpers
    # =========================================================================

    @staticmethod
    def left_child_idx(k: int) -> int:
        """Returns the breadth-first index of the left child of node ``k``."""
        return 2 * k + 1

    @staticmethod
    def right_child_idx(k: int) -> int:
        """Returns the breadth-first index of the right child of node ``k``."""
        return 2 * k + 2

    @staticmethod
    def parent_idx(k: int) -> int:
        """Returns the breadth-first index of the parent of node ``k``."""
        return (k - 1) // 2

    @staticmethod
    def node_depth(k: int) -> int:
        """Returns the depth of node ``k`` in the tree (root has depth 0)."""
        return int(math.log2(k + 1))

    def _node_exists(self, k: int, state: Dict) -> bool:
        """Returns True if node ``k`` has been created in the state."""
        return k in state

    def _node_is_done(self, k: int, state: Dict) -> bool:
        """Returns True if node ``k`` is fully built (done)."""
        return 0 <= k < self.max_nodes and state["_dones"][k] == 1

    def _is_idle(self, state: Dict) -> bool:
        """Returns True if no node is currently being built."""
        return state["_active"] == -1

    def _threshold_bucket(self, feature: int, threshold: float) -> int:
        """
        Index of the routing partition a threshold falls into for a feature.

        Routing sends a sample left iff ``x <= threshold`` (see
        ``proxy.tree._route_samples_to_leaves``), so two thresholds route the
        training data identically iff the same number of sorted training
        values of that feature are <= each of them.
        """
        # A categorical split ``x in L`` is identified by its bitmask alone
        if self.is_categorical_feature(feature + 1):
            return int(threshold)
        if self._sorted_feature_values is None:
            self._sorted_feature_values = [
                np.sort(self.X_train[:, j]) for j in range(self.X_train.shape[1])
            ]
        return int(
            np.searchsorted(
                self._sorted_feature_values[feature], threshold, side="right"
            )
        )

    def _functional_splits(self, state: Dict) -> Optional[frozenset]:
        """
        Summary of a tree state as a set of ``(node, feature,
        threshold-bucket)`` triples over the done nodes, or None if any done
        node lacks a complete split (the state cannot be summarized).

        Two states with equal summaries have identical structure and route
        the training data identically, hence identical likelihood, prior and
        posterior.
        """
        splits = []
        for k, done in enumerate(state["_dones"]):
            if not done:
                continue
            feature_idx = self.node_env.get_feature(state[k])
            threshold = self.get_split_value(k, state)
            if feature_idx is None or threshold is None:
                return None
            splits.append(
                (k, feature_idx, self._threshold_bucket(feature_idx - 1, threshold))
            )
        return frozenset(splits)

    def isclose(self, state_x, state_y, rtol=1e-5, atol=1e-8, do_equal=False):
        """
        Functional comparison of two tree states (used e.g. by the replay
        buffer duplicate check).

        With ``self.functional_isclose`` True and training data available,
        two states are close iff they have the same done nodes, the same
        feature at each done node, and thresholds falling between the same
        two consecutive sorted training values of that feature -- i.e. iff
        they induce the same partition of the training data and therefore the
        same posterior. This collapses threshold-jitter clones that the
        generic elementwise comparison (rtol 1e-5 on raw values) would treat
        as distinct. The comparison is conservative in the other direction:
        it never declares two trees with different routing to be duplicates.

        Falls back to the generic elementwise comparison of the base
        environment when the functional comparison is disabled, no training
        data is available, ``do_equal`` is requested (exact equality keeps
        elementwise semantics), or a state cannot be parsed as a tree.
        """
        if (
            do_equal
            or not self.functional_isclose
            or self.X_train is None
            or not isinstance(state_x, dict)
            or not isinstance(state_y, dict)
            or "_dones" not in state_x
            or "_dones" not in state_y
        ):
            return GFlowNetEnv.isclose(state_x, state_y, rtol, atol, do_equal)
        # Different structures or features: not close, whatever the thresholds
        # (which are slower to compute)
        if state_x["_dones"] != state_y["_dones"]:
            return False
        for k, done in enumerate(state_x["_dones"]):
            if done and self.node_env.get_feature(
                state_x[k]
            ) != self.node_env.get_feature(state_y[k]):
                return False
        splits_x = self._functional_splits(state_x)
        splits_y = self._functional_splits(state_y)
        if splits_x is None or splits_y is None:
            return GFlowNetEnv.isclose(state_x, state_y, rtol, atol, do_equal)
        return splits_x == splits_y

    def _get_expandable_leaves(self, state: Dict) -> List[int]:
        """
        Returns node positions available for expansion.

        A position is expandable if:
        - It is within the valid internal-node range (index < max_nodes).
        - No node exists at that position yet.
        - Its parent is a done node (or it is the root).
        """
        if not self._node_exists(0, state):  # root does not exist yet
            return [0]

        leaves = []
        for k in range(self.max_nodes):  # iterate over all possible node positions
            if not self._node_is_done(k, state):
                continue
            for child in (self.left_child_idx(k), self.right_child_idx(k)):
                if child < self.max_nodes and not self._node_exists(
                    child, state
                ):  # Check if space available for child and child not exists yet
                    # A categorical node needs a feature with >= 2 categories
                    # left after its ancestors' splits
                    if self.data_constrained:
                        available, valid = self._get_data_split_options(child, state)
                        if not self.node_env.can_split_with(available, valid):
                            continue
                    elif (
                        self.is_categorical or self.is_mixed
                    ) and not self.node_env.can_split(
                        self._get_available_categories(child, state)
                    ):
                        continue
                    leaves.append(child)
        return leaves

    def _get_done_nodes(self, state: Dict) -> List[int]:
        """Returns the list of indices of all done nodes."""
        return [k for k in range(self.max_nodes) if self._node_is_done(k, state)]

    def _get_leaf_done_nodes(self, state: Dict) -> List[int]:
        """
        Returns done nodes that are "leaves" of the current tree. Leaves are
        nodes whose children do not exist (yet).

        These are the only nodes that can be un-built in the backward direction,
        because in any valid forward trajectory, a parent must be deactivated
        before its children are created.
        """
        leaves = []
        for k in self._get_done_nodes(state):
            left = self.left_child_idx(k)
            right = self.right_child_idx(k)
            if not self._node_exists(left, state) and not self._node_exists(
                right, state
            ):
                leaves.append(k)
        return leaves

    def _has_any_done_node(self, state: Dict) -> bool:
        """Returns True if at least one node is done."""
        return any(d == 1 for d in state["_dones"])

    def _is_in_left_subtree(self, k: int, ancestor: int) -> bool:
        """
        Returns True if node ``k`` is in the left subtree of ``ancestor``.

        Walks from ``k`` up to ``ancestor`` and checks whether the first step
        from ``ancestor`` was to its left child.
        """
        child = k
        while child != ancestor:
            parent = self.parent_idx(child)
            if parent == ancestor:
                return child == self.left_child_idx(ancestor)
            child = parent
        return False

    @staticmethod
    def _data_thresholds(values: npt.NDArray, max_thresholds: int) -> npt.NDArray:
        """
        Candidate thresholds of a numeric feature from its training values: the
        midpoints between consecutive distinct values, so that each threshold
        separates the training samples differently. If there are more than
        ``max_thresholds`` midpoints, keeps exactly ``max_thresholds`` of them:
        each of the evenly spaced quantiles ``q / (max_thresholds + 1)``,
        q = 1..max_thresholds, in increasing order, takes the closest midpoint
        not taken yet (closest in fraction of training values below it).

        Taking a free midpoint matters for features with repeated values: on
        a feature with 90% zeros, all the quantiles up to 0.9 are closest to
        the same midpoint, so without it the feature would get only one or two
        thresholds, however many gaps it has.

        Example: values {1, 2, 3} -> thresholds [1.5, 2.5].
        """
        values = np.asarray(values, dtype=float)
        unique = np.unique(values)
        midpoints = (unique[:-1] + unique[1:]) / 2
        if len(midpoints) <= max_thresholds:
            return midpoints
        # Fraction of the training samples below each midpoint
        cdf = np.searchsorted(np.sort(values), midpoints, side="right") / len(values)
        targets = np.arange(1, max_thresholds + 1) / (max_thresholds + 1)
        free = np.ones(len(midpoints), dtype=bool)
        for q in targets:
            dist = np.where(free, np.abs(cdf - q), np.inf)
            free[int(np.argmin(dist))] = False
        return midpoints[~free]

    def _get_threshold_bounds(self, k: int, state: Dict) -> Tuple[float, float]:
        """
        Computes the valid threshold range for node ``k`` based on ancestor
        constraints.

        For each done ancestor of ``k`` that splits on the same feature:
        - If ``k`` is in the left subtree of that ancestor (the ``<=`` branch),
          the threshold must be less than or equal to the ancestor's threshold
          (upper bound).
        - If ``k`` is in the right subtree (the ``>`` branch), the threshold
          must be greater than or equal to the ancestor's threshold (lower
          bound).

        Parameters
        ----------
        k : int
            Node index.
        state : dict
            Current tree state. Node ``k`` must exist and have its feature set.

        Returns
        -------
        (lower, upper) : tuple of float
            The valid threshold range in
            ``[node_env.threshold_min, node_env.threshold_max]``. With
            ``mask_empty_splits``, further restricted to the range of the
            training samples that reach node ``k``.
        """
        lower = float(self.node_env.threshold_min)
        upper = float(self.node_env.threshold_max)

        feature_idx = self.node_env.get_feature(state[k])
        # No bounds before the feature is chosen, nor for a categorical feature
        # of a mixed node (its split is a subset, constrained by the available
        # categories instead)
        if feature_idx is None or (
            self.is_mixed and self.is_categorical_feature(feature_idx)
        ):
            return (lower, upper)

        current = k
        while current > 0:
            parent = self.parent_idx(current)
            if not self._node_is_done(parent, state):
                raise RuntimeError(
                    f"Node {k} has an undone parent, which should be impossible"
                )

            parent_feature = self.node_env.get_feature(state[parent])
            if parent_feature == feature_idx:
                parent_threshold = self.get_split_value(parent, state)
                if parent_threshold is not None:
                    if self._is_in_left_subtree(k, parent):
                        # k is on the <= side: threshold must be <= parent's
                        upper = min(upper, parent_threshold)
                    else:
                        # k is on the > side: threshold must be >= parent's
                        lower = max(lower, parent_threshold)
            current = parent

        if self.mask_empty_splits:
            # The range of the node's samples on the feature, within the
            # ancestors' bounds: a threshold t in [min, max] sends the samples
            # equal to min to the left and those equal to max to the right
            # (except for t = max, which has probability zero)
            _, idx = self._path_samples(k, state)
            if len(idx) > 0:
                values = self.X_train[idx, feature_idx - 1]
                lower = max(lower, float(values.min()))
                upper = min(upper, float(values.max()))

        return (lower, upper)

    def _get_available_categories(self, k: int, state: Dict) -> List[set]:
        """
        Computes, for every feature, the categories (0-based codes) that can
        still reach node ``k`` given its ancestors' categorical splits. This is
        the categorical counterpart of :py:meth:`_get_threshold_bounds`.

        For each done ancestor sending the categories ``L`` of feature ``f`` to
        the left (``L = {c}`` for one-vs-rest splits ``x[f] == c``):
        - if ``k`` is in its left subtree, only ``L`` remains for ``f``;
        - if ``k`` is in its right subtree, ``L`` is removed for ``f``.

        Node ``k`` itself does not need to exist: only its ancestors are used.
        """
        available = [set(range(n)) for n in self.node_env.n_categories]
        current = k
        while current > 0:
            parent = self.parent_idx(current)
            if not self._node_is_done(parent, state):
                raise RuntimeError(
                    f"Node {k} has an undone parent, which should be impossible"
                )
            feature_idx = self.node_env.get_feature(state[parent])
            left = self.node_env.get_split_categories(state[parent])
            if feature_idx is not None and left is not None:
                f = feature_idx - 1
                if self._is_in_left_subtree(k, parent):
                    available[f] &= left
                else:
                    available[f] -= left
            current = parent
        return available

    def _path_to(self, k: int, state: Dict) -> List[Tuple[int, int, bool]]:
        """
        Ancestors of node ``k`` from the root: ``(ancestor, feature_idx, k is in
        its left subtree)``. All ancestors must be done.
        """
        path = []
        current = k
        while current > 0:
            parent = self.parent_idx(current)
            if not self._node_is_done(parent, state):
                raise RuntimeError(f"Node {k} has an undone parent.")
            path.append(
                (
                    parent,
                    self.node_env.get_feature(state[parent]),
                    current == self.left_child_idx(parent),
                )
            )
            current = parent
        return list(reversed(path))

    def _raw_split(self, k: int, state: Dict, feature_idx: Optional[int] = None):
        """
        Split of done node ``k`` as stored in its state: the threshold option
        (relative thresholds) or value for a numeric feature, the bitmask of
        the left categories for a categorical one. ``feature_idx`` is the
        feature of the node, if already known.
        """
        if feature_idx is None:
            feature_idx = self.node_env.get_feature(state[k])
        if (
            self.threshold_mode == "node"
            and feature_idx is not None
            and not self.is_categorical_feature(feature_idx)
        ):
            return self.node_env.get_threshold_option(state[k])
        return self.node_env.get_threshold(state[k])

    def _path_samples(self, k: int, state: Dict) -> Tuple[Tuple, npt.NDArray]:
        """
        Key of the path from the root to node ``k`` (its ancestors' raw splits
        and sides) and the indices of the training samples that reach ``k``.
        Node ``k`` itself does not need to exist; its ancestors must be done.
        Cached by path.
        """
        path = [
            (feature_idx, self._raw_split(ancestor, state, feature_idx), is_left)
            for ancestor, feature_idx, is_left in self._path_to(k, state)
        ]
        key = tuple(path)
        idx = self._path_samples_cache.get(key)
        if idx is not None:
            return key, idx
        key = ()
        idx = np.arange(len(self.X_train))
        for feature_idx, raw, is_left in path:
            parent_key = key
            key = key + ((feature_idx, raw, is_left),)
            cached = self._path_samples_cache.get(key)
            if cached is not None:
                idx = cached
                continue
            value = self._split_value_at(parent_key, idx, feature_idx, raw)
            left = np.asarray(
                self.goes_left(self.X_train[idx, feature_idx - 1], value, feature_idx),
                dtype=bool,
            )
            idx = idx[left] if is_left else idx[~left]
            if len(self._path_samples_cache) > 200_000:
                self._path_samples_cache.clear()
            self._path_samples_cache[key] = idx
        return key, idx

    def share_caches(self, other: "Tree") -> None:
        """
        Uses the caches of ``other``, so that the environments of a batch do not
        all compute (and store) the same samples and splits.

        The caches are only shared if both Trees use the same
        ``threshold_mode`` ("data" or "node"), the same number of thresholds,
        the same categorical features and the same training data. Otherwise,
        and with ``threshold_mode="grid"`` (no caches), nothing is done.

        Parameters
        ----------
        other : Tree
            Another instance of the Tree environment, whose caches are used.
        """
        if self.threshold_mode == "grid" or self.threshold_mode != other.threshold_mode:
            return
        if (
            self._n_node_thresholds != other._n_node_thresholds
            or self.mask_empty_splits != other.mask_empty_splits
            or self.node_env.categorical_indices != other.node_env.categorical_indices
            or not np.array_equal(self.X_train, other.X_train)
        ):
            return
        self._path_samples_cache = other._path_samples_cache
        self._node_candidates_cache = other._node_candidates_cache
        self._data_split_cache = other._data_split_cache

    def _node_candidates(self, key: Tuple, idx: npt.NDArray) -> List:
        """
        Candidate thresholds of each numeric feature (None for categorical
        features) at the node with path ``key`` and training samples ``idx``,
        for ``threshold_mode="node"``: ``_data_thresholds`` of the
        node's samples. Cached by path.
        """
        cached = self._node_candidates_cache.get(key)
        if cached is not None:
            return cached
        candidates = [
            (
                None
                if self.is_categorical_feature(j + 1)
                else self._data_thresholds(
                    self.X_train[idx, j], self._n_node_thresholds
                )
            )
            for j in range(self.node_env.n_features)
        ]
        if len(self._node_candidates_cache) > 200_000:
            self._node_candidates_cache.clear()
        self._node_candidates_cache[key] = candidates
        return candidates

    def _split_value_at(self, key: Tuple, idx: npt.NDArray, feature_idx: int, raw):
        """Value of a raw split at the node with path ``key`` and samples ``idx``."""
        if (
            self.threshold_mode != "node"
            or raw is None
            or self.is_categorical_feature(feature_idx)
        ):
            return raw
        return float(self._node_candidates(key, idx)[feature_idx - 1][raw - 1])

    def get_split_value(self, k: int, state: Dict):
        """
        Returns the split value of node ``k``.

        Equal to ``node_env.get_threshold(state[k])``, except with
        ``threshold_mode="node"``, where a threshold depends on the training
        samples that reach the node. Routing, rewards and evaluation must use
        this method.

        Parameters
        ----------
        k : int
            Index of the node, in heap order (the children of node ``k`` are
            ``2k + 1`` and ``2k + 2``).
        state : dict
            A state of the Tree.

        Returns
        -------
        float, int or None
            The threshold ``t`` of a numeric split (``x <= t`` goes left), the
            bitmask of the left categories of a categorical split, or None if
            the split of the node is not set yet.
        """
        feature_idx = self.node_env.get_feature(state[k])
        raw = self._raw_split(k, state, feature_idx)
        if (
            self.threshold_mode != "node"
            or raw is None
            or self.is_categorical_feature(feature_idx)
        ):
            return raw
        key, idx = self._path_samples(k, state)
        return self._split_value_at(key, idx, feature_idx, raw)

    def _get_data_split_options(
        self, k: int, state: Dict
    ) -> Tuple[List[set], List[Optional[set]]]:
        """
        Splits allowed at node ``k`` with ``threshold_mode`` "data" or "node",
        or "cube" with ``mask_empty_splits``, from the training samples that
        reach it (its ancestors must be done):

        - categorical feature ``f``: the available categories (see
          ``_get_available_categories``) present in these samples.
          A category absent from the node goes left or right without changing
          the split, so it is left out.
        - numeric feature ``f``, "node": all the node's candidates (see
          ``_node_candidates``), which lie in distinct gaps of its data.
        - numeric feature ``f``, "data": the threshold options that split the
          samples into two non-empty parts, one per gap between consecutive
          distinct values ``v_i < v_{i+1}`` of the samples: among the thresholds
          ``t`` with ``v_i <= t < v_{i+1}`` (which all give the same split),
          the one closest to the middle of the gap.
        - numeric feature ``f``, "cube": ``{1}`` (any threshold in the range of
          the samples, see ``_get_threshold_bounds``) if the samples have at
          least two distinct values on ``f``, the empty set otherwise.

        Node ``k`` itself does not need to exist. Returns
        ``(available_categories, valid_thresholds)``, with None for the
        numeric features in the first and the categorical ones in the second.
        The returned sets are cached and must not be modified.
        """
        key, idx = self._path_samples(k, state)
        cached = self._data_split_cache.get(key)
        if cached is None:
            available = self._get_available_categories(k, state)
            X = self.X_train[idx]
            candidates = (
                self._node_candidates(key, idx)
                if self.threshold_mode == "node"
                else None
            )
            valid: List[Optional[set]] = []
            for j in range(self.node_env.n_features):
                if self.is_categorical_feature(j + 1):
                    available[j] = available[j] & set(np.unique(X[:, j]).astype(int))
                    valid.append(None)
                    continue
                if candidates is not None:
                    valid.append(set(range(1, len(candidates[j]) + 1)))
                    continue
                if self.threshold_mode == "cube":
                    # One continuous threshold stage: the feature can be split
                    # iff the node's samples have at least two distinct values
                    # (the threshold is then rescaled to their range)
                    valid.append({1} if len(np.unique(X[:, j])) >= 2 else set())
                    continue
                thresholds = self.node_env.feature_threshold_values(j + 1)
                values = np.unique(X[:, j])
                # For each gap (index i of v_i) with at least one threshold, its
                # best threshold as (distance to the middle, index). Looping over
                # the thresholds, since there are far fewer than gaps.
                best = {}
                gaps = np.searchsorted(values, thresholds, side="right") - 1
                for i, gap in enumerate(gaps):
                    if 0 <= gap < len(values) - 1:
                        mid = (values[gap] + values[gap + 1]) / 2
                        option = (abs(thresholds[i] - mid), i)
                        if gap not in best or option < best[gap]:
                            best[gap] = option
                valid.append({i + 1 for _, i in best.values()})
            if len(self._data_split_cache) > 200_000:
                self._data_split_cache.clear()
            cached = (available, valid)
            self._data_split_cache[key] = cached
        return cached

    @property
    def is_categorical(self) -> bool:
        """True if the nodes split on categorical features (``x in L``)."""
        return getattr(self.node_env, "is_categorical", False)

    @property
    def is_mixed(self) -> bool:
        """True if the nodes can split on numeric and categorical features."""
        return getattr(self.node_env, "is_mixed", False)

    @property
    def data_constrained(self) -> bool:
        """
        True if the splits of a node are restricted by the training samples
        that reach it (see ``_get_data_split_options``): threshold modes "data"
        and "node", and "cube" with ``mask_empty_splits``.
        """
        return self.threshold_mode in ("data", "node") or self.mask_empty_splits

    def is_categorical_feature(self, feature_idx: int) -> bool:
        """True if splits on ``feature_idx`` (1-based) are ``x in L``."""
        if self.is_mixed:
            return self.node_env.is_categorical_feature(feature_idx)
        return self.is_categorical

    def goes_left(
        self, values: npt.NDArray, split_value, feature_idx: Optional[int] = None
    ) -> npt.NDArray:
        """
        Split rule shared by the env, the proxy and the evaluation code:
        delegated to categorical nodes (``x in L``), ``x <= t``
        otherwise. For a mixed node the rule depends on the feature, so
        ``feature_idx`` (1-based, as in the feature Choice) is required.
        """
        if self.is_mixed:
            assert feature_idx is not None, "A mixed tree needs the feature."
            return self.node_env.goes_left(values, split_value, feature_idx)
        if self.is_categorical:
            return self.node_env.goes_left(values, split_value)
        return values <= split_value

    def format_split(self, split_value, feature_idx: int) -> str:
        """Text of a split for plots, e.g. ``"<= 0.30"`` or ``"in {0,2}"``."""
        if self.is_mixed:
            return self.node_env.format_split(split_value, feature_idx)
        if self.is_categorical:
            return self.node_env.format_split(split_value)
        return f"<= {split_value:.2f}"

    def _node_apply_rescale(self, k: int, state: Dict) -> None:
        """
        Asks the node sub-environment to rescale the threshold of done node
        ``k`` from its raw range to the ancestor-constrained ``[lower, upper]``
        range. Delegates to :py:meth:`node_env.apply_threshold_rescale`. No-op
        when ``self.rescale_thresholds`` is False or for node types that
        implement this as a no-op (e.g. the discrete node).
        """
        if not self.rescale_thresholds:
            return
        lower, upper = self._get_threshold_bounds(k, state)
        state[k] = self.node_env.apply_threshold_rescale(state[k], lower, upper)

    def _node_unapply_rescale(self, k: int, state: Dict) -> None:
        """Reverses :py:meth:`_node_apply_rescale` for node ``k``."""
        if not self.rescale_thresholds:
            return
        lower, upper = self._get_threshold_bounds(k, state)
        state[k] = self.node_env.unapply_threshold_rescale(state[k], lower, upper)

    def _get_max_trajectory_length(self) -> int:
        # Per node: 1 activate toggle + node_env trajectory + 1 deactivate toggle
        # Plus 1 global EOS
        return self.max_nodes * (self.node_env.max_traj_length + 2) + 1

    # =========================================================================
    # CompositeBase constraints framework
    #
    # Threshold bounds are a function of the tree structure (ancestor splits)
    # but the *mechanism* to honor them is node-specific (discrete masks cells;
    # continuous rescales the cube output). Tree therefore computes the bounds
    # and dispatches them to the node via the constraints hooks defined below.
    # =========================================================================

    def _check_has_constraints(self) -> bool:
        return True

    def _apply_constraints(
        self,
        action: Tuple = None,
        state: Optional[Dict] = None,
        is_backward: bool = None,
    ) -> bool:
        """
        Applies the constraints once: the base class would apply both the
        forward and the backward constraints, which are identical in the Tree.
        """
        return self._apply_constraints_forward(action=action, state=state)

    def _apply_constraints_forward(
        self,
        action: Tuple = None,
        state: Optional[Dict] = None,
    ) -> bool:
        """
        Publishes the threshold bounds of the currently-active, not-done node
        on the shared ``node_env`` instance. This is what enables the discrete
        node's :py:meth:`get_mask_invalid_actions_forward` to mask out cells
        outside ``[lower, upper]``. For the continuous node the bounds are also
        stored but only consumed at done-time by ``apply_threshold_rescale``.
        """
        state = self._get_state(state)
        active = state.get("_active", -1)
        if (
            active != -1
            and self._node_exists(active, state)
            and not self._node_is_done(active, state)
        ):
            if self.is_mixed:
                # The feature (hence the kind of split) may not be chosen yet:
                # publish both kinds of constraints
                # (the bounds do not apply to the relative thresholds of the
                # "node" mode)
                if self.threshold_mode != "node":
                    lower, upper = self._get_threshold_bounds(active, state)
                    self.node_env.set_threshold_bounds(lower, upper)
                if self.data_constrained:
                    available, valid = self._get_data_split_options(active, state)
                    self.node_env.set_available_categories(available)
                    self.node_env.set_valid_thresholds(valid)
                else:
                    self.node_env.set_available_categories(
                        self._get_available_categories(active, state)
                    )
            elif self.is_categorical:
                self.node_env.set_available_categories(
                    self._get_available_categories(active, state)
                )
            else:
                lower, upper = self._get_threshold_bounds(active, state)
                self.node_env.set_threshold_bounds(lower, upper)
        else:
            self.node_env.clear_threshold_bounds()
        return True

    def _apply_constraints_backward(
        self,
        action: Tuple = None,
        state: Optional[Dict] = None,
    ) -> bool:
        """
        Mirrors :py:meth:`_apply_constraints_forward`. In the current Tree
        implementation, the forward and backward bound publication is
        identical: the bounds depend solely on the structural state, not on
        the direction of the transition.
        """
        return self._apply_constraints_forward(action=action, state=state)

    # =========================================================================
    # Dataset loading
    # =========================================================================

    @staticmethod
    def _load_dataset(
        data_path: str,
    ) -> Tuple[
        npt.NDArray,
        npt.NDArray,
        Optional[npt.NDArray],
        Optional[npt.NDArray],
        Optional[List[str]],
    ]:
        """
        Loads a dataset from a file path.

        Supported formats:

        - ``*.csv``: A CSV file. If the last column is named ``"Split"``
          (case-insensitive) and contains ``"train"``/``"test"`` values, it is
          used to partition the data; the second-to-last column is the target.
          Otherwise, the last column is the target and all data is training
          data. Feature names are taken from column headers.
        - ``*.pkl``: A pickled dictionary with keys ``"X_train"``,
          ``"y_train"``, and optionally ``"X_test"``, ``"y_test"``.
          Feature names are not available from this format.

        Parameters
        ----------
        data_path : str
            Path to the dataset file.

        Returns
        -------
        X_train : np.ndarray
        y_test : np.ndarray or None
        feature_names : list of str or None
            Column names of the feature columns (from CSV only).
        """
        data_path = Path(data_path)
        feature_names = None

        if data_path.suffix == ".csv":
            df = pd.read_csv(data_path)
            if (
                df.columns[-1].lower() != "split"
            ):  # Check if last column determines train/test split
                X_train = df.iloc[
                    :, 0:-1
                ].values  # All columns except last are features
                y_train = df.iloc[:, -1].values  # Last column are labels
                feature_names = list(
                    df.columns[:-1]
                )  # All column names except the last are features
                X_test = None  # No split column, so all data used as train
                y_test = None
            else:
                if set(df.iloc[:, -1]) != {"train", "test"}:
                    raise ValueError(
                        f"Expected 'Split' column to have values in {{'train', 'test'}}, "
                        f"received {set(df.iloc[:, -1])}."
                    )
                X_train = (
                    df[df.iloc[:, -1] == "train"].iloc[:, 0:-2].values
                )  # Take all except last two columns
                y_train = df[df.iloc[:, -1] == "train"].iloc[:, -2].values
                X_test = (
                    df[df.iloc[:, -1] == "test"].iloc[:, 0:-2].values
                )  # Take second last column as labels
                y_test = df[df.iloc[:, -1] == "test"].iloc[:, -2].values
                feature_names = list(df.columns[:-2])
        elif data_path.suffix == ".pkl":
            with open(data_path, "rb") as f:
                dct = pickle.load(f)
                X_train = dct["X_train"]  # Necessary
                y_train = dct["y_train"]  # Necessary
                X_test = dct.get("X_test")  # Optional
                y_test = dct.get("y_test")  # Optional
                feature_names = dct.get("feature_names")
        else:
            raise ValueError(
                "data_path must be a CSV (*.csv) or a pickled dict (*.pkl)."
            )
        return X_train, y_train, X_test, y_test, feature_names

    # =========================================================================
    # CompositeBase overrides
    # =========================================================================

    def _get_unique_indices(self, state=None):
        """All nodes share the same unique environment (index 0)."""
        return [0] * self.max_nodes

    def _get_dones(self, state=None):
        state = self._get_state(state)
        return state["_dones"]

    @property
    def n_toggle_actions(self) -> int:
        """Number of toggle meta-actions (one per possible node position)."""
        return self.max_nodes

    @property
    def n_meta_actions(self) -> int:
        """Number of elements in the meta-action mask: toggles + EOS."""
        return self.max_nodes + 1

    # =========================================================================
    # Action space
    # =========================================================================

    def get_action_space(self) -> List[Tuple]:
        """
        Constructs the full action space.

        The action space consists of:
        1. Toggle meta-actions ``(-1, k, 0, ...)`` for each node position k.
        2. Global EOS ``(-1, -1, 0, ...)``.
        3. Node env actions ``(0, *subenv_action, 0, ...)``.
        """
        action_space = []
        # Toggle meta-actions
        for k in range(self.max_nodes):
            action_space.append(self._pad_action((k,), -1))
        # EOS
        action_space.append(self.eos)
        # Node env actions
        for action in self.node_env.action_space:
            action_space.append(self._pad_action(action, 0))
        return action_space

    # =========================================================================
    # Mask dimensionality and formatting
    # Flat mask: [META SECTION | NODE SECTION]
    # =========================================================================

    def _compute_mask_dim(self) -> int:
        """
        The flat mask has two sections::

        1. Meta section (``n_meta_actions`` elements): toggle actions + EOS.
        2. Node section (``node_env.mask_dim`` elements): node env action mask.
        """
        return self.n_meta_actions + self.node_env.mask_dim

    def _format_mask_meta(self, meta_mask: List[bool]) -> List[bool]:
        """
        Formats a meta-action mask (idle or deactivation mode).

        The node section is set to all True (all node actions invalid).

        Parameters
        ----------
        meta_mask : list[bool]
            Mask of length ``n_meta_actions`` (toggles + EOS). True = invalid action.
        """
        if len(meta_mask) != self.n_meta_actions:
            raise ValueError(
                f"Size of meta masked passed is {len(meta_mask)} but expected {self.n_meta_actions}"
            )
        node_section = [True] * self.node_env.mask_dim
        return meta_mask + node_section

    def _format_mask_building(self, node_mask: List[bool]) -> List[bool]:
        """
        Formats a building-mode mask (node env actions).

        The meta section is set to all True (all meta-actions invalid).

        Parameters
        ----------
        node_mask : list[bool]
            Node env mask. True = invalid.
        """
        if len(node_mask) != self.node_env.mask_dim:
            raise ValueError(
                f"Size of node masked passed is {len(node_mask)} but expected {self.node_env.mask_dim}"
            )
        meta_section = [True] * self.n_meta_actions
        return meta_section + node_mask

    def _is_meta_mask(self, mask: Union[List[bool], TensorType["mask_dim"]]) -> bool:
        """Returns True if the mask is NOT in building mode.

        Building mode is detected by the node section (after ``n_meta_actions``)
        having at least one valid (False) entry. If the node section is all True,
        the mask is in meta mode (or all-invalid for done/source states).
        """
        if isinstance(mask, list):
            return all(mask[self.n_meta_actions :])
        return mask[self.n_meta_actions :].all().item()

    def _unformat_mask_building(
        self,
        mask: Union[List[bool], TensorType["batch_size", "mask_dim"]],
    ):
        """Extracts the node env mask (node section) from a flat mask."""
        if isinstance(mask, list):
            return mask[self.n_meta_actions :]
        return mask[:, self.n_meta_actions :]

    def _unformat_mask_meta(
        self,
        mask: Union[List[bool], TensorType["batch_size", "mask_dim"]],
    ):
        """Extracts the meta-action mask (meta section) from a flat mask."""
        if isinstance(mask, list):
            return mask[: self.n_meta_actions]
        return mask[:, : self.n_meta_actions]

    # =========================================================================
    # Forward mask
    # =========================================================================

    def get_mask_invalid_actions_forward(
        self, state: Optional[Dict] = None, done: Optional[bool] = None
    ) -> List[bool]:
        """
        Computes the forward mask.

        Three cases:
        1. Idle: meta-action mask with valid toggles for expandable leaves + global EOS.
        2. Building (node not done): building mask is mask of node env.
        3. Active done (node done, awaiting deactivation): meta-action mask with
           only the deactivation toggle for the active node as possibility.

        Before delegating to the node sub-environment, the threshold-bound
        constraints corresponding to the (possibly external) input state are
        applied on the shared ``node_env``; they are reset to those of
        ``self.state`` after the mask is computed.
        """
        do_constraints = state is not None and id(state) != id(self.state)
        state = self._get_state(state)
        done = self._get_done(done)

        if done:  # Global done -> global EOS already sampled, no more valid actions
            meta_mask = [True] * self.n_meta_actions
            return self._format_mask_meta(meta_mask)

        active = state["_active"]

        if active == -1:
            # Idle: toggles for expandable leaves + global EOS
            expandable = set(self._get_expandable_leaves(state))
            meta_mask = [k not in expandable for k in range(self.max_nodes)]
            # Global EOS valid only if root is done
            eos_invalid = not self._node_is_done(0, state)
            meta_mask.append(eos_invalid)
            return self._format_mask_meta(meta_mask)

        if self._node_is_done(active, state):
            # Active node is done: only deactivation toggle valid
            meta_mask = [True] * self.max_nodes
            meta_mask[active] = False
            meta_mask.append(True)  # global EOS invalid while a node is active
            return self._format_mask_meta(meta_mask)

        # Building: publish ancestor-derived bounds on the node_env, then
        # delegate to it.
        if do_constraints:
            self._apply_constraints(state=state)
        else:
            self._apply_constraints(state=self.state)
        substate = state[active]
        mask = self.node_env.get_mask_invalid_actions_forward(substate, False)
        if do_constraints:
            # Restore constraints based on self.state for subsequent calls
            self._apply_constraints(state=self.state)
        return self._format_mask_building(mask)

    # =========================================================================
    # Backward mask
    # =========================================================================

    def get_mask_invalid_actions_backward(
        self, state: Optional[Dict] = None, done: Optional[bool] = None
    ) -> List[bool]:
        """
        Computes the backward mask.

        Cases:
        1. Done: only global EOS is valid backward.
        2. Idle at source: no valid backward actions.
        3. Idle (not source): can reactivate any done node (backward of deactivation
           toggle).
        4. Active node done: backward of node env EOS (the building mask with done=True).
        5. Building, node in initial state (no actions in node env taken yet): backward of activation toggle (meta-action).
        6. Building, node in progress: delegate to node env backward mask.
        """
        state = self._get_state(state)
        done = self._get_done(done)

        if done:
            # Only EOS backward
            meta_mask = [True] * self.max_nodes + [False]
            return self._format_mask_meta(meta_mask)

        active = state["_active"]

        if active == -1:
            # Idle at source
            if not self._node_exists(0, state):
                # Source state
                return [True] * self.mask_dim

            # Idle not at source
            # Can reactivate only leaf done nodes (no existing children)
            leaf_done = set(self._get_leaf_done_nodes(state))
            meta_mask = [k not in leaf_done for k in range(self.max_nodes)]
            meta_mask.append(True)  # EOS invalid
            return self._format_mask_meta(meta_mask)

        if self._node_is_done(active, state):
            # Active and done: backward = undo node env EOS.
            # Unrescale threshold so the node sub-env sees the raw threshold
            # value it produced before the rescale.
            substate = self.node_env.copy_state(state[active])
            temp_state = {**state, active: substate}
            self._node_unapply_rescale(active, temp_state)
            mask = self.node_env.get_mask_invalid_actions_backward(substate, done=True)
            return self._format_mask_building(mask)

        # Building, not done
        substate = state[active]

        if self.node_env.is_source(substate):
            # Node in its initial state: backward = undo activation toggle
            meta_mask = [True] * self.max_nodes
            meta_mask[active] = False
            meta_mask.append(True)
            return self._format_mask_meta(meta_mask)

        # In progress: delegate to node env (no threshold-bound constraints
        # affect the backward mask).
        mask = self.node_env.get_mask_invalid_actions_backward(substate, False)
        return self._format_mask_building(mask)

    # =========================================================================
    # Step (forward)
    # =========================================================================

    def step(
        self, action: Tuple, skip_mask_check: bool = False
    ) -> Tuple[Dict, Tuple, bool]:
        """
        Executes a forward step.

        Meta-actions (prefix -1):
        - EOS ``(-1, -1, ...)``: terminates the tree.
        - Toggle ``(-1, k, ...)``:
          - If active == -1 (idle) and k is expandable: activates node k (creates it at source).
          - If active == k and node k is done: deactivates (goes idle).

        Node env actions (prefix 0):
        - Delegated to the node env. If the node env becomes done after the
          action, ``_dones[k]`` is set to 1.
        """
        if self.done:  # any action invalid, return False
            return self.state, action, False

        is_meta = action[0] == -1

        if is_meta:
            depadded = self._depad_action(action, -1)
            target = depadded[0]

            if target == -1:
                # Global EOS
                active = self.state["_active"]
                if active != -1 or not self._node_is_done(
                    0, self.state
                ):  # Can not terminante if source node is not done
                    return self.state, action, False
                self.done = True
                self.n_actions += 1
                return self.state, action, True

            # Toggle meta-action
            active = self.state["_active"]

            if active == -1:
                # Activation: create node at the target leaf position
                expandable = set(self._get_expandable_leaves(self.state))
                if target not in expandable:
                    return self.state, action, False
                self.state["_active"] = target
                self.state[target] = self.node_env.copy_state(self.node_env.source)
                # Publish bounds for the newly-activated node so subsequent
                # node-env mask queries reflect ancestor constraints.
                self._apply_constraints(state=self.state)
                self.n_actions += 1
                return self.state, action, True

            if active == target and self._node_is_done(active, self.state):
                # Deactivation: go idle after node completion
                self.state["_active"] = -1
                self._apply_constraints(state=self.state)
                self.n_actions += 1
                return self.state, action, True

            # Invalid toggle
            return self.state, action, False

        # Node env action
        active = self.state["_active"]
        if active == -1 or self._node_is_done(active, self.state):
            return self.state, action, False

        idx_unique = action[0]
        if (
            idx_unique != 0
        ):  # env actions start with 0 (unique env idx 0 for all envs currently)
            return self.state, action, False
        action_subenv = self._depad_action(action, idx_unique)

        # Refresh ancestor-derived threshold bounds on the shared node_env so
        # that the node's mask / pre-step check reflects the current state
        # (the feature of the active node may have just been chosen, which
        # invalidates the bounds cached at activation time).
        self._apply_constraints(state=self.state)

        # Prepare the node env
        substate = self.state[active]
        self.node_env.set_state(substate, done=False)

        # Pre-step check via node env
        action_to_check = self.node_env.action2representative(action_subenv)
        skip = skip_mask_check or self.skip_mask_check or self.node_env.continuous
        do_step, _, _ = self.node_env._pre_step(action_to_check, skip_mask_check=skip)
        if not do_step:
            return self.state, action, False

        # Step the node env
        _, action_subenv, valid = self.node_env.step(action_subenv)
        if not valid:
            return self.state, action, False

        self.n_actions += 1

        # Update the substate in the tree
        self.state[active] = self.node_env.copy_state(self.node_env.state)

        # If node env is now done, mark the node as done and ask the node
        # implementation to rescale the stored threshold (no-op for the
        # discrete node).
        if self.node_env.done:
            self.state["_dones"][active] = 1
            self._node_apply_rescale(active, self.state)

        return self.state, action, True

    # =========================================================================
    # Step backwards
    # =========================================================================

    def step_backwards(
        self, action: Tuple, skip_mask_check: bool = False
    ) -> Tuple[Dict, Tuple, bool]:
        """
        Executes a backward step.

        Meta-actions (prefix -1):
        - EOS backward: un-terminates (sets done = False).
        - Toggle backward:
          - If idle: reactivates a done node (backward of deactivation).
          - If active and node at source: removes node, goes idle (backward of
            activation).

        Node env actions (prefix 0):
        - Delegated to node env backward step. If the node was done and is no
          longer done after the backward step, ``_dones[k]`` is set back to 0.
        """
        is_meta = action[0] == -1

        if is_meta:
            depadded = self._depad_action(action, -1)
            target = depadded[0]

            if target == -1:
                # Global EOS backward
                if not self.done:
                    return self.state, action, False
                self.done = False
                self.n_actions += 1
                return self.state, action, True

            # Toggle backward
            active = self.state["_active"]

            if active == -1:
                # Backward of deactivation: reactivate a leaf done node
                if not self._node_is_done(target, self.state):
                    return self.state, action, False
                # Only allow reactivation if children don't exist
                left = self.left_child_idx(target)
                right = self.right_child_idx(target)
                if self._node_exists(left, self.state) or self._node_exists(
                    right, self.state
                ):
                    return self.state, action, False
                self.state["_active"] = target
                self._apply_constraints(state=self.state)
                self.n_actions += 1
                return self.state, action, True

            if active == target and not self._node_is_done(active, self.state):
                # Backward of activation: remove node, go idle
                substate = self.state.get(active)
                if substate is None or not self.node_env.is_source(substate):
                    return self.state, action, False
                del self.state[active]
                self.state["_active"] = -1
                self._apply_constraints(state=self.state)
                self.n_actions += 1
                return self.state, action, True

            return self.state, action, False

        # Node env action backward
        active = self.state["_active"]
        if active == -1:
            return self.state, action, False

        idx_unique = action[0]
        if idx_unique != 0:
            return self.state, action, False
        action_subenv = self._depad_action(action, idx_unique)

        node_was_done = self._node_is_done(active, self.state)

        # Refresh ancestor-derived threshold bounds so the node sub-env's
        # backward mask / pre-step check reflects the current tree state.
        self._apply_constraints(state=self.state)

        # Prepare the node env. If the node was done, ask the node to
        # unrescale the threshold back to its raw range so the sub-env can
        # process the backward step (no-op for the discrete node).
        substate = self.node_env.copy_state(self.state[active])
        if node_was_done:
            self._node_unapply_rescale(
                active,
                {
                    **self.state,
                    active: substate,
                },
            )
        self.node_env.set_state(substate, done=node_was_done)

        # Pre-step check
        action_to_check = self.node_env.action2representative(action_subenv)
        skip = skip_mask_check or self.skip_mask_check or self.node_env.continuous
        do_step, _, _ = self.node_env._pre_step(
            action_to_check, backward=True, skip_mask_check=skip
        )
        if not do_step:
            return self.state, action, False

        # Step the node env backwards
        _, _, valid = self.node_env.step_backwards(action_subenv)
        if not valid:
            return self.state, action, False

        self.n_actions += 1

        # Update substate
        self.state[active] = self.node_env.copy_state(self.node_env.state)

        # If the node was done but isn't anymore, clear the done flag
        if node_was_done and not self.node_env.done:
            self.state["_dones"][active] = 0

        return self.state, action, True

    # =========================================================================
    # Get parents
    # =========================================================================

    def get_parents(
        self,
        state: Optional[Dict] = None,
        done: Optional[bool] = None,
        action: Optional[Tuple] = None,
    ) -> Tuple[List, List]:
        """
        Determines all parents and actions that lead to the input state.

        Cases:
        1. Done: single parent = same state, action = EOS.
        2. Idle: for each done node k, a parent with ``_active = k`` and action
           = toggle k (backward of deactivation).
        3. Active done: delegate to node env ``get_parents(done=True)`` and wrap.
        4. Building, node in intitial state: parent is idle state without this node.
        5. Building, in progress: delegate to node env ``get_parents``.
        """
        state = self._get_state(state)
        done = self._get_done(done)

        if done:
            return [state], [self.eos]

        active = state["_active"]

        if active == -1:
            # Idle: parents are states with a leaf done node reactivated
            # Only leaf done nodes (no existing children) can be un-deactivated,
            # because in a valid trajectory, a parent is deactivated before its
            # children are created.
            parents = []
            actions = []
            for k in self._get_leaf_done_nodes(state):
                parent = self.copy_state(state)
                parent["_active"] = k
                parents.append(parent)
                actions.append(self._pad_action((k,), -1))
            return parents, actions

        if self._node_is_done(active, state):
            # Active and done: parent has node not yet done (backward of node EOS)
            # Unrescale the threshold before passing to node env (which expects
            # raw values, e.g. [0, 1] for the ContinuousCube). No-op for the
            # discrete node.
            substate = self.node_env.copy_state(state[active])
            temp_state = {**state, active: substate}
            self._node_unapply_rescale(active, temp_state)
            parents_subenv, actions_subenv = self.node_env.get_parents(
                substate, done=True
            )
            parents = []
            actions = []
            for parent_subenv, action_subenv in zip(parents_subenv, actions_subenv):
                parent = self.copy_state(state)
                parent[active] = parent_subenv
                parent["_dones"] = list(parent["_dones"])
                parent["_dones"][active] = 0
                parents.append(parent)
                actions.append(self._pad_action(action_subenv, 0))
            return parents, actions

        # Building
        substate = state[active]

        if self.node_env.is_source(substate):
            # Node at source: parent = idle state without this node
            parent = self.copy_state(state)
            del parent[active]
            parent["_active"] = -1
            return [parent], [self._pad_action((active,), -1)]

        # In progress: delegate to node env
        parents_subenv, actions_subenv = self.node_env.get_parents(substate, False)
        parents = []
        actions = []
        for parent_subenv, action_subenv in zip(parents_subenv, actions_subenv):
            parent = self.copy_state(state)
            parent[active] = parent_subenv
            parents.append(parent)
            actions.append(self._pad_action(action_subenv, 0))
        return parents, actions

    # =========================================================================
    # Valid actions
    # =========================================================================

    def get_valid_actions(
        self,
        mask: Optional[bool] = None,
        state: Optional[Dict] = None,
        done: Optional[bool] = None,
        backward: Optional[bool] = False,
    ) -> List[Tuple]:
        """Returns the list of valid actions given the mask and state."""
        state = self._get_state(state)
        done = self._get_done(done)

        if mask is None:
            if backward:
                mask = self.get_mask_invalid_actions_backward(state, done)
            else:
                mask = self.get_mask_invalid_actions_forward(state, done)

        if self._is_meta_mask(mask):
            # Meta-action mode
            meta_section = self._unformat_mask_meta(mask)
            valid = []
            for k in range(self.max_nodes):
                if not meta_section[k]:
                    valid.append(self._pad_action((k,), -1))
            if not meta_section[self.max_nodes]:
                valid.append(self.eos)
            return valid

        # Building mode
        active = state["_active"]
        substate = state[active]
        subenv_mask = self._unformat_mask_building(mask)
        node_done = self._node_is_done(active, state)
        valid_subenv = self.node_env.get_valid_actions(
            subenv_mask, substate, node_done, backward
        )
        return [self._pad_action(a, 0) for a in valid_subenv]

    # State representation

    # Data-aware features of a node position (classification): the fraction of
    # training samples reaching it, then the class proportions of these samples.
    # Example with two classes: [0.4, 0.75, 0.25] means that 40% of the training
    # samples reach the node, 75% of them in class 0 and 25% in class 1.
    @property
    def data_feature_dim(self) -> int:
        """
        Number of data-aware features per node position: 0 if disabled,
        otherwise 1 (sample fraction) + number of classes.
        """
        if not self.data_aware_features:
            return 0
        return 1 + self._n_classes_data

    @property
    def per_node_policy_dim(self) -> int:
        """
        Size of the policy block of one node position:
        ``[exists, done, active, node_env_policy, data_features]``.
        """
        return 3 + self.node_env.policy_input_dim + self.data_feature_dim

    def _node_sample_indices(self, state: Dict) -> Dict[int, npt.NDArray]:
        """
        Returns, for every node position reachable in ``state``, the indices of
        the training samples that reach it.

        A position is reachable if it is the root or its parent is done. This
        covers existing nodes (done or active) and expandable leaves. The
        samples reaching a position only depend on its (done) ancestors, so
        they are well defined even before the node itself exists. Positions
        that are not reachable are absent from the result.
        """
        X = self.X_train
        indices = {0: np.arange(len(X))}
        # Heap order guarantees that a parent is processed before its children
        for k in range(self.max_nodes):
            if k not in indices or not self._node_is_done(k, state):
                continue
            feature_idx = self.node_env.get_feature(state[k])
            split_value = self.get_split_value(k, state)
            if feature_idx is None or split_value is None:
                continue
            idx = indices[k]
            # feature_idx is 1-based (0 is reserved by the Choice env)
            left = np.asarray(
                self.goes_left(X[idx, feature_idx - 1], split_value, feature_idx),
                dtype=bool,
            )
            for child, child_idx in (
                (self.left_child_idx(k), idx[left]),
                (self.right_child_idx(k), idx[~left]),
            ):
                if child < self.max_nodes:
                    indices[child] = child_idx
        return indices

    def _target_statistics(self, idx: npt.NDArray) -> npt.NDArray:
        """
        Statistics of the targets of the samples ``idx`` (non-empty) appended
        to the sample fraction: the class proportions for classification.
        Overridden by :class:`RegressionTree`.
        """
        counts = np.bincount(self.y_train[idx], minlength=self._n_classes_data)
        return counts / len(idx)

    def _node_data_features(self, state: Dict) -> npt.NDArray:
        """
        Data-aware features of every node position of ``state``, as an array of
        shape ``(max_nodes, data_feature_dim)``.

        For a reachable position ``v`` (see ``_node_sample_indices``)
        with ``n_v`` of the ``N`` training samples:
        ``[n_v / N, target statistics]``, where the target statistics are the
        class proportions ``n_{v,c} / n_v`` for classification. Unreachable
        positions and positions reached by no sample are all zeros.
        """
        features = np.zeros((self.max_nodes, self.data_feature_dim))
        n_total = len(self.X_train)
        for k, idx in self._node_sample_indices(state).items():
            if len(idx) == 0:
                continue
            features[k, 0] = len(idx) / n_total
            features[k, 1:] = self._target_statistics(idx)
        return features

    def states2policy(
        self, states: List[Dict]
    ) -> TensorType["batch", "state_policy_dim"]:
        """
        Converts a batch of states to policy input tensors.

        Shape is [ idle_flag | node_0_block | node_1_block | ... | node_{max_nodes-1}_block ]

        For each node position: [exists, done, active, node_env_policy], followed
        by the data-aware features if ``data_aware_features`` is True (see
        ``_node_data_features``). Plus a global idle flag.

        The conversion is vectorized: the substates of all existing nodes
        across the batch are converted with a single call to
        ``self.node_env.states2policy()``, and the blocks of non-existing
        nodes are pre-filled with the policy encoding of the node source
        state.
        """
        batch_size = len(states)
        node_pdim = self.node_env.policy_input_dim
        # idle_flag + per_node * (exists + done + active + node_policy
        # + data_features)
        per_node_dim = self.per_node_policy_dim
        node_end = 3 + node_pdim

        if self._source_node_policy is None:
            self._source_node_policy = self.node_env.state2policy(self.node_env.source)

        # Node blocks as (batch, max_nodes, per_node_dim), with every node
        # policy slice pre-filled with the source encoding
        blocks = torch.zeros(
            batch_size,
            self.max_nodes,
            per_node_dim,
            dtype=self.float,
            device=self.device,
        )
        blocks[:, :, 3:node_end] = self._source_node_policy

        if self.data_aware_features:
            data_features = np.stack([self._node_data_features(s) for s in states])
            blocks[:, :, node_end:] = torch.as_tensor(
                data_features, dtype=self.float, device=self.device
            )

        # Collect the substates of all existing nodes across the batch. The
        # integer keys of a state are the node indices; string keys
        # ("_active", "_dones", ...) are metadata.
        idle = []
        rows = []
        cols = []
        dones = []
        actives = []
        substates = []
        for i, state in enumerate(states):
            idle.append(1.0 if self._is_idle(state) else 0.0)
            for k in state:
                if isinstance(k, int):
                    rows.append(i)
                    cols.append(k)
                    dones.append(1.0 if self._node_is_done(k, state) else 0.0)
                    actives.append(1.0 if state["_active"] == k else 0.0)
                    substates.append(state[k])

        if rows:
            rows_t = torch.tensor(rows)
            cols_t = torch.tensor(cols)
            blocks[rows_t, cols_t, 0] = 1.0
            blocks[rows_t, cols_t, 1] = torch.tensor(
                dones, dtype=self.float, device=self.device
            )
            blocks[rows_t, cols_t, 2] = torch.tensor(
                actives, dtype=self.float, device=self.device
            )
            blocks[rows_t, cols_t, 3:node_end] = self.node_env.states2policy(substates)

        idle_col = torch.tensor(idle, dtype=self.float, device=self.device).unsqueeze(1)
        return torch.cat(
            [idle_col, blocks.view(batch_size, self.max_nodes * per_node_dim)], dim=1
        )

    def states2proxy(self, states: List[Dict]) -> List[Dict]:
        """
        Prepares a batch of states for the proxy (reward function).

        Returns the states as-is. Subclasses or proxies should handle the tree
        structure interpretation.
        """
        # TODO: implement proper proxy format for decision tree evaluation
        return states

    def state2readable(self, state: Optional[Dict] = None) -> str:
        """Converts a state into a human-readable string."""
        state = self._get_state(state)
        parts = [f"Active: {state['_active']}"]

        for k in range(self.max_nodes):
            if self._node_exists(k, state):
                status = "done" if self._node_is_done(k, state) else "building"
                depth = self.node_depth(k)
                node_str = self.node_env.state2readable(state[k])
                parts.append(f"Node {k} (depth={depth}, status={status}): {node_str}")

        leaves = self._get_expandable_leaves(state)
        if leaves:
            parts.append(f"Expandable: {leaves}")

        return "; ".join(parts)

    def display(self, state: Optional[Dict] = None, ax=None):
        """
        Displays the tree as a graph using networkx with a manual hierarchical
        layout that guarantees True (``<=``) edges route to the left child and
        False (``>``) edges route to the right child, visually.

        Internal (done) nodes show the decision rule: ``feature <= threshold``.
        Leaf positions (children of done nodes that don't exist) are shown as
        ``"Leaf"``. Edges are labelled ``True`` (left / yes) and ``False``
        (right / no).

        Parameters
        ----------
        state : dict, optional
            A state. If None, ``self.state`` is used.
        ax : matplotlib Axes, optional
            Axes to draw on. If None, a new figure is created.

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing the tree plot.
        """
        import matplotlib.pyplot as plt
        import networkx as nx

        state = self._get_state(state)

        G = nx.DiGraph()
        labels = {}
        node_colors = {}
        # Maps networkx node id -> logical BFS index used for layout. For real
        # nodes this is the node's own BFS index; for leaf placeholders it is
        # the BFS index of the missing child slot they represent, which is what
        # positions them correctly left/right under their parent.
        bfs_index_of = {}
        internal_color = "#4a90d9"
        leaf_color = "#90d94a"
        building_color = "#d9a04a"

        # Add done (internal) nodes
        for k in self._get_done_nodes(state):
            G.add_node(k)
            bfs_index_of[k] = k
            feature_idx = self.node_env.get_feature(state[k])
            threshold = self.get_split_value(k, state)
            if feature_idx is not None:
                fname = str(self.node_env.features[feature_idx - 1])
            else:
                fname = "?"
            rule = "<= ?"
            if feature_idx is not None and threshold is not None:
                rule = self.format_split(threshold, feature_idx)
            labels[k] = f"{fname}\n{rule}"
            node_colors[k] = internal_color

        # Add the active (building) node if any
        active = state["_active"]
        if active >= 0 and active not in G:
            G.add_node(active)
            bfs_index_of[active] = active
            feature_idx = self.node_env.get_feature(state[active])
            threshold = self.get_split_value(active, state)
            fname = "?"
            if feature_idx is not None:
                fname = str(self.node_env.features[feature_idx - 1])
            rule = "<= ?"
            if feature_idx is not None and threshold is not None:
                rule = self.format_split(threshold, feature_idx)
            labels[active] = f"{fname}\n{rule}\n(building)"
            node_colors[active] = building_color

        # Add leaf placeholders (children of done nodes that don't exist)
        leaf_id = self.max_nodes  # use ids beyond max_nodes for leaf placeholders
        for k in self._get_done_nodes(state):
            for child in (self.left_child_idx(k), self.right_child_idx(k)):
                is_left = child == self.left_child_idx(k)
                if not self._node_exists(child, state):
                    G.add_node(leaf_id)
                    bfs_index_of[leaf_id] = child
                    labels[leaf_id] = "Leaf"
                    node_colors[leaf_id] = leaf_color
                    G.add_edge(k, leaf_id, label="True" if is_left else "False")
                    leaf_id += 1
                else:
                    G.add_edge(k, child, label="True" if is_left else "False")

        # Also connect active node to its parent if applicable
        if active >= 0 and active > 0:
            p = self.parent_idx(active)
            if p in G and not G.has_edge(p, active):
                is_left = active == self.left_child_idx(p)
                G.add_edge(p, active, label="True" if is_left else "False")

        if len(G.nodes) == 0:
            print("Empty tree — no nodes to display.")
            return None

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(max(6, 2 * len(G.nodes)), 6))
        else:
            fig = ax.get_figure()

        # Manual hierarchical layout: x is determined by the BFS index within
        # the node's depth level, so lower-index (left) children always sit to
        # the left of their right sibling. This is necessary because
        # graphviz_layout does not guarantee semantic left/right ordering.
        pos = {}
        for node_id, bfs_idx in bfs_index_of.items():
            depth = self.node_depth(bfs_idx)
            pos_in_level = bfs_idx - (2**depth - 1)
            slot_width = 2 ** (self.max_depth - depth)
            x = (pos_in_level + 0.5) * slot_width
            y = -depth
            pos[node_id] = (x, y)

        node_list = list(G.nodes)
        color_list = [node_colors[n] for n in node_list]

        nx.draw(
            G,
            pos,
            ax=ax,
            nodelist=node_list,
            labels=labels,
            with_labels=True,
            node_color=color_list,
            node_size=2500,
            font_size=8,
            font_weight="bold",
            arrows=True,
            arrowsize=15,
            edgecolors="black",
            linewidths=1.0,
        )
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(
            G, pos, edge_labels=edge_labels, ax=ax, font_size=7
        )

        ax.set_title("Decision Tree", fontsize=12)
        plt.tight_layout()
        return fig

    def readable2state(self, readable: str) -> Dict:
        """Converts a readable string back to a state."""
        # TODO: implement proper parsing
        raise NotImplementedError("readable2state not yet implemented for Tree")

    @staticmethod
    def equal(state_x, state_y) -> bool:
        """
        Checks whether two Tree states are equal, using approximate comparison
        for floating-point threshold values.

        The threshold rescale/unrescale roundtrip introduces floating-point errors
        of order ~1e-16 per operation. When same-feature ancestor chains create
        tight threshold bounds (small spans), the error is amplified by 1/span
        and can reach ~1e-12 at depth 3 or ~1e-10 at deeper trees. This override
        uses atol=1e-8 to absorb these errors with margin, while remaining far
        below any meaningful threshold difference.
        """
        return GFlowNetEnv.isclose(state_x, state_y, rtol=0.0, atol=1e-8)

    def is_source(self, state: Optional[Dict] = None) -> bool:
        """Returns True if the state is the source (empty tree, idle)."""
        state = self._get_state(state)
        if state["_active"] != -1:
            return False
        if any(d == 1 for d in state["_dones"]):
            return False
        for k in range(self.max_nodes):
            if k in state:
                return False
        return True

    # =========================================================================
    # Evaluation: train/test accuracy of sampled trees
    # =========================================================================

    def _route_samples(self, state: Dict, X: npt.NDArray) -> Dict[int, List[int]]:
        """
        Routes each row of ``X`` through the tree ``state`` and returns a mapping
        ``leaf_node_index -> list of sample row indices`` that reach it.

        A "leaf" of the current tree is any position that is reachable from the
        root but whose sub-env is not done (either the root has no node yet, or
        an internal done node's child that does not exist / is not done).
        """
        leaf_samples: Dict[int, List[int]] = {}
        for i, x in enumerate(X):
            k = 0
            while self._node_is_done(k, state):
                feature_idx = self.node_env.get_feature(state[k])
                threshold = self.get_split_value(k, state)
                if feature_idx is None or threshold is None:
                    break
                # feature_idx is 1-based (0 is reserved by the Choice env)
                if self.goes_left(x[feature_idx - 1], threshold, feature_idx):
                    k = self.left_child_idx(k)
                else:
                    k = self.right_child_idx(k)
            leaf_samples.setdefault(k, []).append(i)
        return leaf_samples

    def _sample_leaf_dirichlet(
        self,
        state: Dict,
        alpha: npt.NDArray,
        n_classes: int,
        rng: np.random.Generator,
    ) -> Dict[int, npt.NDArray]:
        """
        Draws a posterior-predictive Dirichlet sample of the class probabilities
        at every leaf of ``state``, using routing on ``self.X_train``.

        For each leaf reached by some training sample with class counts ``c``,
        the returned probability vector is a draw from ``Dirichlet(alpha + c)``.
        For leaves that no training sample reaches, the prior ``Dirichlet(alpha)``
        is used (still a proper sample — not just the prior mean).
        """
        leaf_samples = self._route_samples(state, self.X_train)
        probs: Dict[int, npt.NDArray] = {}
        for k, idx in leaf_samples.items():
            counts = np.bincount(self.y_train[idx], minlength=n_classes).astype(float)
            probs[k] = rng.dirichlet(alpha + counts)
        return probs

    def _predict_proba(
        self,
        state: Dict,
        leaf_probs: Dict[int, npt.NDArray],
        X: npt.NDArray,
        n_classes: int,
    ) -> npt.NDArray:
        """
        Returns a ``(n_samples, n_classes)`` matrix of class probabilities for
        ``X`` routed through ``state`` with leaf probabilities ``leaf_probs``.

        Samples landing at a leaf never visited during training (i.e. absent
        from ``leaf_probs``) get a uniform prediction.
        """
        leaf_samples = self._route_samples(state, X)
        proba = np.full((len(X), n_classes), 1.0 / n_classes, dtype=float)
        for k, idx in leaf_samples.items():
            if k in leaf_probs:
                proba[idx] = leaf_probs[k]
        return proba

    @staticmethod
    def _compute_tree_scores(proba: npt.NDArray, y: npt.NDArray) -> Dict[str, float]:
        """
        Given a ``(n_trees, n_samples, n_classes)`` tensor of predicted
        probabilities and the target vector, returns:

        - ``mean_tree_acc`` / ``mean_tree_bac``: mean of per-tree scores
          (each tree's prediction is ``argmax`` over classes).
        - ``forest_acc`` / ``forest_bac``: score of the ensemble prediction
          obtained by averaging probabilities across trees, then ``argmax``.
          This is the Bayesian-posterior ensemble (correct for multi-class;
          equivalent to majority vote for binary with symmetric priors).
        """
        per_tree = np.argmax(proba, axis=-1)  # (n_trees, n_samples)
        mean_tree_acc = float(
            np.mean([accuracy_score(y, per_tree[i]) for i in range(per_tree.shape[0])])
        )
        mean_tree_bac = float(
            np.mean(
                [
                    balanced_accuracy_score(y, per_tree[i])
                    for i in range(per_tree.shape[0])
                ]
            )
        )
        forest_pred = np.argmax(proba.mean(axis=0), axis=-1)  # (n_samples,)
        forest_acc = float(accuracy_score(y, forest_pred))
        forest_bac = float(balanced_accuracy_score(y, forest_pred))
        return {
            "mean_tree_acc": mean_tree_acc,
            "mean_tree_bac": mean_tree_bac,
            "forest_acc": forest_acc,
            "forest_bac": forest_bac,
        }

    def test(
        self,
        samples: List[Dict],
        alpha: Optional[npt.NDArray] = None,
        alpha_value: float = 1.0,
        top_k_trees: int = 0,
        plot_top_k: bool = True,
        seed: Optional[int] = None,
        log_posteriors: Optional[npt.NDArray] = None,
    ) -> Dict[str, object]:
        """
        Evaluates a batch of sampled terminating trees.

        The procedure mirrors the legacy ``Tree.test`` (``tree_acc.py``):

        1. For each sampled tree, draw one posterior-predictive sample of the
           per-leaf class probabilities from ``Dirichlet(alpha + train_counts)``.
        2. Compute class-probability predictions for ``X_train`` (and
           ``X_test`` if available).
        3. Compute, for each split:

           - ``mean_tree_acc`` / ``mean_tree_bac``: per-tree scores averaged
             over the ensemble.
           - ``forest_acc`` / ``forest_bac``: accuracy of the ensembled
             (probability-averaged) forest prediction.

        4. If ``top_k_trees > 0``, rank the trees by log-posterior (if
           ``log_posteriors`` is given, as in the DT-GFN paper) or else by
           train accuracy, and additionally report metrics on the top-k subset
           and on the top-1 tree. Optionally plot these top trees with
           ``self.display``.

        Parameters
        ----------
        samples : list of dict
            Terminating tree states sampled from the policy.
        alpha : np.ndarray, optional
            Dirichlet concentration vector of length ``n_classes``. If None,
            uses a uniform ``alpha_value`` on each class.
        alpha_value : float
            Value used when ``alpha`` is None.
        top_k_trees : int
            If > 0, additionally report top-k and top-1 metrics and plots.
        plot_top_k : bool
            If True and ``top_k_trees > 0``, include figures of the top-k
            trees in the returned ``figs`` dict (uses ``self.display``).
        seed : int, optional
            RNG seed for the Dirichlet draws (reproducibility).
        log_posteriors : np.ndarray, optional
            Log-posterior of each tree in ``samples`` (e.g. the value of the
            tree proxy). If given, the top-k and top-1 trees are those with the
            highest log-posterior, and ``mean_log_posterior`` and
            ``top_1_log_posterior`` are reported. If None, the trees are ranked
            by train accuracy.

        Returns
        -------
        dict
            ``{"metrics": {...}, "figs": {...}}``.
        """
        if not samples:
            return {"metrics": {}, "figs": {}}
        if self.X_train is None or self.y_train is None:
            return {"metrics": {}, "figs": {}}

        # Accept both a tensor-like and a plain list of dict states
        if isinstance(samples, torch.Tensor):
            samples = list(samples)
        states: List[Dict] = list(samples)
        n_states = len(states)

        n_classes = int(max(np.max(self.y_train) + 1, len(np.unique(self.y_train))))
        if alpha is None:
            alpha = np.ones(n_classes, dtype=float) * alpha_value
        else:
            alpha = np.asarray(alpha, dtype=float)

        rng = np.random.default_rng(seed)

        # --- Per-state Dirichlet draw of leaf probabilities (from train data) ---
        leaf_probs_list = [
            self._sample_leaf_dirichlet(s, alpha, n_classes, rng) for s in states
        ]

        # --- Train probabilities / scores ---
        train_proba = np.stack(
            [
                self._predict_proba(
                    states[i], leaf_probs_list[i], self.X_train, n_classes
                )
                for i in range(n_states)
            ],
            axis=0,
        )  # (n_states, n_train, n_classes)
        train_scores = Tree._compute_tree_scores(train_proba, self.y_train)

        result_metrics: Dict[str, float] = {
            "mean_n_nodes": float(np.mean([sum(s["_dones"]) for s in states]))
        }
        for key, val in train_scores.items():
            result_metrics[f"train_{key}"] = val
        if log_posteriors is not None:
            log_posteriors = np.asarray(log_posteriors, dtype=float).reshape(-1)
            if len(log_posteriors) != n_states:
                raise ValueError(
                    f"log_posteriors has {len(log_posteriors)} values for "
                    f"{n_states} trees."
                )
            result_metrics["mean_log_posterior"] = float(np.mean(log_posteriors))

        # --- Top-k ranking by log-posterior (paper protocol) or train accuracy ---
        top_k_indices = None
        figs: Dict[str, object] = {}
        if top_k_trees > 0 and n_states > 0:
            top_k_trees_eff = min(top_k_trees, n_states)
            per_tree_train = np.argmax(train_proba, axis=-1)
            per_tree_acc = np.array(
                [
                    accuracy_score(self.y_train, per_tree_train[i])
                    for i in range(n_states)
                ]
            )
            if log_posteriors is not None:
                order = np.argsort(-log_posteriors, kind="stable")
            else:
                order = np.argsort(-per_tree_acc, kind="stable")
            top_k_indices = order[:top_k_trees_eff]

            top_k_scores = Tree._compute_tree_scores(
                train_proba[top_k_indices], self.y_train
            )
            for key, val in top_k_scores.items():
                result_metrics[f"train_top_k_{key}"] = val

            top_1_idx = int(top_k_indices[0])
            result_metrics["train_top_1_acc"] = float(per_tree_acc[top_1_idx])
            result_metrics["train_top_1_bac"] = float(
                balanced_accuracy_score(self.y_train, per_tree_train[top_1_idx])
            )
            if log_posteriors is not None:
                result_metrics["top_1_log_posterior"] = float(log_posteriors[top_1_idx])

            # Plot top-k trees. display() works unchanged: it reads _dones and
            # per-node substates that are unmodified by the Dirichlet draw.
            if plot_top_k:
                for rank, idx in enumerate(top_k_indices):
                    try:
                        fig = self.display(state=states[int(idx)])
                    except Exception:
                        fig = None
                    if fig is not None:
                        name = f"top_{rank + 1}_tree_acc_{per_tree_acc[int(idx)]:.4f}"
                        if log_posteriors is not None:
                            name += f"_logpost_{log_posteriors[int(idx)]:.1f}"
                        figs[name] = fig

        # --- Test split, if available ---
        if self.X_test is not None and self.y_test is not None:
            if np.array_equal(np.unique(self.y_test), np.unique(self.y_train)):
                test_proba = np.stack(
                    [
                        self._predict_proba(
                            states[i], leaf_probs_list[i], self.X_test, n_classes
                        )
                        for i in range(n_states)
                    ],
                    axis=0,
                )
                test_scores = Tree._compute_tree_scores(test_proba, self.y_test)
                for key, val in test_scores.items():
                    result_metrics[f"test_{key}"] = val

                if top_k_indices is not None:
                    top_k_scores = Tree._compute_tree_scores(
                        test_proba[top_k_indices], self.y_test
                    )
                    for key, val in top_k_scores.items():
                        result_metrics[f"test_top_k_{key}"] = val

                    top_1_pred = np.argmax(test_proba[top_1_idx], axis=-1)
                    result_metrics["test_top_1_acc"] = float(
                        accuracy_score(self.y_test, top_1_pred)
                    )
                    result_metrics["test_top_1_bac"] = float(
                        balanced_accuracy_score(self.y_test, top_1_pred)
                    )

        return {"metrics": result_metrics, "figs": figs}

    # =========================================================================
    # State management
    # =========================================================================

    def set_state(self, state: Dict, done: Optional[bool] = False):
        """
        Sets the environment state and done flag.

        Bypasses CompositeBase's subenv iteration since tree nodes are dynamic.
        Publishes the threshold-bound constraints corresponding to the new
        state on the shared ``node_env``.
        """
        GFlowNetEnv.set_state(self, state, done)
        self._apply_constraints(state=self.state)
        return self

    def copy_state(self, state: Dict) -> Dict:
        """
        Structured copy of a tree state, replacing the generic deepcopy of the
        base class.

        A tree state consists of integer keys (the node substates, copied via
        ``node_env.copy_state``), the ``_dones`` list, and scalar metadata
        (``_active``, ``_envs_unique``).
        """
        new = {}
        for k, v in state.items():
            if isinstance(k, int):
                new[k] = self.node_env.copy_state(v)
            elif isinstance(v, list):
                new[k] = list(v)
            else:
                new[k] = v
        return new

    def reset(self, env_id: Union[int, str] = None):
        """Resets the tree to the empty source state."""
        self.node_env.reset()
        self.state = self.copy_state(self.source)
        self.done = False
        self.n_actions = 0
        self.id = str(uuid.uuid4()) if env_id is None else env_id
        # Clear any stale threshold bounds left on the shared node_env.
        self.node_env.clear_threshold_bounds()
        return self

    # =========================================================================
    # Policy output structure
    # =========================================================================

    def get_policy_output(
        self, params: Optional[list] = None
    ) -> TensorType["policy_output_dim"]:
        """
        Defines the structure of the policy output.

        The output is: [node_env_policy_output | meta_action_logits].
        Meta-action logits cover ``max_nodes`` toggle actions + 1 EOS.
        """
        if params is not None and len(params) > 0:
            node_po = self.node_env.get_policy_output(params[0])
        else:
            node_po = self.node_env.get_policy_output(None)
        meta_po = torch.zeros(
            self.n_meta_actions, device=node_po.device, dtype=node_po.dtype
        )
        return torch.cat([node_po, meta_po])

    def _get_policy_outputs_for_meta(
        self,
        policy_outputs: TensorType["n_states", "policy_output_dim"],
    ) -> TensorType["n_states", "n_meta_actions"]:
        """Extracts meta-action policy outputs (last ``n_meta_actions`` columns)."""
        return policy_outputs[:, -self.n_meta_actions :]

    # =========================================================================
    # Batch sampling and log-probabilities
    # =========================================================================

    def sample_actions_batch(
        self,
        policy_outputs: TensorType["n_states", "policy_output_dim"],
        mask: Optional[TensorType["n_states", "mask_dim"]] = None,
        states_from: List[Dict] = None,  # states originating the actions
        is_backward: Optional[bool] = False,
        random_action_prob: Optional[float] = 0.0,
        temperature_logits: Optional[float] = 1.0,
    ) -> List[Tuple]:
        """
        Samples a batch of actions from policy outputs with n_states = batch size.

        Routes each state to either meta-action sampling (toggles or EOS) or node
        env sampling (delegated to node_env).

        With policy output: [node_env_policy_output | meta_action_logits]
        And mask: [META SECTION | NODE SECTION]
        TODO: Put mask and policy output in same order (meta, node) and adapt code
        accordingly
        """
        n_states = policy_outputs.shape[0]

        # Step 1: Determine mode -> building iff node section has any valid (False) entry
        is_building = ~mask[:, self.n_meta_actions :].all(
            dim=1
        )  # is_building has shape [n_states]
        actions = [None] * n_states

        # Step 2a: Building-mode states -> delegate to node env
        building_idx = torch.where(is_building)[0]
        if len(building_idx) > 0:
            building_po = self._get_policy_outputs_of_env_unique(  # building_po shape is [n_building, node_env.policy_output_dim]
                policy_outputs[building_idx],
                0,  # policy_outputs[building_idx] shape is [n_building, policy_output_dim]
            )
            subenv_masks = self._unformat_mask_building(mask[building_idx])

            substates = []
            for i in building_idx.tolist():
                # extract each states active substate
                active = states_from[i]["_active"]
                substates.append(states_from[i][active])

            # Pass to subenv, which returns subenv actions
            subenv_actions = self.node_env.sample_actions_batch(
                building_po,
                subenv_masks,
                substates,
                is_backward,
                random_action_prob,
                temperature_logits,
            )

            # fill in subenv part of actions list
            for j, i in enumerate(building_idx.tolist()):
                actions[i] = self._pad_action(subenv_actions[j], 0)

        # Step 2b: Meta-action states
        meta_idx = torch.where(~is_building)[0]  # Meta mode if it is not building
        if len(meta_idx) > 0:
            meta_mask = self._unformat_mask_meta(mask[meta_idx])  # Get masks

            # States where no meta-action is valid (e.g. the tree is already done)
            # cannot be sampled from, because softmax over an all -inf logits vector.
            # Instead return a dummy EOS action which will then be rejected as invalid by
            # step() / step_backwards().
            all_invalid = meta_mask.all(
                dim=1
            )  # True if there is no valid action remaining (tree is done)
            for j in torch.where(all_invalid)[0].tolist():
                actions[meta_idx[j].item()] = (
                    self.eos  # Dummy EOS action that will have no impact in step
                )

            # States where there are possible meta actions to perform
            sample_idx = meta_idx[~all_invalid]
            if len(sample_idx) > 0:
                meta_po = self._get_policy_outputs_for_meta(policy_outputs[sample_idx])
                meta_mask = meta_mask[~all_invalid]

                # Set all invalid actions to -inf, mask = True for actions
                # that are invalid and therefore have to be masked
                logits = meta_po.clone()
                logits[meta_mask] = -float("inf")
                logits = logits / temperature_logits

                # Random action injection
                if random_action_prob > 0.0:
                    do_random = (
                        torch.bernoulli(
                            torch.full(
                                (len(sample_idx),),
                                random_action_prob,
                                device=self.device,
                            )
                        )
                        .bool()
                        .to(self.device)
                    )
                    # If do random action, replace logits by uniform values and again mask invalide actions
                    if do_random.any():
                        uniform = torch.zeros_like(logits[do_random])
                        uniform[meta_mask[do_random]] = -float("inf")
                        logits[do_random] = uniform

                probs = torch.softmax(logits, dim=1)
                sampled = torch.multinomial(probs, 1).squeeze(1)

                for j, i in enumerate(sample_idx.tolist()):
                    k = sampled[j].item()
                    if k == self.max_nodes:
                        actions[i] = self.eos
                    else:
                        actions[i] = self._pad_action((k,), -1)

        return actions

    def get_logprobs(
        self,
        policy_outputs: TensorType["n_states", "policy_output_dim"],
        actions: Union[List, TensorType["n_states", "action_dim"]],
        mask: TensorType["n_states", "mask_dim"],
        states_from: List[Dict],
        is_backward: bool,
    ) -> TensorType["batch_size"]:
        """
        Computes log probabilities of actions given policy outputs.

        Routes each state to node env or meta-action log-prob computation.
        """
        actions = tfloat(actions, float_type=self.float, device=self.device)
        n_states = policy_outputs.shape[0]

        # Determine mode: building iff node section has any valid (False) entry
        is_building = ~mask[:, self.n_meta_actions :].all(dim=1)
        logprobs = torch.empty(n_states, dtype=self.float, device=self.device)

        # --- Building mode ---
        building_idx = torch.where(is_building)[0]
        if len(building_idx) > 0:
            building_po = self._get_policy_outputs_of_env_unique(
                policy_outputs[building_idx], 0
            )
            subenv_masks = self._unformat_mask_building(mask[building_idx])
            substates = []
            for i in building_idx.tolist():
                active = states_from[i]["_active"]
                substates.append(states_from[i][active])

            subenv_actions = self._depad_action_batch(actions[building_idx], 0)

            logprobs[building_idx] = self.node_env.get_logprobs(
                building_po, subenv_actions, subenv_masks, substates, is_backward
            )

        # --- Meta-action mode ---
        meta_idx = torch.where(~is_building)[0]
        if len(meta_idx) > 0:
            meta_po = self._get_policy_outputs_for_meta(policy_outputs[meta_idx])
            meta_mask = self._unformat_mask_meta(mask[meta_idx])

            logits = meta_po.clone()
            logits[meta_mask] = -float("inf")
            log_probs = torch.log_softmax(logits, dim=1)

            # Extract the action index: second element of the action tuple
            action_indices = actions[meta_idx, 1].long()
            # Map -1 (EOS target) to the last position (max_nodes)
            action_indices = action_indices.clone()
            action_indices[action_indices == -1] = self.max_nodes

            logprobs[meta_idx] = log_probs.gather(
                1, action_indices.unsqueeze(1)
            ).squeeze(1)

        return logprobs

    # =========================================================================
    # TODO: Action utilities
    # =========================================================================

    def action2representative(self, action: Tuple) -> Tuple:
        """
        Replaces the subenv part of a node env action by its representative.
        Meta-actions are returned as-is.
        """
        idx_unique = action[0]
        if idx_unique == -1:
            return action
        action_subenv = self._depad_action(action, idx_unique)
        representative = self.node_env.action2representative(action_subenv)
        return self._pad_action(representative, idx_unique)
