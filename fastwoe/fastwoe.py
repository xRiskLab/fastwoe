"""fastwoe.py."""

import contextlib
import warnings
from collections import Counter
from typing import Any, Optional, Union, cast

import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import has_fit_parameter

from .fastwoe_conditional import ConditionalWoeMixin
from .fastwoe_multiclass import MulticlassWoeMixin
from .fastwoe_piecewise import PiecewiseWoeMixin
from .metrics import _iv_chi2_test, _iv_standard_error, somersd_se, somersd_yx


def _bin_labels(edges) -> list[str]:
    """Interval labels for the bins between ``edges``: (-∞, e1], (e1, e2], ..., (ek, ∞).

    The labels are the categories the encoder groups on, so two bins must never
    share one. Edges are shown with one decimal, as before, unless that makes
    two labels equal (close edges, or a feature measured in small decimals such
    as a rate); then with as many decimals as it takes to tell every bin apart.
    """
    edges = np.asarray(edges, dtype=float)
    n_bins = len(edges) - 1

    def labels(fmt: str) -> list[str]:
        out = []
        for i in range(n_bins):
            if i == 0:
                out.append(f"(-∞, {edges[1]:{fmt}}]")
            elif i == n_bins - 1:
                out.append(f"({edges[i]:{fmt}}, ∞)")
            else:
                out.append(f"({edges[i]:{fmt}}, {edges[i + 1]:{fmt}}]")
        return out

    for decimals in range(1, 16):
        candidate = labels(f".{decimals}f")
        if len(set(candidate)) == n_bins:
            return candidate
    candidate = labels(".17g")  # shortest exact form; equal only if the edges are
    if len(set(candidate)) == n_bins:
        return candidate
    return [f"{label} #{i}" for i, label in enumerate(candidate)]


class WoePreprocessor(BaseEstimator, TransformerMixin):
    """Preprocess high-cardinality categorical features for stable WOE encoding.

    Controls cardinality by keeping top categories and grouping rare ones.
    """

    def __init__(self, max_categories=None, top_p=0.95, min_count=10, other_token="__other__"):
        """Configure how categories are kept or grouped.

        Parameters
        ----------
        max_categories : int, optional
            Maximum number of categories to keep per feature
        top_p : float, default=0.95
            Keep categories that cover top_p% of cumulative frequency
        min_count : int, default=10
            Minimum count required for a category to be kept
        other_token : str, default="__other__"
            Token for grouping rare categories

        """
        assert max_categories or top_p, "Set either `max_categories` or `top_p`"
        self.max_categories = max_categories
        self.top_p = top_p
        self.min_count = min_count
        self.other_token = other_token
        self.category_maps: dict[str, set] = {}
        self.cat_features_: Optional[list[str]] = None

    # pylint: disable=invalid-name, unused-argument
    def fit(self, X: pd.DataFrame, y=None, cat_features: Union[list[str], None] = None):
        """Fit the preprocessor to identify top categories."""
        if cat_features is not None:
            self.cat_features_ = cat_features
        else:
            numeric_cols: Any = X.select_dtypes(include=["object", "category"])
            if hasattr(numeric_cols, "columns"):
                self.cat_features_ = numeric_cols.columns.tolist()
            else:
                self.cat_features_ = []

        assert self.cat_features_ is not None
        for col in self.cat_features_:
            vc = X[col].astype(str).value_counts(dropna=False).sort_values(ascending=False)
            original_cats = len(vc)

            # Skip filtering if the number of categories is ≤ 2
            if original_cats <= 2:
                self.category_maps[col] = set(vc.index.tolist())
                continue

            # Apply min_count filter
            vc_filtered = vc[vc >= self.min_count]
            # Type assertion: vc[vc >= self.min_count] returns a Series
            assert isinstance(vc_filtered, pd.Series), "vc_filtered should be a Series"

            # Fallback: if ALL categories are below min_count, keep the most frequent
            if vc_filtered.empty:
                top_cats = [vc.idxmax()]
            elif self.top_p is not None:
                # Calculate cumulative as percentage of ORIGINAL total
                cumulative: pd.Series = vc_filtered.cumsum() / vc.sum()
                top_cats = cumulative[cumulative <= self.top_p].index.tolist() or [
                    vc_filtered.idxmax()
                ]
            else:
                if self.max_categories is None:
                    raise ValueError("max_categories must be set when top_p is None")
                nlargest_result = vc_filtered.nlargest(self.max_categories)
                top_cats = list(nlargest_result.index)

            self.category_maps[col] = set(top_cats)

        return self

    # pylint: disable=invalid-name
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform by replacing rare categories with other_token."""
        X_ = X.copy()
        if self.cat_features_ is None:
            return X_
        for col in self.cat_features_:
            if col in X_.columns:
                allowed = self.category_maps[col]
                X_[col] = (
                    X_[col]
                    .astype(str)
                    .apply(lambda x, allowed=allowed: x if x in allowed else self.other_token)
                )
        return X_

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        """Fit and transform in one step."""
        cat_features = fit_params.get("cat_features", None)
        result = self.fit(X, y, cat_features).transform(X)
        return pd.DataFrame(result)

    def get_category_mapping(self) -> dict:
        """Get mapping of kept categories per feature."""
        return self.category_maps

    def get_reduction_summary(self, X: pd.DataFrame) -> pd.DataFrame:  # pylint: disable=invalid-name
        """Get summary of cardinality reduction per feature."""
        summary: list[dict[str, Any]] = []
        if self.cat_features_ is None:
            return pd.DataFrame(summary)
        for col in self.cat_features_:
            if col in X.columns:
                original_cats = X[col].nunique()
                kept_cats = len(self.category_maps[col])
                summary.append(
                    {
                        "feature": col,
                        "original_categories": original_cats,
                        "kept_categories": kept_cats,
                        "reduction_pct": (1 - kept_cats / original_cats) * 100,
                    }
                )
        return pd.DataFrame(summary)


class FastWoe(PiecewiseWoeMixin, MulticlassWoeMixin, ConditionalWoeMixin):  # pylint: disable=invalid-name
    """Fast Weight of Evidence (WOE) Encoder using scikit-learn's TargetEncoder.

    Stores mapping tables for each categorical feature, including:
    - Category value
    - Number of observations (count)
    - Average target (event rate)
    - WOE value
    - Feature-level statistics (Gini, IV, etc.)

    Parameters
    ----------
    encoder_kwargs : dict, optional
        Additional keyword arguments for scikit-learn TargetEncoder.
    random_state : int, optional
        Random state for reproducibility.
    binner_kwargs : dict, optional
        Additional keyword arguments for KBinsDiscretizer (when binning_method="kbins").
    warn_on_numerical : bool, default=False
        Whether to warn when numerical features are automatically binned.
    numerical_threshold : int, default=20
        Minimum number of unique values to trigger binning for numerical features.
    binning_method : str, default="tree"
        Method for binning numerical features. Options:
        - "tree": Use decision tree-based binning (default, optimized for credit scoring)
        - "kbins": Use KBinsDiscretizer
        - "faiss_kmeans": Use FAISS KMeans clustering for binning
    tree_estimator : estimator object, optional
        Custom tree estimator for binning (when binning_method="tree").
        Must implement fit() and have a tree_ attribute. Default: DecisionTreeClassifier.
    tree_kwargs : dict, optional
        Additional keyword arguments for the tree estimator.
    faiss_kwargs : dict, optional
        Additional keyword arguments for FAISS KMeans (when binning_method="faiss_kmeans").
    unseen : {"warn", "prior", "raise"}, default="warn"
        How transform() treats categories absent from the fitted mapping,
        including missing values when the training data had none.
    special_codes : list or dict, optional
        Values of a numerical feature that mean something other than their
        number (e.g. -999 for "no record"). They are kept out of the binning,
        so they cannot move the split points, and get a bin of their own with
        its own WOE, standard error and IV contribution, like "Missing".
        A list applies to every numerical feature FastWoe bins and gives one
        bin, "Special". A dict maps feature names to a list (one "Special" bin)
        or to {name: values} (one bin per name, "Special: name"). Bins are
        ordered intervals, then special bins, then "Missing". Categorical
        features need none: each value is its own category already.
    conditional : bool, default=False
        Use conditional WOE (Good's chain rule): each feature's weight is
        measured within the population selected by the features before it,
        so correlated features are not double-counted. Binary targets only.
        transform(), predict_proba(), predict_ci() and get_mapping() then use
        the conditional weights.
    conditional_order : list of str, optional
        Conditioning order when conditional=True. Defaults to the column order
        of X at fit time. Order changes how weight is attributed across
        features, not the total score (except where cells fall back).
    conditional_min_count : int, default=30
        Minimum observations of each class (bads and goods) in a cell and in
        the group it is conditioned within. Thinner cells fall back to the
        marginal weight and are recorded in conditional_fallbacks_.

    Attributes:
    ----------
    mappings_ : dict
        Per-feature mapping DataFrames with WOE info.
    encoders_ : dict
        Fitted TargetEncoder per feature.
    feature_stats_ : dict
        Per-feature statistics (Gini, IV, etc.).
    y_prior_ : float
        Mean target in fit data.

    """

    def __init__(
        self,
        encoder_kwargs=None,
        random_state=42,
        binner_kwargs=None,
        warn_on_numerical=False,
        numerical_threshold=20,
        binning_method="tree",  # Changed default to 'tree' for version 0.1.4
        tree_estimator=None,
        tree_kwargs=None,
        faiss_kwargs=None,
        monotonic_cst=None,
        unseen="warn",
        conditional=False,
        conditional_order=None,
        conditional_min_count=30,
        special_codes=None,
    ):
        """Configure the encoder; parameters are described in the class docstring."""
        super().__init__()
        # Set up encoder kwargs - will be updated in fit() based on target type
        default_kwargs: dict[str, Any] = {"smooth": 1e-5}
        if encoder_kwargs is None:
            self.encoder_kwargs: dict[str, Any] = default_kwargs
        else:
            # Merge user kwargs with defaults
            self.encoder_kwargs = {**default_kwargs, **encoder_kwargs}

        # Multiclass support: one-vs-rest WOE encoding for multiclass targets

        # Binning method configuration
        if binning_method not in ["kbins", "tree", "faiss_kmeans"]:
            raise ValueError("binning_method must be 'kbins', 'tree', or 'faiss_kmeans'")
        self.binning_method = binning_method

        # Tree estimator configuration
        # Will be set during fit() based on target type
        self.tree_estimator = tree_estimator

        # Unified binner kwargs - interpret based on binning_method
        self._setup_binner_kwargs(
            binning_method, binner_kwargs, tree_kwargs, faiss_kwargs, random_state
        )

        self.warn_on_numerical = warn_on_numerical
        self.numerical_threshold = (
            numerical_threshold  # Apply binning if unique values >= threshold
        )

        self.random_state = random_state

        # Monotonic constraints: dict mapping feature names to constraint values
        # 1 = increasing, -1 = decreasing, 0 = no constraint
        if monotonic_cst is not None and not isinstance(monotonic_cst, dict):
            raise TypeError("monotonic_cst must be a dictionary")
        self.monotonic_cst = monotonic_cst if monotonic_cst is not None else {}

        # Special codes: values of a numerical feature kept out of its bins, each
        # group getting a bin of its own (as optbinning's special_codes)
        if special_codes is not None and not isinstance(
            special_codes, (list, tuple, set, np.ndarray, dict)
        ):
            raise TypeError(
                "special_codes must be a list of values or a dict mapping feature names to "
                "a list of values or to {name: values}"
            )
        self.special_codes = special_codes

        # Validate monotonic constraints
        if self.monotonic_cst:
            for feature, constraint in self.monotonic_cst.items():
                if not isinstance(feature, str):
                    raise TypeError(
                        f"Feature names in monotonic_cst must be strings, got {type(feature).__name__}"
                    )
                if not isinstance(constraint, int):
                    raise TypeError(
                        f"Constraint values must be integers, got {type(constraint).__name__} for feature '{feature}'"
                    )
                if constraint not in [-1, 0, 1]:
                    raise ValueError(
                        f"Constraint value must be -1, 0, or 1, got {constraint} for feature '{feature}'"
                    )

            # Warn if monotonic constraints specified with non-tree binning method
            if binning_method != "tree":
                warnings.warn(
                    f"Monotonic constraints specified but binning_method='{binning_method}'. "
                    f"Monotonic constraints only work with binning_method='tree' and will be ignored "
                    f"for other methods. Consider using binning_method='tree' for monotonic constraints.",
                    UserWarning,
                    stacklevel=2,
                )

        # How transform() treats a category absent from the fitted mapping:
        # an unseen level, or a missing value when the training data had none.
        if unseen not in ("warn", "prior", "raise"):
            raise ValueError(f"unseen must be 'warn', 'prior' or 'raise', got {unseen!r}")
        self.unseen = unseen

        self.conditional = bool(conditional)
        self.conditional_order = None if conditional_order is None else list(conditional_order)
        if conditional_min_count < 1:
            raise ValueError("conditional_min_count must be at least 1")
        self.conditional_min_count = int(conditional_min_count)

        self.encoders_: dict[str, Any] = {}
        self.mappings_: dict[str, pd.DataFrame] = {}
        self.feature_stats_: dict[str, dict[str, Any]] = {}
        self.binners_: dict[str, Any] = {}  # Store fitted binners for numerical features
        self.binning_info_: dict[str, dict[str, Any]] = {}  # Store binning summary info
        self.y_prior_: Optional[Union[float, dict[Any, float]]] = None
        self.odds_prior_: Optional[float] = None
        self.is_fitted_: bool = False
        self.is_continuous_target: Optional[bool] = None
        self.is_binary_target: Optional[bool] = None
        # {column: {category: count}} for the most recent transform()
        self.unseen_counts_: dict[str, dict[Any, int]] = {}

    def _setup_binner_kwargs(
        self, binning_method, binner_kwargs, tree_kwargs, faiss_kwargs, random_state
    ):
        """Setup binner kwargs based on the binning method, with backward compatibility."""
        if binning_method == "faiss_kmeans":
            # FAISS KMeans parameters
            default_kwargs = {
                "k": 5,
                "niter": 20,
                "verbose": False,
                "gpu": False,
            }
            # Use faiss_kwargs if provided, otherwise use binner_kwargs
            if faiss_kwargs is not None:
                self.faiss_kwargs = {**default_kwargs, **faiss_kwargs}
            elif binner_kwargs is not None:
                self.faiss_kwargs = {**default_kwargs, **binner_kwargs}
            else:
                self.faiss_kwargs = default_kwargs
            # For backward compatibility, also set binner_kwargs and tree_kwargs
            self.binner_kwargs: dict[str, Any] = {}
            self.tree_kwargs: dict[str, Any] = {}
        elif binning_method == "kbins":
            # KBinsDiscretizer parameters
            kbins_default_kwargs: dict[str, Any] = {
                "n_bins": 5,
                "strategy": "quantile",
                "encode": "ordinal",
            }
            self.binner_kwargs = (
                kbins_default_kwargs
                if binner_kwargs is None
                else {**kbins_default_kwargs, **binner_kwargs}
            )
            # For backward compatibility, also set tree_kwargs and faiss_kwargs to empty
            self.tree_kwargs = {}
            self.faiss_kwargs = {}

        elif binning_method == "tree":
            # Tree parameters optimized for credit scoring
            default_kwargs = {
                "max_depth": 3,  # Optimal for credit scoring: 4-8 bins per feature
                "random_state": random_state,
            }
            # Use tree_kwargs if provided, otherwise use binner_kwargs
            if tree_kwargs is not None:
                self.tree_kwargs = {**default_kwargs, **tree_kwargs}
            elif binner_kwargs is not None:
                self.tree_kwargs = {**default_kwargs, **binner_kwargs}
            else:
                self.tree_kwargs = default_kwargs
            # For backward compatibility, also set binner_kwargs and faiss_kwargs
            self.binner_kwargs = {}
            self.faiss_kwargs = {}

    def _ensure_dataframe(
        self,
        X: Union[pd.DataFrame, np.ndarray, pd.Series],
        use_fitted_names: bool = False,
    ) -> pd.DataFrame:
        """Convert input to DataFrame with intelligent column naming."""
        if isinstance(X, pd.DataFrame):
            return X

        if isinstance(X, pd.Series):
            column_name = X.name if X.name is not None else "feature_0"
            return pd.DataFrame({column_name: X})

        # Handle numpy arrays (including 1D)
        if isinstance(X, np.ndarray):
            # Ensure 2D array
            if X.ndim == 1:
                X = X.reshape(-1, 1)

            # Smart column naming: use fitted names if available, else monotonic constraint keys, else generic
            if use_fitted_names and hasattr(self, "mappings_") and self.mappings_:
                column_names = list(self.mappings_.keys())
            elif self.monotonic_cst and len(self.monotonic_cst) == X.shape[1]:
                column_names = list(self.monotonic_cst.keys())
            else:
                column_names = [f"feature_{i}" for i in range(X.shape[1])]

            return pd.DataFrame(X, columns=column_names)

        # Fallback for other types
        return pd.DataFrame(X)

    @staticmethod
    def _ensure_series(y: Union[pd.Series, np.ndarray], index: pd.Index) -> pd.Series:
        """Convert input to a Series aligned with X by position, as scikit-learn does.

        A numpy array or list gets X's index, so a row subset of X (after a
        train/test split, say) lines up with its target. A Series whose index
        differs from X's is matched by position too.
        """
        series = y if isinstance(y, pd.Series) else pd.Series(np.asarray(y))
        if len(series) == len(index) and not series.index.equals(index):
            series = pd.Series(series.to_numpy(), index=index, name=series.name)
        return series

    def _validate_constraints(self, X: pd.DataFrame) -> None:
        """Validate monotonic constraints against actual feature names."""
        if not self.monotonic_cst:
            return

        if missing_features := set(self.monotonic_cst.keys()) - set(X.columns):
            warnings.warn(
                f"Monotonic constraints specified for features {sorted(missing_features)} "
                f"but these features are not found in the input data. "
                f"Available features: {sorted(X.columns.tolist())}. "
                f"Monotonic constraints for missing features will be ignored.",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _check_sample_weight(sample_weight, n_rows: int) -> Optional[np.ndarray]:
        """Validated row weights as a float array, or None."""
        if sample_weight is None:
            return None
        weight = np.asarray(sample_weight, dtype=float).ravel()
        if len(weight) != n_rows:
            raise ValueError(f"X has {n_rows} rows but sample_weight has {len(weight)}")
        if not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
            raise ValueError("sample_weight must be finite, non-negative and not all zero")
        return weight

    def _weighted_rates(
        self, binned: pd.Series, y: pd.Series, weight: pd.Series, categories, prior: float
    ) -> np.ndarray:
        """Weighted event rate per category, in the encoder's order.

        (sum w y + smooth * prior) / (sum w + smooth), the TargetEncoder formula with
        weights in place of counts; fit() rejects smooth="auto" for weighted fits.
        """
        w = weight
        frame = pd.DataFrame({"c": binned.to_numpy(), "wy": (w * y).to_numpy(), "w": w.to_numpy()})
        sums = frame.groupby("c", dropna=False)[["wy", "w"]].sum()
        sums = sums.reindex(categories)
        smooth = float(self.encoder_kwargs.get("smooth", 0.0))
        rates = ((sums["wy"] + smooth * prior) / (sums["w"] + smooth)).to_numpy(dtype=float)
        return np.where(np.isfinite(rates), rates, prior)

    @staticmethod
    def _bin_weight_sums(
        binned: pd.Series, weight: pd.Series, categories
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per category: total weight and Kish effective rows (sum w)^2 / sum w^2."""
        w = weight.to_numpy()
        frame = pd.DataFrame({"c": binned.to_numpy(), "w": w, "w2": w**2})
        sums = frame.groupby("c", dropna=False)[["w", "w2"]].sum().reindex(categories).fillna(0)
        total = sums["w"].to_numpy(dtype=float)
        w2 = sums["w2"].to_numpy(dtype=float)
        n_eff = np.divide(total**2, w2, out=np.zeros_like(total), where=w2 > 0)
        return total, n_eff

    @staticmethod
    def _weighted_gini(y_true, y_pred, weight) -> float:
        """Gini of y_pred with each row split into an event (weight w y) and a non-event (w (1 - y))."""
        y = np.asarray(y_true, dtype=float)
        p = np.asarray(y_pred, dtype=float).ravel()
        w = np.asarray(weight, dtype=float)
        labels = np.r_[np.ones(len(y)), np.zeros(len(y))]
        weights = np.r_[w * y, w * (1 - y)]
        keep = weights > 0
        if len(np.unique(labels[keep])) < 2:
            return np.nan
        return float(
            2 * roc_auc_score(labels[keep], np.r_[p, p][keep], sample_weight=weights[keep]) - 1
        )

    def _calculate_gini(self, y_true, y_pred):
        """Calculate Gini coefficient from AUC."""
        # Ensure inputs are 1D numpy arrays
        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()

        # Check if arrays have the same length
        if len(y_true) != len(y_pred):
            # If lengths don't match, this might be per-category stats
            # Return NaN for now as this case needs different handling
            return np.nan

        # Remove any NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        if not mask.any():
            return np.nan

        y_true = y_true[mask]
        y_pred = y_pred[mask]

        if len(y_true) < 2:
            return np.nan

        try:
            auc = roc_auc_score(y_true, y_pred)
            return 2 * auc - 1
        except ValueError:
            return somersd_yx(y_true, y_pred).statistic

    @staticmethod
    def _calculate_somersd_se(y_true, y_pred):
        """Asymptotic SE of Somers' D(X|Y). See :func:`metrics.somersd_se`."""
        return somersd_se(y_true, y_pred)

    def _calculate_woe_se(self, good_count: int, bad_count: int) -> float:
        """Calculate standard error of WOE using actual counts.

        This is the standard error of the bin's log-odds, sqrt(1/good + 1/bad): the
        prior log-odds is treated as known. That is the right error for the score
        WOE + prior, as in predict_ci. For the WOE itself it is conservative, since
        the prior is estimated from the same rows; see docs/woe_standard_errors.md.

        If either count is zero, estimate using a conservative rule-of-three
        for binomial log-odds variance.

        Parameters
        ----------
        good_count : int
            Number of non-events (y=0) in the category.
        bad_count : int
            Number of events (y=1) in the category.

        Returns:
        -------
        float
            Standard error of the WOE value.
        """
        n = good_count + bad_count
        if n <= 0:  # a bin with no (effective) rows, e.g. all weights zero
            return float("inf")

        if good_count <= 0 or bad_count <= 0:
            p = 3.0 / n if bad_count <= 0 else 1.0 - (3.0 / n)
            variance = 1.0 if p <= 0 or p >= 1 or n <= 0 else 1.0 / (p * (1.0 - p) * n)
        else:
            variance = 1.0 / good_count + 1.0 / bad_count

        return float(np.sqrt(variance))

    def _calculate_woe_ci(self, woe_value, se_value, alpha=0.05):
        """Calculate confidence interval for WOE value.

        Parameters
        ----------
        woe_value : float
            The WOE value
        se_value : float
            Standard error of the WOE value
        alpha : float, default=0.05
            Significance level (0.05 for 95% CI)

        Returns:
        -------
        tuple
            (lower_bound, upper_bound) of the confidence interval

        """
        if np.isinf(se_value) or np.isnan(se_value):
            return (np.nan, np.nan)

        z_crit = norm.ppf(1 - alpha / 2)
        margin = z_crit * se_value

        return (woe_value - margin, woe_value + margin)

    def _calculate_iv(self, mapping_df, total_good, total_bad):
        """Calculate Information Value (IV) for a feature."""
        iv = 0
        size = "weight" if "weight" in mapping_df.columns else "count"
        for _, row in mapping_df.iterrows():
            bad_rate = (row[size] * row["event_rate"]) / total_bad if total_bad > 0 else 0
            good_rate = (row[size] * (1 - row["event_rate"])) / total_good if total_good > 0 else 0

            if good_rate > 0 and bad_rate > 0:
                iv += (bad_rate - good_rate) * row["woe"]
        return iv

    @staticmethod
    def _iv_class_counts(mapping_df):
        """Per-bin (bad, good) counts.

        Uses the mapping's rounded ``bad_count`` / ``good_count``: the smoothed
        ``event_rate`` would turn a bin with no goods into one with 0.00003 of a
        good, which the SE's g/b terms then blow up.
        """
        if {"bad_count", "good_count"} <= set(mapping_df.columns):
            return (
                mapping_df["bad_count"].to_numpy(dtype=float),
                mapping_df["good_count"].to_numpy(dtype=float),
            )
        count = mapping_df["count"].to_numpy(dtype=float)
        event_rate = mapping_df["event_rate"].to_numpy(dtype=float)
        return count * event_rate, count * (1 - event_rate)

    def _calculate_iv_standard_error(self, mapping_df, total_good, total_bad):
        """Standard error of Information Value by the delta method.

        IV = sum_j (b_j - g_j) * WOE_j, with b_j and g_j the bin's share of bads
        and of goods. Both the WOE and the weights (b_j - g_j) are estimated from
        the same counts, so both vary:

            Var(IV) = Var_B(WOE - g/b) / n_bad + Var_G(WOE + b/g) / n_good

        where Var_B weights bins by their share of bads. Treating the weights as
        fixed understates the SE by about half. See ``metrics._iv_standard_error``.
        """
        if total_good <= 0 or total_bad <= 0:
            return np.nan
        bad, good = self._iv_class_counts(mapping_df)
        return _iv_standard_error(bad, good)

    def _calculate_iv_pvalue(self, mapping_df):
        """p-value of the chi-square test of IV = 0 (n_eff * IV ~ chi2(k - 1))."""
        bad, good = self._iv_class_counts(mapping_df)
        return _iv_chi2_test(bad, good)[2]

    @staticmethod
    def _iv_test_fields(stats: dict, alpha: float, prefix: str = "iv") -> dict:
        """p-value and significance label for get_iv_analysis rows."""
        pvalue = stats.get(f"{prefix}_pvalue", np.nan)
        return {
            f"{prefix}_pvalue": pvalue,
            f"{prefix}_significance": (
                "Significant" if pvalue is not None and pvalue < alpha else "Not Significant"
            ),
        }

    def _calculate_iv_confidence_interval(self, iv_value, iv_se, alpha=0.05):
        """Calculate confidence interval for IV.

        Parameters
        ----------
        iv_value : float
            Information Value
        iv_se : float
            Standard error of IV
        alpha : float, default=0.05
            Significance level (0.05 for 95% CI)

        Returns:
        -------
        tuple
            (lower_bound, upper_bound) of the confidence interval
        """
        if np.isnan(iv_se) or np.isinf(iv_se):
            return (np.nan, np.nan)

        z_crit = norm.ppf(1 - alpha / 2)
        margin = z_crit * iv_se

        # IV is always non-negative, so lower bound should be at least 0
        lower_bound = max(0, iv_value - margin)
        upper_bound = iv_value + margin

        return (lower_bound, upper_bound)

    def _calculate_feature_stats(self, col, X, y, mapping_df, weight=None):
        # sourcery skip: extract-method, inline-immediately-returned-variable
        """Calculate comprehensive statistics for a feature."""
        # Basic counts
        total_obs = len(y)

        # Handle different y types (list, Series, array)
        if hasattr(y, "sum") and not isinstance(y.iloc[0] if hasattr(y, "iloc") else y[0], str):
            total_bad = y.sum()
        else:
            # For multiclass or string labels, use the mapping to get total bad count
            total_bad = mapping_df["bad_count"].sum()

        total_good = total_obs - total_bad
        if weight is not None:
            total_bad = float((weight * y).sum())
            total_good = float(weight.sum()) - total_bad

        # Calculate WOE values directly to avoid circular dependency during fit
        if self.is_multiclass_target:
            # For multiclass, we need to pass the class-specific prior
            woe_values = mapping_df["woe"].values
        else:
            if self.y_prior_ is None or isinstance(self.y_prior_, dict):
                raise ValueError("Model must be fitted before calculating WOE values")
            odds_prior = self.y_prior_ / (1 - self.y_prior_)
            enc = self.encoders_[col]
            event_rate = enc.transform(X[[col]])
            if isinstance(event_rate, pd.DataFrame):
                event_rate = event_rate.values.flatten()
            event_rate = np.clip(event_rate, 1e-15, 1 - 1e-15)
            odds_cat = event_rate / (1 - event_rate)
            woe_values = np.log(odds_cat / odds_prior)

        # Calculate IV and its standard error
        iv_value = self._calculate_iv(mapping_df, total_good, total_bad)
        iv_se = self._calculate_iv_standard_error(mapping_df, total_good, total_bad)
        iv_ci_lower, iv_ci_upper = self._calculate_iv_confidence_interval(iv_value, iv_se)
        iv_pvalue = self._calculate_iv_pvalue(mapping_df)

        if weight is None:
            gini_value = self._calculate_gini(y, woe_values)
            somersd_se_val = self._calculate_somersd_se(y, woe_values)
        else:
            gini_value = self._weighted_gini(y, woe_values, weight)
            somersd_se_val = np.nan
        somersd_ci_lower, somersd_ci_upper = self._calculate_woe_ci(gini_value, somersd_se_val)

        return {
            "feature": col,
            "n_categories": len(mapping_df),
            "total_observations": total_obs,
            "missing_count": X[col].isna().sum(),
            "missing_rate": X[col].isna().mean(),
            "gini": gini_value,
            "somersd_se": somersd_se_val,
            "somersd_ci_lower": somersd_ci_lower,
            "somersd_ci_upper": somersd_ci_upper,
            "iv": iv_value,
            "iv_se": iv_se,
            "iv_ci_lower": iv_ci_lower,
            "iv_ci_upper": iv_ci_upper,
            "iv_pvalue": iv_pvalue,
            "min_woe": mapping_df["woe"].min(),
            "max_woe": mapping_df["woe"].max(),
        }

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray, pd.Series],
        y: Union[pd.Series, np.ndarray],
        sample_weight: Optional[np.ndarray] = None,
    ):
        """Fit the FastWoe encoder to features (both categorical and numerical).

        This method:
        1. Detects numerical features and applies automatic binning if needed
        2. Fits a TargetEncoder for each feature (categorical or binned numerical)
        3. Calculates WOE values and standard errors for each category
        4. Computes confidence intervals using normal approximation
        5. Generates comprehensive feature statistics (Gini, IV, etc.)

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray, pd.Series]
            Input features to encode. If numpy array, will be converted to DataFrame with generic column names.
            If Series, will be converted to single-column DataFrame.
        y : Union[pd.Series, np.ndarray]
            Target variable. Supports:
            - Binary targets (0/1) for classification
            - Continuous proportions (0-1) for regression/aggregated data
            If numpy array, will be converted to Series.
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative row weights. A row with target t and weight w counts
            as w * t of an event and w * (1 - t) of a non-event, so a share
            target such as shortfall (unpaid / due) weighted by the amount due
            gives WOE in money: ln(share of unpaid amount / share of paid
            amount) per bin, positive where more money goes unpaid. Tree
            binning uses the weights (its min_samples_* limits still count
            rows); kbins and faiss_kmeans bin by rows. In the mapping,
            ``weight`` is each bin's total weight and ``good_count`` /
            ``bad_count`` are fractional effective counts from Kish's effective
            rows per bin, (sum w)^2 / sum w^2, which the standard errors, IV
            inference and WOE intervals use. Gini is weighted; the Somers' D
            standard error is NaN for weighted fits. Needs a numeric encoder
            ``smooth``. Not supported for multiclass targets,
            ``conditional=True`` or ``finetune()``.

        Returns:
        -------
        self : FastWoe
            The fitted encoder instance
        """
        # Convert inputs to pandas DataFrame/Series consistently
        X = self._ensure_dataframe(X)
        y = self._ensure_series(y, X.index)
        weight = self._check_sample_weight(sample_weight, len(X))
        if weight is not None and not isinstance(
            self.encoder_kwargs.get("smooth", 0.0), (int, float)
        ):
            raise ValueError('sample_weight needs a numeric encoder smooth, not "auto"')

        # Validate monotonic constraints
        self._validate_constraints(X)

        # Validate target type
        unique_targets = pd.Series(y).nunique()
        unique_values = sorted(pd.Series(y).unique())
        y_series = pd.Series(y)

        # Check if target is continuous (proportions), binary, or multiclass
        is_continuous = (
            y_series.dtype in ["float32", "float64"]
            and (y_series >= 0).all()
            and (y_series <= 1).all()
            and unique_targets > 2
        )

        is_binary = unique_targets == 2 and set(unique_values).issubset({0, 1})

        # Multiclass: more than 2 unique values and not continuous proportions
        is_multiclass = self._detect_multiclass_target(y)

        if not (is_continuous or is_binary or is_multiclass):
            if unique_targets == 1:
                raise ValueError(
                    f"Target variable must have at least 2 unique values. "
                    f"Found only 1 unique value: {unique_values}"
                )
            elif unique_targets == 2 and not set(unique_values).issubset({0, 1}):
                raise ValueError(
                    f"Target variable must be binary (0/1), multiclass, or continuous proportions (0-1). "
                    f"Found binary values: {unique_values}. Expected 0/1 for binary or 0-1 for proportions."
                )

        # Store target type for later use in WOE calculation
        self.is_continuous_target = None
        self.is_binary_target = None
        self.is_multiclass_target = None

        self.is_continuous_target = bool(is_continuous)
        self.is_binary_target = bool(is_binary)
        self.is_multiclass_target = bool(is_multiclass)
        if weight is not None and (self.is_multiclass_target or self.conditional):
            raise ValueError(
                "sample_weight is not supported for multiclass targets or conditional=True"
            )
        self.sample_weight_used_ = weight is not None
        w_rows = pd.Series(np.ones(len(X)) if weight is None else weight, index=X.index)
        w_fit = None if weight is None else w_rows
        w_prior = 0.0
        if weight is not None:
            w_events = float((w_rows * y).sum())
            if not 0 < w_events < float(w_rows.sum()):
                raise ValueError(
                    "sample_weight must give positive weight to both events and non-events"
                )
            w_prior = w_events / float(w_rows.sum())

        # Update encoder_kwargs based on target type
        if is_continuous:
            self.encoder_kwargs["target_type"] = "continuous"
        elif is_multiclass:
            self.encoder_kwargs["target_type"] = "multiclass"
        else:
            self.encoder_kwargs["target_type"] = "binary"

        # Detect numerical features that need binning
        numerical_features = self._detect_numerical_features(X)
        self._validate_special_codes(X, numerical_features)

        # Warn user about automatic binning if enabled
        if numerical_features and self.warn_on_numerical:
            if self.binning_method == "kbins":
                warnings.warn(
                    f"Detected numerical features: {numerical_features}. "
                    f"Applying automatic binning with {self.binner_kwargs['n_bins']} bins using "
                    f"'{self.binner_kwargs['strategy']}' strategy. Use get_binning_summary() to view details.",
                    UserWarning,
                    stacklevel=2,
                )
            elif self.binning_method == "tree":
                warnings.warn(
                    f"Detected numerical features: {numerical_features}. "
                    f"Applying decision tree-based binning with max_depth={self.tree_kwargs['max_depth']}. "
                    f"Use get_binning_summary() to view details.",
                    UserWarning,
                    stacklevel=2,
                )
            else:  # faiss_kmeans method
                warnings.warn(
                    f"Detected numerical features: {numerical_features}. "
                    f"Applying FAISS KMeans clustering with k={self.faiss_kwargs['k']} clusters. "
                    f"Use get_binning_summary() to view details.",
                    UserWarning,
                    stacklevel=2,
                )

        # Apply binning to numerical features
        X_processed = X.copy()
        for col in numerical_features:
            X_processed[col] = self._bin_numerical_feature(X_processed, col, y, w_fit)[col]

        # Handle multiclass targets with one-vs-rest approach
        if self.is_multiclass_target:
            self._setup_multiclass_target(y)
        else:
            self.y_prior_ = (
                float(y.mean()) if weight is None else float(np.average(y, weights=weight))
            )
            self.odds_prior_ = self.y_prior_ / (1 - self.y_prior_)

        self.encoders_ = {}
        self.mappings_ = {}
        self.feature_stats_ = {}

        for col in X_processed.columns:
            if self.is_multiclass_target:
                self._create_multiclass_encoders(X_processed, y)
                break  # Break after creating all encoders
            else:
                # Binary or continuous case
                enc = TargetEncoder(**self.encoder_kwargs, random_state=self.random_state)
                enc.fit(X_processed[[col]], y)
                self.encoders_[col] = enc

                # Get unique categories as seen by the encoder
                categories = enc.categories_[0]
                if weight is not None:
                    # Weighted event rate per bin; transform() reads encodings_, so it follows
                    enc.encodings_[0] = self._weighted_rates(
                        X_processed[col], y, w_rows, categories, w_prior
                    )
                event_rates = enc.encodings_[0]

                # Defensive clipping to avoid log(0)
                event_rates = np.clip(event_rates, 1e-15, 1 - 1e-15)
                odds_cat = event_rates / (1 - event_rates)
                woe = np.log(odds_cat / self.odds_prior_)

                # Count for each category in training data
                value_counts = X_processed[col].value_counts(dropna=False)
                # Map in same order as categories_
                count = pd.Series(value_counts).reindex(categories).fillna(0).astype(int).values

                # Enhanced mapping with more details
                # For both continuous and binary targets, we derive good/bad counts from probabilities
                # This works because: good_count = total_count * (1 - probability)
                # and bad_count = total_count * probability
                if weight is None:
                    n_rows = count
                    bin_weight = count.astype(float)
                else:  # Kish effective rows: (sum w)^2 / sum w^2 in each bin
                    bin_weight, n_rows = self._bin_weight_sums(X_processed[col], w_rows, categories)
                if weight is None:
                    good_counts = np.round(n_rows * (1 - event_rates)).astype(int)
                    bad_counts = np.round(n_rows * event_rates).astype(int)
                else:  # effective counts, kept fractional for the SEs and IV inference
                    good_counts = n_rows * (1 - event_rates)
                    bad_counts = n_rows * event_rates

                # Calculate WOE standard errors for each category
                woe_se = np.array(
                    [
                        self._calculate_woe_se(good_count, bad_count)
                        for good_count, bad_count in zip(good_counts, bad_counts)
                    ]
                )

                # Calculate 95% confidence intervals for WOE values
                woe_ci_lower = []
                woe_ci_upper = []
                for woe_val, se_val in zip(woe, woe_se):
                    ci_lower, ci_upper = self._calculate_woe_ci(woe_val, se_val)
                    woe_ci_lower.append(ci_lower)
                    woe_ci_upper.append(ci_upper)

                mapping_df = pd.DataFrame(
                    {
                        "category": categories,
                        "count": count,
                        "count_pct": (
                            np.asarray(count, dtype=float) / len(X_processed) * 100
                        ).tolist(),
                        "good_count": good_counts,
                        "bad_count": bad_counts,
                        "event_rate": np.round(event_rates, 6),
                        "woe": woe,
                        "woe_se": woe_se,
                        "woe_ci_lower": woe_ci_lower,
                        "woe_ci_upper": woe_ci_upper,
                    }
                ).set_index("category")
                if weight is not None:
                    mapping_df.insert(4, "weight", bin_weight)

                # Warn if monotonic constraints specified for non-tree methods
                binning_info = self.binning_info_.get(col, {})
                if (
                    col in self.monotonic_cst
                    and self.monotonic_cst[col] != 0
                    and binning_info.get("method") != "tree"
                ):
                    warnings.warn(
                        f"Monotonic constraints for feature '{col}' are ignored for "
                        f"binning method '{binning_info.get('method', 'unknown')}'. "
                        f"Monotonic constraints only work with binning_method='tree'. "
                        f"Consider using binning_method='tree' for monotonic constraints.",
                        UserWarning,
                        stacklevel=2,
                    )

                self.mappings_[col] = mapping_df

                # Calculate feature-level statistics
                self.feature_stats_[col] = self._calculate_feature_stats(
                    col, X_processed, y, mapping_df, w_fit
                )

        self.is_fitted_ = True
        self.target_name_ = str(y.name) if y.name is not None else "target"
        if self.conditional:
            self._fit_conditional(X, y)
        return self

    def _special_groups(self, col: str) -> dict[str, list[Any]]:
        """Special-code bins of a feature: {bin label: values}."""
        spec = self.special_codes
        if spec is None:
            return {}
        groups = spec.get(col) if isinstance(spec, dict) else spec
        if groups is None:
            return {}
        if isinstance(groups, dict):
            return {f"Special: {name}": self._as_values(values) for name, values in groups.items()}
        return {"Special": self._as_values(groups)}

    @staticmethod
    def _as_values(values: Any) -> list[Any]:
        """A list of special codes from a list, tuple, set, array or single value."""
        if isinstance(values, (list, tuple, set, frozenset, np.ndarray, pd.Series)):
            return list(values)
        return [values]

    def _special_labels(self, col: str, values: pd.Series) -> pd.Series:
        """Special bin label of each value, or None where the value is not a special code."""
        labels = pd.Series(None, index=values.index, dtype=object)
        for label, codes in self._special_groups(col).items():
            labels[values.isin(codes)] = label
        return labels

    def _validate_special_codes(self, X: pd.DataFrame, numerical_features: list[str]) -> None:
        """Check special codes against the data: known features, no value in two bins."""
        spec = self.special_codes
        if spec is None:
            return
        if isinstance(spec, dict):
            if unknown := [c for c in spec if c not in X.columns]:
                raise ValueError(f"special_codes names features not in X: {unknown}")
            if ignored := [c for c in spec if c not in numerical_features]:
                warnings.warn(
                    f"special_codes for {ignored} are ignored: these features are not binned, "
                    "so each value is its own category already.",
                    UserWarning,
                    stacklevel=3,
                )
        for col in numerical_features:
            seen: set[Any] = set()
            for codes in self._special_groups(col).values():
                if overlap := seen & set(codes):
                    raise ValueError(
                        f"special code(s) {sorted(overlap)} of '{col}' are in two bins"
                    )
                seen |= set(codes)

    def _apply_binning_to_column(self, X: pd.DataFrame, col: str) -> pd.Series:
        """Bin label of each value of a column: intervals, special bins, or "Missing".

        Special codes are masked out before the fitted binner sees the values,
        then labeled with their own bin.
        """
        if col not in self.binners_:
            return X[col].copy()
        special = self._special_labels(col, X[col])
        is_special = special.notna()
        if not is_special.any():
            return self._bin_values(X, col)
        masked = X.copy()
        masked.loc[is_special, col] = np.nan
        result = self._bin_values(masked, col).astype(object)
        result.loc[is_special] = special[is_special]
        return result

    def _bin_values(self, X: pd.DataFrame, col: str) -> pd.Series:
        """Apply stored binning to a single column, returning string bin labels.

        Parameters
        ----------
        X : pd.DataFrame
            Input DataFrame containing the column to bin.
        col : str
            Column name to apply binning to.

        Returns:
        -------
        pd.Series
            Series with string bin labels for binned features, or original values
            for categorical features. Missing values are labeled "Missing".
        """
        if col not in self.binners_:
            return X[col].copy()

        binner = self.binners_[col]
        binning_info = self.binning_info_[col]
        X_col = X[[col]].copy()
        if hasattr(X_col[col], "isna"):
            mask_missing = X_col[col].isna()
        else:
            mask_missing = pd.isna(X_col[col])

        result = X[col].copy().astype("object")

        if not mask_missing.all():
            if binning_info.get("method") == "kbins":
                result.loc[~mask_missing] = binner.transform(X_col[~mask_missing]).ravel()
            elif binning_info.get("method") == "tree":
                bin_edges = np.array(binning_info["bin_edges"])
                col_data = X_col[~mask_missing][col]
                col_values = np.asarray(col_data)
                binned_values = np.digitize(col_values, bin_edges[1:-1], right=True)
                binned_values = np.clip(binned_values, 0, len(bin_edges) - 2)
                result.loc[~mask_missing] = binned_values
            elif binning_info.get("method") == "faiss_kmeans":
                faiss_model = binner
                col_data = X_col[~mask_missing][col]
                col_values = np.asarray(col_data)
                data = col_values.astype(np.float32).reshape(-1, 1)
                _, labels = faiss_model.index.search(data, 1)
                cluster_labels = labels.flatten() + 1

                if "cluster_to_bin" in binning_info:
                    cluster_to_bin = binning_info["cluster_to_bin"]
                else:
                    bin_edges = np.array(binning_info["bin_edges"])
                    bl = _bin_labels(bin_edges)
                    cluster_to_bin = dict(zip(range(1, len(bl) + 1), bl))

                binned_labels = [cluster_to_bin[label] for label in cluster_labels]
                result.loc[~mask_missing] = binned_labels

            # Convert to string categories with meaningful labels (same as fit)
            if binning_info.get("method") == "kbins" and hasattr(binner, "bin_edges_"):
                edges = binner.bin_edges_[0]
            elif (
                binning_info.get("method") in ("tree", "faiss_kmeans")
                and "bin_edges" in binning_info
            ):
                edges = np.array(binning_info["bin_edges"])
            else:
                edges = None

            if edges is not None:
                bin_labels = _bin_labels(edges)

                non_missing_values = result.loc[~mask_missing]
                if len(non_missing_values) > 0 and binning_info.get("method") != "faiss_kmeans":
                    result.loc[~mask_missing] = (
                        non_missing_values.astype(int).map(dict(enumerate(bin_labels))).astype(str)
                    )

        # Handle missing values
        if mask_missing.any():
            result.loc[mask_missing] = "Missing"

        return result

    _VALID_OUTPUTS = {"woe", "woe_norm", "wald", "woe_upper_ci", "woe_lower_ci", "piecewise"}

    def _handle_unseen(self, col: str, unseen: Counter, n_rows: int) -> None:
        """React to categories absent from the fitted mapping for `col`.

        These fall back to WOE 0, which is not "no information": it asserts
        that the bin's odds equal the prior odds. That is a real claim and
        usually a wrong one - a missing value the training data never showed
        often carries substantial weight - so by default we say so.
        """
        n = sum(unseen.values())
        shown = ", ".join(f"{c!r} ({k})" for c, k in unseen.most_common(5))
        if len(unseen) > 5:
            shown += f", +{len(unseen) - 5} more"
        msg = (
            f"{n} of {n_rows} rows in '{col}' have categories not seen during fit: "
            f"{shown}. They are encoded as WOE 0.0, i.e. the prior odds. "
            f"If these are missing values, fit on data that contains them so a "
            f"'Missing' bin is learned. Set unseen='prior' to silence this, or "
            f"unseen='raise' to fail instead."
        )
        if self.unseen == "raise":
            raise ValueError(msg)
        if self.unseen == "warn":
            warnings.warn(msg, UserWarning, stacklevel=3)

    def transform(
        self,
        X: Union[pd.DataFrame, np.ndarray, pd.Series],
        output: str = "woe",
    ) -> pd.DataFrame:
        """Transform features to Weight of Evidence (WOE) values or derived statistics.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray, pd.Series]
            Input DataFrame with features to transform. If numpy array, will be
            converted to DataFrame with generic column names.
            If Series, will be converted to single-column DataFrame.
        output : str, default="woe"
            Type of output to return:
            - "woe": WOE values (default)
            - "woe_norm": Normalized WOE scores (WOE / SE)
            - "wald": Wald statistic per feature ((WOE + prior log-odds) / SE)
            - "woe_upper_ci": Upper 95 % confidence bound of WOE
            - "woe_lower_ci": Lower 95 % confidence bound of WOE

        Returns:
        -------
        pd.DataFrame
            DataFrame with same shape as input, values determined by *output*.

        """
        if output not in self._VALID_OUTPUTS:
            raise ValueError(f"output must be one of {sorted(self._VALID_OUTPUTS)}, got '{output}'")
        # Convert input to DataFrame consistently
        X = self._ensure_dataframe(X, use_fitted_names=True)

        if not self.is_fitted_:
            raise ValueError("Model must be fitted before transforming data")

        if self.conditional:
            return self._conditional_output(X, output)

        # Piecewise output: delegate to PiecewiseWoeMixin
        if output == "piecewise":
            return self._transform_piecewise(X)

        if not self.is_multiclass_target and (
            self.y_prior_ is None or isinstance(self.y_prior_, dict)
        ):
            raise ValueError("y_prior_ must be a float for binary/continuous targets")
        woe_df = pd.DataFrame(index=X.index)

        # Apply binning to numerical features if they were binned during fit
        X_processed = X.copy()
        for col in X.columns:
            if col in self.binners_:
                X_processed[col] = self._apply_binning_to_column(X_processed, col)

        # Collect all WOE columns first to avoid DataFrame fragmentation
        woe_columns = {}
        self.unseen_counts_ = {}
        for col in X_processed.columns:
            if self.is_multiclass_target:
                return self._transform_multiclass(X_processed)
            # Binary or continuous case
            mapping = self.mappings_[col]

            # Build the lookup dict based on requested output
            if output == "woe":
                cat_to_value = mapping["woe"].to_dict()
            elif output == "woe_upper_ci":
                cat_to_value = mapping["woe_ci_upper"].to_dict()
            elif output == "woe_lower_ci":
                cat_to_value = mapping["woe_ci_lower"].to_dict()
            elif output == "woe_norm":
                woe_vals = mapping["woe"]
                se_vals = mapping["woe_se"]
                cat_to_value = (woe_vals / se_vals.replace(0, np.nan)).fillna(0).to_dict()
            else:  # wald
                if self.y_prior_ is None:
                    raise ValueError("y_prior_ is required for Wald output")
                if isinstance(self.y_prior_, dict):
                    prior = self.y_prior_[list(self.y_prior_.keys())[0]]
                else:
                    prior = self.y_prior_
                prior_log_odds = np.log(prior / (1 - prior))
                woe_vals = mapping["woe"]
                se_vals = mapping["woe_se"]
                cat_to_value = (
                    ((woe_vals + prior_log_odds) / se_vals.replace(0, np.nan)).fillna(0).to_dict()
                )

            values = X_processed[col]
            unseen = Counter(v for v in values if v not in cat_to_value)
            if unseen:
                self.unseen_counts_[col] = dict(unseen)
                self._handle_unseen(col, unseen, len(values))
            woe_columns[col] = [cat_to_value.get(val, 0.0) for val in values]

        # Create DataFrame from dict to avoid fragmentation warning
        if woe_columns:
            woe_df = pd.DataFrame(woe_columns, index=X.index)

        return woe_df

    def transform_bins(self, X: Union[pd.DataFrame, np.ndarray, pd.Series]) -> pd.DataFrame:
        """Bin label of every value, as the encoder groups it.

        Numerical features binned at fit come back as ordered categoricals with
        interval labels in numeric order, then "Missing" for missing values.
        Other features are returned unchanged.

        Parameters
        ----------
        X : Union[pd.DataFrame, np.ndarray, pd.Series]
            Input with the features seen during fit.

        Returns:
        -------
        pd.DataFrame
            Same shape and index as X.
        """
        X = self._ensure_dataframe(X, use_fitted_names=True)
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before transform_bins()")
        out = X.copy()
        for col in X.columns:
            if col not in self.binners_:
                continue
            labels = self._apply_binning_to_column(X, col).astype(str)
            seen = {str(label) for label in labels}
            info = self.binning_info_[col]
            binner = self.binners_[col]
            order: list[str]
            if info.get("method") == "kbins" and hasattr(binner, "bin_edges_"):
                order = _bin_labels(binner.bin_edges_[0])
            elif "bin_edges" in info:
                order = _bin_labels(info["bin_edges"])
            else:
                order = []
            order += sorted(seen - set(order) - {"Missing"}) + ["Missing"]
            out[col] = pd.Categorical(labels, categories=order, ordered=True)
        return out

    def fit_transform(
        self, X: pd.DataFrame, y=None, sample_weight=None, **_fit_params
    ) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y, sample_weight=sample_weight).transform(X)

    def finetune(
        self,
        X_new: Union[pd.DataFrame, np.ndarray, pd.Series],
        y_new: Union[pd.Series, np.ndarray],
        update_prior: bool = False,
    ) -> None:
        """Recalibrate WOE values using new data.

        Keeps existing bin structure (edges, categories) intact but recomputes
        WOE from the new data's per-bin event rates. Pass a full DataFrame to
        update all features at once, or a single Series / single-column
        DataFrame to update just one.

        Parameters
        ----------
        X_new : Union[pd.DataFrame, np.ndarray, pd.Series]
            New feature data. Columns that match fitted features are
            recalibrated; unknown columns are skipped with a warning.
        y_new : Union[pd.Series, np.ndarray]
            New binary target variable (0/1).
        update_prior : bool, default=False
            If True, updates y_prior_ and odds_prior_ from y_new and warns
            that other features' WOE values may be stale.

        Returns:
        -------
        None
            The encoder is updated in place, like ``list.sort``; it is not
            returned, so a call is never mistaken for a new encoder.
        """
        # --- validation ---
        if not self.is_fitted_:
            raise ValueError("FastWoe must be fitted before calling finetune()")

        if self.is_multiclass_target:
            raise NotImplementedError("finetune() is not supported for multiclass targets")
        if getattr(self, "sample_weight_used_", False):
            raise NotImplementedError("finetune() is not supported for a fit with sample_weight")
        if self.conditional:
            raise NotImplementedError(
                "finetune() is not supported with conditional=True; refit instead"
            )

        X_new = self._ensure_dataframe(X_new, use_fitted_names=True)
        y_new = self._ensure_series(y_new, X_new.index)

        if len(X_new) != len(y_new):
            raise ValueError(
                f"X_new and y_new must have the same length. Got {len(X_new)} and {len(y_new)}"
            )

        unique_vals = sorted(pd.Series(y_new).unique())
        if not set(unique_vals).issubset({0, 1}):
            raise ValueError(
                f"finetune() only supports binary targets (0/1). Got unique values: {unique_vals}"
            )

        # Warn about unknown columns (skip them)
        unknown_cols = [c for c in X_new.columns if c not in self.mappings_]
        if unknown_cols:
            warnings.warn(
                f"finetune: columns {sorted(unknown_cols)} are not in the fitted model "
                f"and will be skipped. Use fit() to add new features.",
                UserWarning,
                stacklevel=2,
            )

        cols_to_update = [c for c in X_new.columns if c in self.mappings_]
        if not cols_to_update:
            warnings.warn(
                "finetune: no matching features found — nothing to update.",
                UserWarning,
                stacklevel=2,
            )
            return

        # --- optionally update prior ---
        if update_prior:
            self.y_prior_ = float(y_new.mean())
            self.odds_prior_ = self.y_prior_ / (1 - self.y_prior_)
            warnings.warn(
                f"finetune: global prior updated to {self.y_prior_:.6f}. "
                f"WOE values for features not in X_new are now stale.",
                UserWarning,
                stacklevel=2,
            )

        prior = self.y_prior_
        if prior is None or isinstance(prior, dict):
            raise ValueError("finetune() needs a fitted binary or continuous target")
        odds_prior = prior / (1 - prior)

        for col in cols_to_update:
            self._recalibrate_feature(col, X_new, y_new, odds_prior)

    def _recalibrate_feature(
        self,
        col: str,
        X_new: pd.DataFrame,
        y_new: pd.Series,
        odds_prior: float,
    ) -> None:
        """Recalibrate WOE for a single existing feature from new data."""
        binned_col = self._apply_binning_to_column(X_new, col)

        old_mapping = self.mappings_[col]
        old_categories = set(old_mapping.index)

        bin_data = pd.DataFrame({"bin": binned_col.values, "target": y_new.values})
        new_stats = bin_data.groupby("bin")[["target"]].agg(
            count=("target", "count"),
            bad_count=("target", "sum"),
            event_rate=("target", "mean"),
        )
        new_stats["good_count"] = new_stats["count"] - new_stats["bad_count"]
        new_categories = set(new_stats.index)

        missing_bins = old_categories - new_categories
        if missing_bins:
            warnings.warn(
                f"finetune: bins {sorted(missing_bins)} for feature '{col}' "
                f"have no observations in new data. Original WOE retained.",
                UserWarning,
                stacklevel=3,
            )

        extra_bins = new_categories - old_categories
        if extra_bins:
            warnings.warn(
                f"finetune: new categories {sorted(extra_bins)} for feature '{col}' "
                f"are not in the original mapping and will be ignored.",
                UserWarning,
                stacklevel=3,
            )

        rows = []
        total_new = new_stats["count"].sum() if len(new_stats) > 0 else len(y_new)
        for cat in old_mapping.index:
            if cat in new_stats.index:
                row = new_stats.loc[cat]
                count = int(row["count"])
                bad_count = int(row["bad_count"])
                good_count = int(row["good_count"])
                event_rate = np.clip(float(row["event_rate"]), 1e-15, 1 - 1e-15)
                odds_cat = event_rate / (1 - event_rate)
                woe = float(np.log(odds_cat / odds_prior))
                se = self._calculate_woe_se(good_count, bad_count)
                ci_lower, ci_upper = self._calculate_woe_ci(woe, se)
                count_pct = count / total_new * 100 if total_new > 0 else 0.0
            else:
                orig = old_mapping.loc[cat]
                count = int(orig["count"])
                count_pct = float(orig["count_pct"])
                good_count = int(orig["good_count"])
                bad_count = int(orig["bad_count"])
                event_rate = float(orig["event_rate"])
                woe = float(orig["woe"])
                se = float(orig["woe_se"])
                ci_lower = float(orig["woe_ci_lower"])
                ci_upper = float(orig["woe_ci_upper"])

            rows.append(
                {
                    "category": cat,
                    "count": count,
                    "count_pct": round(count_pct, 4),
                    "good_count": good_count,
                    "bad_count": bad_count,
                    "event_rate": round(event_rate, 6),
                    "woe": woe,
                    "woe_se": se,
                    "woe_ci_lower": ci_lower,
                    "woe_ci_upper": ci_upper,
                }
            )

        new_mapping_df = pd.DataFrame(rows).set_index("category")
        self.mappings_[col] = new_mapping_df

        enc = TargetEncoder(**self.encoder_kwargs, random_state=self.random_state)
        enc.fit(binned_col.to_frame(name=col), y_new)
        self.encoders_[col] = enc

        self.feature_stats_[col] = self._calculate_feature_stats(
            col,
            binned_col.to_frame(name=col),
            y_new,
            new_mapping_df,
        )

    def get_mapping(
        self, feature: str, class_label: Optional[Union[int, str]] = None
    ) -> pd.DataFrame:
        """Get the WOE mapping DataFrame for a specific feature, preserving correct bin order for binned features.

        For multiclass targets, specify class_label to get mapping for a specific class.
        If class_label is None and target is multiclass, returns mapping for first class.
        """
        if not self.is_fitted_:
            raise ValueError("FastWoe must be fitted before getting mappings")
        if feature not in self.mappings_:
            raise ValueError(f"Feature '{feature}' not found in fitted features")

        if self.is_multiclass_target:
            mapping = self._get_multiclass_mapping(feature, class_label)
        else:
            mapping = self.mappings_[feature].copy()
        if self.conditional:
            marginal = self._ordered_mapping(feature, mapping).reset_index()
            return self._conditional_mapping(feature, list(marginal["category"]))
        return self._ordered_mapping(feature, mapping).reset_index()

    @staticmethod
    def _bin_order(bin_labels: list[str], present: pd.Index) -> list[str]:
        """Interval bins in order, then any special bins, then "Missing", as present in a mapping."""
        extra = [label for label in present if label not in set(bin_labels)]
        special = sorted(str(label) for label in extra if str(label) != "Missing")
        return bin_labels + special + (["Missing"] if "Missing" in set(map(str, extra)) else [])

    def _ordered_mapping(self, feature: str, mapping: pd.DataFrame) -> pd.DataFrame:
        """Reindex a binned feature's mapping into bin order."""
        # For binned numerical features, reindex by bin_labels
        if feature in getattr(self, "binners_", {}):
            binning_info = self.binning_info_[feature]

            if binning_info.get("method") == "kbins" and hasattr(
                self.binners_[feature], "bin_edges_"
            ):
                binner = self.binners_[feature]
                edges = binner.bin_edges_[0]
                bin_labels = _bin_labels(edges)
                mapping = mapping.reindex(self._bin_order(bin_labels, mapping.index))
            elif binning_info.get("method") == "tree" and "bin_edges" in binning_info:
                edges = np.array(binning_info["bin_edges"])
                bin_labels = _bin_labels(edges)
                mapping = mapping.reindex(self._bin_order(bin_labels, mapping.index))
            elif binning_info.get("method") == "faiss_kmeans" and "bin_edges" in binning_info:
                edges = np.array(binning_info["bin_edges"])
                bin_labels = _bin_labels(edges)
                mapping = mapping.reindex(self._bin_order(bin_labels, mapping.index))
        return mapping

    def get_all_mappings(self) -> dict:
        """Get all mappings (useful for serialization, audit, or compact storage)."""
        if self.conditional:
            return {col: self.get_mapping(col) for col in self.mappings_}
        return {col: mapping.reset_index() for col, mapping in self.mappings_.items()}

    def get_probability_mapping(self, feature: str) -> pd.DataFrame:
        """Get the probability mapping DataFrame for a specific feature.

        This is particularly useful for continuous targets where you want the raw probabilities
        instead of WOE values.

        Parameters
        ----------
        feature : str
            Name of the feature to get probability mapping for

        Returns:
        -------
        pd.DataFrame
            DataFrame with columns: category, count, count_pct, probability, probability_se
        """
        if not self.is_fitted_:
            raise ValueError("FastWoe must be fitted before getting probability mappings")

        if feature not in self.mappings_:
            raise ValueError(f"Feature '{feature}' not found in fitted mappings")

        mapping = self.mappings_[feature].copy()

        # Extract probability information
        prob_mapping = pd.DataFrame(
            {
                "category": mapping.index,
                "count": mapping["count"],
                "count_pct": mapping["count_pct"],
                "probability": mapping["event_rate"],  # This is the actual probability
            }
        )

        # Add probability standard error if available
        if "woe_se" in mapping.columns:
            # Convert WOE SE to probability SE using delta method
            # For probability p, if WOE = log(p/(1-p)), then dWOE/dp = 1/(p*(1-p))
            # So SE(p) = SE(WOE) * p * (1-p)
            probabilities = np.asarray(mapping["event_rate"].values, dtype=float)
            woe_se = np.asarray(mapping["woe_se"].values, dtype=float)
            prob_se = woe_se * probabilities * (1 - probabilities)
            prob_mapping["probability_se"] = prob_se

        return prob_mapping

    def get_feature_stats(
        self, col: Optional[str] = None, class_label: Optional[Union[int, str]] = None
    ) -> pd.DataFrame:
        """Get feature statistics. If col is None, return stats for all features.

        For multiclass targets, specify class_label to get stats for a specific class.
        If class_label is None and target is multiclass, returns stats for first class.
        """
        if self.is_multiclass_target:
            return self._get_multiclass_feature_stats(col, class_label)
        else:
            # Binary case (original implementation)
            if col is not None:
                return pd.DataFrame([self.feature_stats_[col]])
            else:
                return pd.DataFrame(list(self.feature_stats_.values()))

    def get_feature_summary(self) -> pd.DataFrame:
        """Get a summary table of all features ranked by predictive power."""
        stats_df = self.get_feature_stats()
        columns = ["feature", "gini", "iv", "n_categories"]
        if self.conditional:
            columns[3:3] = ["iv_conditional", "conditioned_on"]
        result = stats_df.sort_values("gini", ascending=False)[columns].round(4)
        return pd.DataFrame(result)

    _CONDITIONAL_IV_KEYS = (
        "iv_conditional",
        "iv_conditional_se",
        "iv_conditional_ci_lower",
        "iv_conditional_ci_upper",
        "conditioned_on",
    )

    def _conditional_iv_columns(self, stats: dict, alpha: float = 0.05) -> dict:
        """Conditional IV fields of a feature's stats, when conditional=True."""
        if not self.conditional:
            return {}
        columns = {key: stats[key] for key in self._CONDITIONAL_IV_KEYS}
        columns.update(self._iv_test_fields(stats, alpha, prefix="iv_conditional"))
        return columns

    def get_iv_analysis(
        self,
        col: Optional[str] = None,
        class_label: Optional[Union[int, str]] = None,
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Get detailed Information Value analysis with confidence intervals.

        Parameters
        ----------
        col : str, optional
            Feature name. If None, returns analysis for all features.
        class_label : int or str, optional
            For multiclass targets, specify class to analyze. If None, uses first class.
        alpha : float, default=0.05
            Significance level for confidence intervals (0.05 for 95% CI)

        Returns:
        -------
        pd.DataFrame
            DataFrame with IV statistics including standard errors and confidence intervals.
            ``iv`` is always the marginal IV (each feature on its own). With
            ``conditional=True`` it also has ``iv_conditional`` - the IV each feature
            adds given the features before it in the conditioning order
            (``conditioned_on``) - with its standard error and confidence interval.
            Conditional IVs sum to the joint IV of the features.
        """
        if not self.is_fitted_:
            raise ValueError("FastWoe must be fitted before getting IV analysis")

        if self.is_multiclass_target:
            return self._get_multiclass_iv_analysis(col, class_label, alpha)
        # Binary case (original implementation)
        if col is not None:
            if col not in self.feature_stats_:
                raise ValueError(f"Feature '{col}' not found in fitted features")
            stats = self.feature_stats_[col]
            return pd.DataFrame(
                [
                    {
                        "feature": stats["feature"],
                        "iv": stats["iv"],
                        "iv_se": stats["iv_se"],
                        "iv_ci_lower": stats["iv_ci_lower"],
                        "iv_ci_upper": stats["iv_ci_upper"],
                        **self._iv_test_fields(stats, alpha),
                        "n_categories": stats["n_categories"],
                        "gini": stats["gini"],
                        **self._conditional_iv_columns(stats, alpha),
                    }
                ]
            )
        else:
            analysis_data = [
                {
                    "feature": stats["feature"],
                    "iv": stats["iv"],
                    "iv_se": stats["iv_se"],
                    "iv_ci_lower": stats["iv_ci_lower"],
                    "iv_ci_upper": stats["iv_ci_upper"],
                    **self._iv_test_fields(stats, alpha),
                    "n_categories": stats["n_categories"],
                    "gini": stats["gini"],
                    **self._conditional_iv_columns(stats, alpha),
                }
                for _feature_name, stats in self.feature_stats_.items()
            ]
            df = pd.DataFrame(analysis_data)
            return df.sort_values("iv", ascending=False).round(4)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict probabilities using WOE-transformed features.

        For binary targets: returns 2 probabilities [P(0), P(1)]
        For multiclass targets: returns probabilities for each class [P(0), P(1), P(2), ...]
        """
        # Handle numpy array input
        if isinstance(X, np.ndarray):
            warnings.warn(
                "Input X is a numpy array. Converting to pandas DataFrame with generic column names. "
                "For better control, convert to DataFrame with meaningful column names before passing to predict_proba().",
                UserWarning,
                stacklevel=2,
            )
            column_names = [f"feature_{i}" for i in range(X.shape[1])]
            X = pd.DataFrame(X, columns=column_names)

        X_woe = self.transform(X)
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before predicting probabilities")

        if self.is_multiclass_target:
            return self._predict_multiclass_proba(X)
        # Binary case
        if self.y_prior_ is None or isinstance(self.y_prior_, dict):
            raise ValueError("Model must be fitted before predicting probabilities")
        if self.odds_prior_ is None:
            raise ValueError("Model must be fitted before predicting probabilities")
        woe_score = X_woe.sum(axis=1) + np.log(self.odds_prior_)

        # Convert to probability (simple sigmoid transformation)
        prob = sigmoid(woe_score)
        result = np.column_stack([1 - prob, prob])
        return np.asarray(result, dtype=float)

    def predict_ci(self, X: Union[pd.DataFrame, np.ndarray], alpha=0.05) -> np.ndarray:
        """Predict confidence intervals for predicted probabilities.

        Propagates per-bin WOE standard errors across features using
        variance addition (Var(sum) = sum of Var) and converts the
        resulting logit-scale interval to probabilities via sigmoid.

        For binary targets: returns 2 columns [lower, upper] for class 1 probability
        For multiclass targets: returns 2 columns per class [lower_0, upper_0, lower_1, upper_1, ...]

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Input features to predict confidence intervals for
        alpha : float, default=0.05
            Significance level (0.05 for 95% CI)

        Returns:
        -------
        np.ndarray
            For binary: (n_samples, 2) containing [lower, upper] bounds
            For multiclass: (n_samples, 2*n_classes) containing [lower_0, upper_0, lower_1, upper_1, ...]

        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before calling predict_ci")

        # Handle numpy array input
        if isinstance(X, np.ndarray):
            warnings.warn(
                "Input X is a numpy array. Converting to pandas DataFrame with generic column names. "
                "For better control, convert to DataFrame with meaningful column names before passing to predict_ci().",
                UserWarning,
                stacklevel=2,
            )
            column_names = [f"feature_{i}" for i in range(X.shape[1])]
            X = pd.DataFrame(X, columns=column_names)

        # Get WOE-transformed features
        X_woe = self.transform(X)

        if self.is_multiclass_target:
            return self._predict_multiclass_ci(X, alpha)

        # Binary case — vectorized variance-addition approach
        if self.y_prior_ is None or isinstance(self.y_prior_, dict):
            raise ValueError("Model must be fitted before predicting confidence intervals")
        if self.odds_prior_ is None:
            raise ValueError("Model must be fitted before predicting confidence intervals")

        z_crit = norm.ppf(1 - alpha / 2)

        if self.conditional:
            score, se = self._conditional_score_se(cast(pd.DataFrame, X))
            score = score + np.log(self.odds_prior_)
            return np.column_stack(
                [sigmoid(score - z_crit * se), sigmoid(score + z_crit * se)]
            ).astype(float)

        # Apply binning so category lookups match the fitted mappings
        X_processed = cast(pd.DataFrame, X).copy()
        for col in X_processed.columns:
            if col in self.binners_:
                X_processed[col] = self._apply_binning_to_column(X_processed, col)

        # Build SE matrix with vectorized .map() per feature
        se_matrix = np.zeros_like(X_woe.values)
        for i, col in enumerate(X_processed.columns):
            if col in self.encoders_:
                mapping = self.mappings_[col]
                se_map = mapping["woe_se"].to_dict()
                fallback = float(mapping["woe_se"].mean())
                se_matrix[:, i] = X_processed[col].map(se_map).fillna(fallback).to_numpy()

        # Var(sum of WOEs) = sum of Var(WOE_i)  (features are independent)
        total_se = np.sqrt((se_matrix**2).sum(axis=1))

        # Total WOE score on logit scale
        woe_score = X_woe.values.sum(axis=1) + np.log(self.odds_prior_)

        logit_lower = woe_score - z_crit * total_se
        logit_upper = woe_score + z_crit * total_se

        prob_lower = sigmoid(logit_lower)
        prob_upper = sigmoid(logit_upper)

        result = np.column_stack([prob_lower, prob_upper])
        return np.asarray(result, dtype=float)

    def predict_proba_class(
        self, X: Union[pd.DataFrame, np.ndarray], class_label: Union[int, str]
    ) -> np.ndarray:
        """Predict probabilities for a specific class in multiclass scenarios.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Input features to predict probabilities for
        class_label : int or str
            Class label to predict probabilities for

        Returns:
        -------
        np.ndarray
            Array with shape (n_samples,) containing probabilities for the specified class
        """
        if not self.is_multiclass_target:
            raise ValueError("predict_proba_class() is only available for multiclass targets")

        if class_label not in self.classes_:
            raise ValueError(f"Class '{class_label}' not found. Available classes: {self.classes_}")

        # Get all probabilities
        all_probs = self.predict_proba(X)

        # Find the index of the requested class
        class_idx = self.classes_.index(class_label)

        # Return probabilities for the specified class
        return all_probs[:, class_idx]

    def predict_ci_class(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        class_label: Union[int, str],
        alpha: float = 0.05,
    ) -> np.ndarray:
        """Predict confidence intervals for a specific class in multiclass scenarios.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Input features to predict confidence intervals for
        class_label : int or str
            Class label to predict confidence intervals for
        alpha : float, default=0.05
            Significance level (0.05 for 95% CI)

        Returns:
        -------
        np.ndarray
            Array with shape (n_samples, 2) containing [lower, upper] bounds for the specified class
        """
        if not self.is_multiclass_target:
            raise ValueError("predict_ci_class() is only available for multiclass targets")

        if class_label not in self.classes_:
            raise ValueError(f"Class '{class_label}' not found. Available classes: {self.classes_}")

        # Get all confidence intervals
        all_ci = self.predict_ci(X, alpha)

        # Find the index of the requested class
        class_idx = self.classes_.index(class_label)

        # Extract CI for the specified class (2 columns per class)
        lower_col = class_idx * 2
        upper_col = class_idx * 2 + 1

        return all_ci[:, [lower_col, upper_col]]

    def transform_standardized(
        self,
        X: pd.DataFrame,
        output: str = "woe",
        col_name: Optional[str] = None,
    ) -> pd.DataFrame:
        """Transform features to standardized WOE scores or Wald statistics.

        .. deprecated:: 0.1.7.1
            Use ``transform(X, output="woe_norm")`` or ``transform(X, output="wald")`` instead.
        """
        warnings.warn(
            "transform_standardized() is deprecated. "
            "Use transform(X, output='woe_norm') or transform(X, output='wald') instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        mapped = {"woe": "woe_norm", "wald": "wald"}
        result = self.transform(X, output=mapped.get(output, output))
        if col_name and col_name in result.columns:
            return pd.DataFrame(result[col_name])
        return result

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict outcomes using WOE-transformed features.

        For binary targets: predicts class 1 if WOE score > 0, class 0 otherwise.
        For multiclass targets: predicts the class with the highest WOE score + prior.
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before transforming data")

        # Handle numpy array input
        if isinstance(X, np.ndarray):
            warnings.warn(
                "Input X is a numpy array. Converting to pandas DataFrame with generic column names. "
                "For better control, convert to DataFrame with meaningful column names before passing to predict().",
                UserWarning,
                stacklevel=2,
            )
            column_names = [f"feature_{i}" for i in range(X.shape[1])]
            X = pd.DataFrame(X, columns=column_names)

        if self.is_multiclass_target:
            return self._predict_multiclass(X)
        # Binary case
        woe_score = self.transform(X).sum(axis=1)
        result = (woe_score > 0).astype(int).values
        return np.asarray(result, dtype=int)

    def _detect_numerical_features(self, X: pd.DataFrame) -> list[str]:
        """Detect numerical features that should be binned.

        Returns list of column names that are:
        1. Numerical (using numbers.Number)
        2. Have >= numerical_threshold unique values
        """
        numerical_features: list[str] = []

        numerical_features.extend(
            col
            for col in X.columns
            if pd.api.types.is_numeric_dtype(X[col])
            and X[col].nunique() >= self.numerical_threshold
        )
        return numerical_features

    def _bin_numerical_feature(
        self, X: pd.DataFrame, col: str, y: pd.Series, weight: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """Bin a numerical feature at fit, keeping special codes out of the binning."""
        special = self._special_labels(col, X[col])
        is_special = special.notna()
        if not is_special.any():
            return self._bin_numerical_values(X, col, y, weight)
        masked = X.copy()
        masked.loc[is_special, col] = np.nan
        binned = self._bin_numerical_values(masked, col, y, weight)
        binned[col] = binned[col].astype(object)
        binned.loc[is_special, col] = special[is_special]
        info = self.binning_info_[col]
        info["missing"] = int(info["missing"]) - int(is_special.sum())
        info["special"] = int(is_special.sum())
        return binned

    def _bin_numerical_values(
        self, X: pd.DataFrame, col: str, y: pd.Series, weight: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """Apply binning to a numerical feature and return the binned data.

        Supports both KBinsDiscretizer and decision tree-based binning.
        """
        # Handle missing values
        X_col = X[[col]].copy()
        if hasattr(X_col[col], "isna"):
            mask_missing = X_col[col].isna()
        else:
            # For numpy arrays, use pd.isna
            mask_missing = pd.isna(X_col[col])

        if mask_missing.any():
            # Check if we have enough non-missing values
            X_fit_raw = X_col[~mask_missing]
            if len(X_fit_raw) == 0:
                raise ValueError(f"Column '{col}' has no non-missing values for binning")
            # Ensure X_fit is a DataFrame
            if isinstance(X_fit_raw, pd.DataFrame):
                X_fit: pd.DataFrame = X_fit_raw
            else:
                X_fit = pd.DataFrame(X_fit_raw)
        else:
            # Ensure X_fit is a DataFrame
            if isinstance(X_col, pd.DataFrame):
                X_fit = X_col
            else:
                X_fit = pd.DataFrame(X_col)

        X_col_df = pd.DataFrame(X_col)
        if self.binning_method == "kbins":
            return self._bin_with_kbins(X_col_df, col, mask_missing, X_fit)
        elif self.binning_method == "faiss_kmeans":
            return self._bin_with_faiss_kmeans(X_col_df, col, mask_missing, X_fit)
        else:  # tree method
            # Determine if target is continuous (proportions) or binary
            unique_targets = y.nunique()
            unique_values = sorted(y.unique())
            is_continuous = (
                y.dtype in ["float32", "float64"]
                and (y >= 0).all()
                and (y <= 1).all()
                and unique_targets > 2
            )
            return self._bin_with_tree(
                pd.DataFrame(X_col),
                col,
                y,
                mask_missing,
                X_fit,
                bool(is_continuous),
                weight,
            )

    def _bin_with_kbins(
        self,
        X_col: pd.DataFrame,
        col: str,
        mask_missing: pd.Series,
        X_fit: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply KBinsDiscretizer binning to a numerical feature."""
        # Create and fit the binner
        binner_kwargs = self.binner_kwargs.copy()

        # Set quantile_method to avoid sklearn future warning (only available in sklearn >= 1.7)
        if "quantile_method" not in binner_kwargs:
            with contextlib.suppress(ImportError, AttributeError):
                import sklearn
                from packaging import version

                if version.parse(sklearn.__version__) >= version.parse("1.7.0"):
                    binner_kwargs["quantile_method"] = "averaged_inverted_cdf"
        # Try to create the binner, removing quantile_method if it fails
        try:
            binner = KBinsDiscretizer(random_state=self.random_state, **binner_kwargs)
        except TypeError as e:
            if "quantile_method" not in str(e):
                raise
            # Remove quantile_method and try again
            binner_kwargs.pop("quantile_method", None)
            binner = KBinsDiscretizer(random_state=self.random_state, **binner_kwargs)
        binner.fit(X_fit)

        # Transform all values
        X_binned = X_col.copy()
        if not mask_missing.all():  # If there are any non-missing values
            # Ensure column is object type to accept strings
            X_binned[col] = X_binned[col].astype("object")
            X_binned.loc[~mask_missing, col] = binner.transform(X_fit).ravel()

        # Convert to string categories with meaningful labels
        if hasattr(binner, "bin_edges_"):
            edges = binner.bin_edges_[0]
            bin_labels = _bin_labels(edges)

            # Map ordinal values to labels for non-missing values only
            non_missing_values = X_binned.loc[~mask_missing, col]
            if len(non_missing_values) > 0:
                X_binned.loc[~mask_missing, col] = (
                    non_missing_values.astype(int).map(dict(enumerate(bin_labels))).astype(str)
                )

        # Handle missing values
        if mask_missing.any():
            X_binned.loc[mask_missing, col] = "Missing"

        # Store binner and info
        self.binners_[col] = binner
        self.binning_info_[col] = {
            "values": X_col[col].nunique(),
            "n_bins": len(bin_labels) if hasattr(binner, "bin_edges_") else binner.n_bins,
            "missing": mask_missing.sum(),
            "bin_edges": edges.tolist() if hasattr(binner, "bin_edges_") else None,
            "method": "kbins",
            "monotonic_constraint": self.monotonic_cst.get(col, 0),
        }

        return X_binned

    def _bin_with_tree(
        self,
        X_col: pd.DataFrame,
        col: str,
        y: pd.Series,
        mask_missing: pd.Series,
        X_fit: pd.DataFrame,
        is_continuous: bool = False,
        weight: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """Apply decision tree-based binning to a numerical feature.

        With weights, the tree is fitted with sample_weight; min_samples_leaf and
        min_samples_split still count rows, not weight.
        """
        # Select appropriate tree estimator based on target type
        # pylint: disable=redefined-outer-name
        if self.tree_estimator is None:
            if is_continuous:
                tree_estimator = DecisionTreeRegressor
            else:
                tree_estimator = DecisionTreeClassifier
            # Create and fit the tree
            tree_kwargs = self.tree_kwargs.copy()

            # Add monotonic constraint for this feature if specified
            if col in self.monotonic_cst and self.monotonic_cst[col] != 0:
                # For trees, monotonic_cst expects a list with constraints for each feature
                # Since we're fitting on a single feature, pass a single-element list
                tree_kwargs["monotonic_cst"] = [self.monotonic_cst[col]]

            tree = tree_estimator(**tree_kwargs)
        else:
            # tree_estimator is already an instance, use it directly
            tree = self.tree_estimator

        # Fit tree on non-missing data
        y_fit = y[~mask_missing] if mask_missing.any() else y
        if weight is None:
            tree.fit(X_fit, y_fit)
        else:
            w_fit = (weight[~mask_missing] if mask_missing.any() else weight).to_numpy()
            if w_fit.sum() <= 0:
                raise ValueError(
                    f"Column '{col}' has no positive sample_weight on non-missing rows"
                )
            if not has_fit_parameter(tree, "sample_weight"):
                raise ValueError(
                    "tree_estimator.fit() does not accept sample_weight; "
                    "use an estimator that does, or fit without weights"
                )
            tree.fit(X_fit, y_fit, sample_weight=w_fit)

        # Extract split points from the tree
        split_points = self._extract_tree_splits(tree, col)

        # Create bin edges from split points
        col_data = X_fit[col]
        if hasattr(col_data, "values"):
            col_values = np.asarray(col_data.values, dtype=float)
        else:
            col_values = np.asarray(col_data, dtype=float)
        bin_edges = self._create_bin_edges_from_splits(split_points, col_values)

        # Create bin labels
        bin_labels = _bin_labels(bin_edges)

        # Apply binning
        X_binned = X_col.copy()
        if not mask_missing.all():  # If there are any non-missing values
            # Ensure column is object type to accept strings
            X_binned[col] = X_binned[col].astype("object")

            # Bin the non-missing values
            col_data = X_fit[col]
            if hasattr(col_data, "values"):
                col_values = np.asarray(col_data.values, dtype=float)
            else:
                col_values = np.array(col_data)
            # Custom binning logic to handle right-inclusive intervals correctly
            binned_values: np.ndarray = np.zeros(len(col_values), dtype=int)
            for i, val in enumerate(col_values):
                for bin_idx in range(len(bin_edges) - 1):
                    if bin_edges[bin_idx] < val <= bin_edges[bin_idx + 1]:
                        binned_values[i] = bin_idx
                        break
                else:
                    # Handle edge case where value is exactly at -inf or +inf
                    if val <= bin_edges[0]:
                        binned_values[i] = 0
                    elif val > bin_edges[-1]:
                        binned_values[i] = len(bin_edges) - 2

            X_binned.loc[~mask_missing, col] = binned_values

            # Map ordinal values to labels
            non_missing_values = X_binned.loc[~mask_missing, col]
            if len(non_missing_values) > 0:
                X_binned.loc[~mask_missing, col] = (
                    non_missing_values.astype(int).map(dict(enumerate(bin_labels))).astype(str)
                )

        # Handle missing values
        if mask_missing.any():
            X_binned.loc[mask_missing, col] = "Missing"

        # Store tree and info
        self.binners_[col] = tree
        self.binning_info_[col] = {
            "values": X_col[col].nunique(),
            "n_bins": len(bin_labels),
            "missing": mask_missing.sum(),
            "bin_edges": bin_edges.tolist(),
            "method": "tree",
            "split_points": split_points.tolist() if len(split_points) > 0 else [],
            "monotonic_constraint": self.monotonic_cst.get(col, 0),
        }

        return X_binned

    def _bin_with_faiss_kmeans(
        self,
        X_col: pd.DataFrame,
        col: str,
        mask_missing: pd.Series,
        X_fit: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply FAISS KMeans clustering to a numerical feature."""
        try:
            import faiss
        except ImportError as e:
            raise ImportError(
                "FAISS is required for faiss_kmeans binning method. "
                "Install CPU version: pip install faiss-cpu "
                "or GPU version: pip install faiss-gpu-cu12"
            ) from e

        # Prepare data for FAISS
        col_values = np.asarray(X_fit[col])
        data = col_values.astype(np.float32).reshape(-1, 1)
        d = data.shape[1]  # dimension
        k = self.faiss_kwargs["k"]
        niter = self.faiss_kwargs["niter"]
        verbose = self.faiss_kwargs["verbose"]
        gpu = self.faiss_kwargs["gpu"]

        # Create FAISS KMeans
        faiss_kmeans = faiss.Kmeans(d=d, k=k, niter=niter, verbose=verbose, gpu=gpu)
        faiss_kmeans.train(data)

        # Assign cluster labels
        n_samples = data.shape[0]
        # FAISS search returns (distances, labels) tuple
        # The faiss.extra_wrappers.Kmeans.search method signature differs from base FAISS
        # The wrapper provides a simplified interface that returns (distances, labels)
        # The type stubs don't reflect the wrapper's simplified interface
        # Use cast to work around type checker limitations
        search_method = cast(Any, faiss_kmeans.index.search)
        distances, labels = search_method(data, 1)
        cluster_labels = labels.flatten() + 1  # Convert to 1-based indexing

        # Create bin edges from cluster centroids
        centroids_raw = faiss_kmeans.centroids
        if centroids_raw is None:
            raise ValueError("FAISS KMeans centroids are None - clustering may have failed")
        centroids = centroids_raw.flatten()
        sorted_centroids = np.sort(centroids)

        # Create bin edges: midpoints between consecutive centroids
        bin_edges = np.zeros(len(sorted_centroids) + 1)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        for i in range(len(sorted_centroids) - 1):
            bin_edges[i + 1] = (sorted_centroids[i] + sorted_centroids[i + 1]) / 2

        # Create bin labels
        bin_labels = _bin_labels(bin_edges)

        # Apply binning
        X_binned = X_col.copy()
        if not mask_missing.all():  # If there are any non-missing values
            # Ensure column is object type to accept strings
            X_binned[col] = X_binned[col].astype("object")

            # Map cluster labels to bin labels based on centroid order, not cluster ID order
            # Get the correct mapping from cluster ID to sorted centroid position
            centroid_order = np.argsort(centroids)  # indices that would sort centroids
            cluster_id_to_sorted_position = {
                cluster_id + 1: pos for pos, cluster_id in enumerate(centroid_order)
            }

            # Create mapping from cluster ID to bin label based on centroid position
            cluster_to_bin = {}
            for cluster_id in range(1, k + 1):
                sorted_pos = cluster_id_to_sorted_position[cluster_id]
                cluster_to_bin[cluster_id] = bin_labels[sorted_pos]

            # Write by position: a Series would be aligned on X_binned's row labels, which
            # differ from 0..m-1 when values are missing or the index is not the default
            bins = pd.Series(cluster_labels).map(cluster_to_bin).to_numpy()
            X_binned.loc[~mask_missing, col] = bins

        # Handle missing values
        if mask_missing.any():
            X_binned.loc[mask_missing, col] = "Missing"

        # Store FAISS model and info
        self.binners_[col] = faiss_kmeans
        self.binning_info_[col] = {
            "values": X_col[col].nunique(),
            "n_bins": k,
            "missing": mask_missing.sum(),
            "bin_edges": bin_edges.tolist(),
            "method": "faiss_kmeans",
            "centroids": sorted_centroids.tolist(),
            "monotonic_constraint": self.monotonic_cst.get(col, 0),
            "cluster_to_bin": cluster_to_bin,  # Store the mapping for transform
        }

        return X_binned

    def _extract_tree_splits(self, tree, feature_name: str) -> np.ndarray:
        """Extract split points from a fitted decision tree."""
        if not hasattr(tree, "tree_"):
            raise ValueError("Tree estimator must have a tree_ attribute")

        tree_obj = tree.tree_
        split_points = []

        def extract_splits_recursive(node_id, depth=0):
            if tree_obj.children_left[node_id] != tree_obj.children_right[node_id]:
                # This is a split node
                feature_idx = tree_obj.feature[node_id]
                threshold = tree_obj.threshold[node_id]

                # Only consider splits for our feature (should be 0 for single feature)
                if feature_idx == 0:  # Assuming single feature
                    split_points.append(threshold)

                # Recursively process children
                extract_splits_recursive(tree_obj.children_left[node_id], depth + 1)
                extract_splits_recursive(tree_obj.children_right[node_id], depth + 1)

        extract_splits_recursive(0)
        return np.asarray(sorted(split_points), dtype=float)

    def _create_bin_edges_from_splits(
        self, split_points: np.ndarray, data: np.ndarray
    ) -> np.ndarray:
        """Create bin edges from split points, including min and max boundaries."""
        if len(split_points) == 0:
            # No splits found, create single bin
            result = np.array([-np.inf, np.inf], dtype=float)
            return result

        # Remove duplicate split points and sort
        unique_splits = np.unique(split_points)

        # Ensure we have valid splits that actually divide the data
        min_val: float = float(np.min(data))
        max_val: float = float(np.max(data))

        # Filter out splits that are at the boundaries (they don't create meaningful bins)
        valid_splits = unique_splits[(unique_splits > min_val) & (unique_splits < max_val)]

        if len(valid_splits) == 0:
            # No valid splits found, create single bin
            result = np.array([-np.inf, np.inf], dtype=float)
            return result

        return np.asarray(np.concatenate([[-np.inf], valid_splits, [np.inf]]), dtype=float)

    def get_binning_summary(self) -> pd.DataFrame:
        """Get summary of binning applied to numerical features.

        Returns:
        -------
        pd.DataFrame
            Summary with columns: feature, values, n_bins, missing, special, method

        """
        if not self.binning_info_:
            return pd.DataFrame()

        return pd.DataFrame(
            [
                {
                    "feature": col,
                    "values": info["values"],
                    "n_bins": info["n_bins"],
                    "missing": info["missing"],
                    "special": info.get("special", 0),
                    "method": info.get("method", "unknown"),
                    "monotonic_constraint": info.get("monotonic_constraint", 0),
                }
                for col, info in self.binning_info_.items()
            ]
        )

    def get_tree_estimator(self, feature: str):
        """Get the fitted tree estimator for a numerical feature that was binned using tree method.

        Parameters
        ----------
        feature : str
            Name of the numerical feature to get the tree estimator for

        Returns:
        -------
        sklearn.tree.DecisionTreeClassifier or sklearn.tree.DecisionTreeRegressor
            The fitted tree estimator used for binning this feature

        Raises:
        ------
        ValueError
            If the feature was not binned using tree method or not found
        """
        if not self.is_fitted_:
            raise ValueError("FastWoe must be fitted before calling get_tree_estimator")

        if feature not in self.mappings_:
            raise ValueError(f"Feature '{feature}' not found in fitted features")

        if feature not in self.binners_:
            raise ValueError(
                f"Feature '{feature}' is not a binned numerical feature. "
                f"This function only works with numerical features that were automatically binned."
            )

        # Check if this feature was binned using tree method
        binning_info = self.binning_info_[feature]
        if binning_info.get("method") != "tree":
            raise ValueError(
                f"Feature '{feature}' was not binned using tree method. "
                f"Found method: {binning_info.get('method', 'unknown')}. "
                f"Use get_binning_summary() to see which features used tree binning."
            )

        return self.binners_[feature]

    def get_split_value_histogram(
        self, feature: str, as_array: bool = True
    ) -> Union[np.ndarray, list]:
        """Get the actual split values (bin edges) for a numerical binned feature.

        This function returns the exact numerical thresholds used to create
        the bins for a numerical feature, rather than string representations.

        Parameters
        ----------
        feature : str
            Name of the numerical feature to get split values for
        as_array : bool, default=True
            If True, return as numpy array. If False, return as list.

        Returns:
        -------
        np.ndarray or list
            Array/list of split values (bin edges) used for binning.
            For n bins, returns n+1 edges (including min and max boundaries).
        """
        if not self.is_fitted_:
            raise ValueError("FastWoe must be fitted before calling get_split_value_histogram")

        if feature not in self.mappings_:
            raise ValueError(f"Feature '{feature}' not found in fitted features")

        if feature not in self.binners_:
            raise ValueError(
                f"Feature '{feature}' is not a binned numerical feature. "
                f"This function only works with numerical features that were automatically binned."
            )

        # Get the binning info for this feature
        binning_info = self.binning_info_[feature]

        if binning_info.get("method") == "kbins":
            # For KBinsDiscretizer, get edges from the binner
            binner = self.binners_[feature]
            if not hasattr(binner, "bin_edges_"):
                raise ValueError(
                    f"Unable to extract bin edges for feature '{feature}'. "
                    f"The binner may not support edge extraction."
                )
            edges = binner.bin_edges_[0].copy()
        elif binning_info.get("method") == "tree" and "bin_edges" in binning_info:
            # For tree method, get edges from binning_info
            edges = np.array(binning_info["bin_edges"])
        elif binning_info.get("method") == "faiss_kmeans" and "bin_edges" in binning_info:
            # For FAISS KMeans method, get edges from binning_info
            edges = np.array(binning_info["bin_edges"])
        else:
            raise ValueError(
                f"Unable to extract bin edges for feature '{feature}'. "
                f"Binning info may be incomplete or method not supported."
            )

        # Replace first and last edges with -inf and +inf
        edges[0] = -np.inf
        edges[-1] = np.inf

        if as_array:
            return np.asarray(edges, dtype=float)
        else:
            return edges.tolist()
