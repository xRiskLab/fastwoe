"""FastWoe with sample_weight: weights act as duplicated rows; shares weighted by amount give WOE in money."""

import numpy as np
import pandas as pd
import pytest

from fastwoe import FastWoe, JointWoe


def data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.choice(list("pqrs"), n), "x": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(-1 + 0.8 * (X.a == "p") + 0.6 * X.x)))
    return X, rng.binomial(1, p)


def fit(X, y, w=None, **kw):
    return FastWoe(binning_method="tree", warn_on_numerical=False, **kw).fit(X, y, sample_weight=w)


def test_integer_weights_equal_duplicated_rows():
    X, y = data()
    w = np.where(np.arange(len(y)) % 3 == 0, 2.0, 1.0)
    weighted = fit(X, y, w)
    doubled = fit(pd.concat([X, X[w == 2]], ignore_index=True), np.r_[y, y[w == 2]])
    assert weighted.y_prior_ == pytest.approx(doubled.y_prior_)
    for col in X.columns:
        a, b = weighted.get_mapping(col), doubled.get_mapping(col)
        np.testing.assert_allclose(a["woe"], b["woe"], atol=1e-6)
    np.testing.assert_allclose(weighted.transform(X), doubled.transform(X), atol=1e-6)
    assert weighted.feature_stats_["a"]["gini"] == pytest.approx(
        doubled.feature_stats_["a"]["gini"], abs=1e-9
    )
    assert weighted.feature_stats_["a"]["iv"] == pytest.approx(
        doubled.feature_stats_["a"]["iv"], rel=1e-9
    )


def test_unit_weights_change_nothing():
    X, y = data()
    plain, ones = fit(X, y), fit(X, y, np.ones(len(y)))
    np.testing.assert_allclose(plain.transform(X), ones.transform(X), atol=1e-9)
    assert plain.feature_stats_["x"]["iv"] == pytest.approx(ones.feature_stats_["x"]["iv"])


def test_share_target_weighted_by_amount_gives_money_woe():
    """WOE per bin is ln(share of paid amount / share of unpaid amount) against the prior."""
    rng = np.random.default_rng(1)
    n = 3000
    X = pd.DataFrame({"a": rng.choice(list("pqr"), n)})
    due = rng.uniform(100, 1000, n)
    short = np.clip(rng.beta(1, 4, n) + 0.2 * (X.a == "p"), 0, 1)
    m = FastWoe().fit(X, short, sample_weight=due)
    unpaid, paid = short * due, (1 - short) * due
    g = pd.DataFrame({"a": X.a, "u": unpaid, "p": paid}).groupby("a").sum()
    expected = np.log((g.u / g.u.sum()) / (g.p / g.p.sum()))
    got = m.get_mapping("a").set_index("category")["woe"].reindex(expected.index)
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_invalid_weights_and_unsupported_modes():
    X, y = data(500)
    with pytest.raises(ValueError):
        fit(X, y, -np.ones(len(y)))
    with pytest.raises(ValueError):
        fit(X, y, np.ones(len(y) - 1))
    with pytest.raises(ValueError):
        FastWoe(conditional=True, warn_on_numerical=False).fit(X, y, sample_weight=np.ones(len(y)))
    m = fit(X, y, np.ones(len(y)))
    with pytest.raises(NotImplementedError):
        m.finetune(X, y)


def test_joint_woe_bins_with_the_weights():
    X, y = data()
    w = np.where(np.arange(len(y)) % 3 == 0, 2.0, 1.0)
    weighted = JointWoe(binning_kwargs={"binning_method": "tree", "warn_on_numerical": False}).fit(
        X, y, sample_weight=w
    )
    doubled = JointWoe(binning_kwargs={"binning_method": "tree", "warn_on_numerical": False}).fit(
        pd.concat([X, X[w == 2]], ignore_index=True), np.r_[y, y[w == 2]]
    )
    assert weighted.binner_.binning_info_["x"]["bin_edges"] == pytest.approx(
        doubled.binner_.binning_info_["x"]["bin_edges"]
    )


def test_fit_transform_uses_the_weights():
    X, y = data()
    w = np.where(np.arange(len(y)) % 3 == 0, 2.0, 1.0)
    np.testing.assert_allclose(
        FastWoe(binning_method="tree", warn_on_numerical=False).fit_transform(
            X, y, sample_weight=w
        ),
        fit(X, y, w).transform(X),
    )


def test_weights_on_one_class_only_are_rejected():
    X, y = data(500)
    with pytest.raises(ValueError, match="both events and non-events"):
        fit(X, y, y.astype(float))


def test_zero_weight_bin_fits_with_infinite_se():
    X, y = data(2000)
    w = np.where(X.a == "s", 0.0, 1.0)
    m = fit(X[["a"]], y, w)
    row = m.get_mapping("a").set_index("category").loc["s"]
    assert row["weight"] == 0 and np.isinf(row["woe_se"])
    assert np.isfinite(m.feature_stats_["a"]["iv"])


def test_smooth_auto_and_custom_tree_without_weights_are_rejected():
    X, y = data(500)
    w = np.ones(len(y))
    with pytest.raises(ValueError, match="smooth"):
        FastWoe(encoder_kwargs={"smooth": "auto"}).fit(X, y, sample_weight=w)

    class NoWeightTree:
        def __init__(self):
            from sklearn.tree import DecisionTreeClassifier

            self._t = DecisionTreeClassifier(max_depth=2)

        def fit(self, X, y):
            self._t.fit(X, y)
            self.tree_ = self._t.tree_
            return self

    with pytest.raises(ValueError, match="sample_weight"):
        FastWoe(binning_method="tree", tree_estimator=NoWeightTree(), warn_on_numerical=False).fit(
            X, y, sample_weight=w
        )
