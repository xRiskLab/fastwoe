# Changelog

## Version 0.3.4 (2026-12-12)

### Bug Fixes

- **`SoftmaxWoe` stopped its solver early.** The node models used scikit-learn's default tolerance, which left weights off by up to about 0.004. There is now a `tol` parameter, 1e-6 by default as in `JointWoe`; weights change in the third decimal. An unpenalized fit now agrees with Stata's `mlogit`.

### Documentation

- **`docs/woe_standard_errors.md`**: corrected the confidence interval formulas in section 6, which multiplied the WOE by the margin (the stated results were right), and added the standard error of WOE when the prior is estimated from the same data. `woe_se` itself is unchanged: it is the standard error of the bin's log-odds, and conservative for the WOE.

## Version 0.3.3 (2026-11-30)

**Sample weights in FastWoe**

### New Features

- **`FastWoe.fit(X, y, sample_weight=...)`**: row weights. A row with target t and weight w counts as w * t of an event and w * (1 - t) of a non-event, so weights 2 give the same tables as duplicated rows. With a share target weighted by an amount, such as shortfall (unpaid / due) weighted by the amount due, each bin's WOE is ln(share of unpaid amount / share of paid amount) against the weighted prior. Tree binning, the prior, event rates, IV and Gini use the weights; kbins and FAISS binning still bin by rows. WOE standard errors, IV inference and WOE intervals use Kish's effective number of rows per bin: in a weighted fit's mapping, `good_count` and `bad_count` are these fractional effective counts and a `weight` column holds each bin's total weight. Tree binning's `min_samples_*` limits still count rows. The Somers' D standard error is NaN for weighted fits. `fit_transform()` takes `sample_weight` too. Needs a numeric encoder `smooth` (not "auto"); not supported for multiclass targets, `conditional=True` or `finetune()`.

### Changes

- **`JointWoe` passes `sample_weight` to its default FastWoe binner**, so tree bins are chosen on the weighted data. A custom `Binner` is still fitted on X and y alone. Weighted JointWoe fits with tree binning can get different bins than in 0.3.2.

## Version 0.3.2 (2026-11-23)

**JointWoe; FAISS binning fix**

### New Features

- **`JointWoe`**: WOE tables fitted jointly. One weight per bin of every feature, as in a scorecard, but all tables fitted at once, so evidence that correlated features share is counted once: logistic regression on the one-hot bins with an L2 penalty on the weights (`C`, as in scikit-learn), fitted by lbfgs on a sparse matrix. Takes 0/1 labels or proportions in [0, 1] (soft targets, for distilling a model into a scorecard) and `sample_weight`. `transform()` gives each row's weight per feature, `iv()` the conditional information value of each feature, `get_mapping()` a feature's table with its marginal WOE next to the joint weight; standard errors (`transform(output="se")`) and `predict_ci()` come from the inverse penalized Hessian, including the covariance between features (weight SEs matched the bootstrap in tests). Binning as in `SoftmaxWoe`: FastWoe by default, or any `Binner`. A scikit-learn estimator. Guide: `docs/joint_woe_guide.md`.

### Bug Fixes

- **FAISS k-means binning scrambled the WOE tables at fit.** `binning_method="faiss_kmeans"` wrote each row's cluster through a pandas Series that was aligned on the frame's row labels instead of by position. With any missing value in a column, or a DataFrame index other than 0 to n - 1, rows were counted in other rows' bins, and the fitted WOE was close to noise (in a test, event rates of about 0.5 in every bin where the true rates ran from 0.01 to 0.95). Bins are now written by position. `transform_bins()` was not affected, since it bins from the stored edges. Refit models that used FAISS binning.

### Changes

- **`SoftmaxWoe` moved to the module `fastwoe.fastwoe_softmax`**, next to `fastwoe.fastwoe_joint`, after `fastwoe.fastwoe_multiclass`. The old module path `fastwoe.softmax_woe` is removed: import `SoftmaxWoe` from `fastwoe`, and `Binner` from `fastwoe.fastwoe_softmax`. Binning shared by the two estimators lives in a private mixin.

## Version 0.3.1 (2026-11-16)

**Somers' D standard error**

### Bug Fixes

- **The standard error of Somers' D (Gini) was wrong.** `somersd_se()`, and with it the `somersd_se` and `somersd_ci_lower`/`somersd_ci_upper` that FastWoe reports for each feature, used the row midrank where the delta method needs the row count (the term inherited from the VUROCS R package, against which it had been tested). The error did not shrink with the sample size: on simulated binary data it stayed near 0.07 to 0.08 while the bootstrap standard error fell from 0.048 (n = 500) to 0.027 (n = 5,000), so intervals were up to three times too wide, and reversing the target's labels changed it. It now agrees with DeLong's standard error (to its n - 1 divisors) and with the bootstrap, and is unchanged when the target is reversed. Gini values themselves are unaffected. `docs/somersd_ase.md` is corrected.

## Version 0.3.0 (2026-10-04)

**Multiclass SoftmaxWoe; multiclass probability fixes**

### New Features

- **Multiclass `SoftmaxWoe`.** With three or more classes (any labels) there is one chain per class; `predict_proba` is Bayes' rule, a softmax over classes of log P(class) + log P(x | class), so rows sum to 1, and `predict` returns the most probable label. `transform()` gives, in columns `{feature}_class_{k}`, each feature's contribution to each class's softmax score (log P(bin | earlier bins, k) centered over the classes, as a multinomial logistic regression reports coefficients), with standard errors; `against="rest"` gives one-vs-rest weights, where "not k" is the mixture of the other classes weighted by their prior times the evidence so far (Good's weighted average of factors); `against=label` gives weights against one class. All three add up exactly to the probabilities. Standard errors for the contributions and for weights against a class (`output="se"`), and per-class intervals from `predict_ci` (delta method through the softmax, with the class priors' multinomial variance) covered the truth about 95% of the time in simulation. `node_proba` has a column per class. New attribute `class_log_prior_` (log share of each class); `class_counts_` is keyed by class label, and `prior_log_odds_` is set for binary targets only. Binary targets behave as before; a two-class target must be coded 0/1. Notebook: `examples/notebooks/fastwoe_softmax_multi.ipynb`, the binary notebook's walkthrough for three classes.

### Bug Fixes

- **Multiclass probabilities did not sum to 1.** `predict_proba()` returned each class's one-vs-rest probability unnormalized, so rows summed to anywhere around 1 (0.96 to 1.07 in a test), although the README promised otherwise. Each row is now divided by its total, as scikit-learn's `OneVsRestClassifier` does; `predict()` is unchanged, since normalizing keeps each row's ranking.
- **Multiclass intervals ignored the bins.** `predict_ci()` looked up each feature's WOE standard error by the row's raw value, so a binned numerical feature never matched a bin and every row got the feature's average standard error. Rows are now binned first, as in the binary case, and the lookup is vectorized.

## Version 0.2.0 (2026-10-02)

**Softmax WOE, scikit-learn 1.8 and pandas 3**

### New Features

- **`SoftmaxWoe`**: conditional WOE from a hierarchical softmax. A generative classifier: per class, an autoregressive chain of penalized multinomial logistic regressions, fitted by maximum likelihood of the features given the class; its per-feature weights are Good's conditional weights of evidence under that model and sum exactly to the posterior log-odds. Unlike `FastWoe(conditional=True)` it keeps conditioning where cells run thin instead of falling back to marginal weights, since each feature's node model is shared by every path at its depth. `C` shrinks the nodes toward marginal WOE; `order` fixes the conditioning order and, unlike counted conditional WOE, changes the score as well as the attribution. Numerical features are binned by FastWoe (`binning_kwargs` passes its options), or by any binner with `fit(X, y)` and `transform(X)` passed as `binner=`, `node_proba()` shows each node's class probabilities, and `binner_` keeps the fitted binner. Standard errors: `transform(X, output="se")` gives each weight's delta-method SE and `predict_ci()` an interval for the probability; the nodes are asymptotically independent, so the score's variance is the prior's plus the sum of the weight variances (about 95% coverage in simulation); they are computed on first use, so fitting stays fast. SoftmaxWoe is a scikit-learn estimator: `clone`, `GridSearchCV` (for example over `C`), `cross_val_score` and `Pipeline` work, and it has `predict` and `fit_transform`. Guide: `docs/softmax_woe_guide.md`; notebook: `examples/notebooks/fastwoe_softmax.ipynb`.
- **`special_codes`** (as in optbinning): values of a numerical feature that mean something other than their number, such as `-999` for "no record", are kept out of the binning, so they cannot move the split points, and get a bin of their own with its own WOE, standard error and IV contribution. A list gives one `"Special"` bin in every binned numerical feature; a dict maps features to a list or to `{name: values}` for named bins (`"Special: name"`). Bins are ordered intervals, then special bins, then `"Missing"`; `get_binning_summary()` reports a `special` count. Works with every binning method, conditional WOE and `SoftmaxWoe` (through `binning_kwargs`).
- **`FastWoe.transform_bins()`**: the bin of every value as the encoder groups it; binned numerical features come back as ordered categoricals in numeric order, then `"Missing"`.

### Compatibility

- **scikit-learn 1.8 and pandas 3.** The dependency cap was `scikit-learn<1.8`, so fastwoe could not be installed next to scikit-learn 1.8, including in the current Pyodide release (Python 3.14, scikit-learn 1.8, pandas 3), where `micropip.install("fastwoe")` failed. The cap is now `<1.9`; the test suite passes on scikit-learn 1.8 with pandas 3.

### Removed

- **`requirements.txt`**, a stale `uv export` last refreshed for 0.1.5 that nothing read; `pyproject.toml` lists the dependencies.

### Bug Fixes

- **`get_mapping()` dropped the Missing bin of binned numerical features.** The mapping was reindexed to the interval labels only, so the `Missing` row (and its count) disappeared from the table, although `transform()` scored missing values correctly. It is now listed after the intervals.
- **Fitting on a row subset failed.** With a numpy or list target, `fit()` and `finetune()` gave the target a fresh 0..n-1 index, so after a train/test split (X keeps its original index) binning a numerical feature with missing values raised `IndexingError`. The target is now aligned with X by position, as scikit-learn does.

## Version 0.1.9 (2026-09-25)

**Numeric Binning Fix, Unseen Categories, Conditional WOE, IV Inference & WebAssembly**

### Bug Fixes

- **Bins with the same label were merged.** Bin labels showed edges with one decimal, so on features measured in small decimals (rates, ratios, utilisation) or with close splits, two different bins could get the same label, for example `(0.1, 0.1]` twice. The label is the category WOE is computed on, so those bins were silently merged into one. Labels now use one decimal as before, and more only when one would make two labels equal; ordinary data keeps its labels. All eight copies of the label code are now one helper, so fit, transform and `get_mapping` cannot disagree.
- **Positional `piece_map` keys picked the wrong bins.** `assign_pieces(piece_map=...)` documents integer keys as rows of `get_mapping(feature)`, but translated them through the internal order, which sorts bin labels as strings; for a binned feature the pieces landed on other bins. Keys now follow `get_mapping` rows.
- **Numeric bins at transform time**: `transform()` assigned each tree-binned value to the bin below the one it was fitted in, so values were scored with a neighbouring bin's WOE. Transform now uses the same right-inclusive `(a, b]` intervals as `fit()`.
- **Missing values in numeric features**: a NaN in a feature that had no missing values during fit, or any category unseen at fit, was silently scored as WOE 0 (the prior odds). This is now surfaced (see `unseen` below).

### New Features

- **`FastWoe(unseen="warn" | "prior" | "raise")`**: controls how categories absent from the fitted mapping are handled. The default warns with column and counts; `unseen_counts_` records them after each transform.
- **Conditional WOE (Good's chain rule)**: `FastWoe(conditional=True)` measures each feature's weight within the population selected by the earlier features, so correlated features are not double-counted and the weights add without assuming independence. `transform()`, `predict_proba()`, `predict()`, `predict_ci()` and `get_mapping()` use the conditional weights; `predict_ci()` uses the SE of the joint cell the chain telescopes to. The order defaults to X's column order (`conditional_order=` overrides) and changes attribution, not the score. Cells with fewer than `conditional_min_count` of a class fall back to the marginal weight and are recorded in `conditional_fallbacks_`. Binary targets only; NaN levels form their own cells; unseen categories follow the `unseen` policy. `WeightOfEvidence` explains conditional models as they are: its contributions are the conditional weights and its intervals the joint-cell ones. `output="piecewise"` is not supported with `conditional=True` (a bin has one conditional weight per branch, so there is no single sign to group by).
- **Conditional Information Value**: with `conditional=True`, `get_iv_analysis()`, `get_feature_summary()` and `feature_stats_` add `iv_conditional` (with SE, confidence interval, significance and `conditioned_on`): the IV each feature adds given the features before it. Conditional IVs sum to the joint IV; `iv` stays the marginal IV.
- **`export_text()`**: prints the conditional weights as a tree, like `sklearn.tree.export_text`, with a header naming the target and conditioning order, and each node's weight, 95% interval, size, event rate and fallback marker; the intervals are drawn as bars on a shared scale with a zero line. `max_depth=` truncates; `bar_width=0` hides the bars. The target's name is kept as `target_name_`.
- **Lightweight imports**: `fastwoe` loads its submodules on first use, so `fastwoe.metrics` and `fastwoe.plots` import without scikit-learn, loguru or rich.

### Changed (breaking)

- **`finetune()` and `assign_pieces()` return `None`** instead of the encoder. Both modify the fitted encoder in place, and a method that mutates should not also return `self` (as with `list.sort`): `woe.finetune(X, y).predict_proba(X)` read as if it produced a new model. Call them as statements: `woe.finetune(X, y)` then `woe.predict_proba(X)`. `fit()` still returns `self`, as the scikit-learn estimator API requires.

### Information Value inference

- **`iv_se` now uses the full delta method.** Both the WOE values and the weights `(b - g)` are estimated from the same counts; the previous formula treated them as independent and understated the SE by about 30% (holding the weights fixed, as `sqrt(sum (b - g)^2 (1/n_bad + 1/n_good))` does, understates it by about half). Validated against simulation. Reported SEs and intervals are wider than in 0.1.8.
- **`iv_pvalue` and a chi-square significance test.** `iv_significance` was "CI lower bound > 0", which relies on IV being normal near 0; it is not (it is never negative and behaves like a chi-square statistic). It is now `iv_pvalue < alpha` from the test `n_eff * IV ~ chi2(k - 1)`, computed as Pearson's X² so that bins holding one class count as evidence rather than being dropped. Calibrated in simulation (about 5% rejections at alpha = 0.05 on useless features). Also for multiclass.
- **SE counts come from `bad_count` / `good_count`**, not `count * event_rate`: the smoothed event rate turned a bin with no goods into a tiny positive count that inflated the SE (0.43 instead of 0.012 on one tree-binned feature).
- **Conditional IV**: `iv_conditional_se` is the delta-method SE of `IV(E1, E2) - IV(E1)`, the nested form of the conditional IV, and `iv_conditional_pvalue` a stratified chi-square test that a feature adds nothing within the earlier features' groups.

### WebAssembly (Pyodide)

- **numba is no longer installed under WebAssembly** (`numba; sys_platform != "emscripten"`); it has no wasm build, which made `fastwoe` uninstallable in Pyodide. Where numba is missing, the same Somers' D functions run as plain Python: the calculation is unchanged and gives identical integer pair counts, just without compilation. In Pyodide 0.27.7: Somers' D on 200,000 rows in 1.1s (binary target) to 3.3s (continuous), and `FastWoe.fit` on 10 numeric features x 50,000 rows in 1.6s (0.7s natively with numba). No warning is shown under WebAssembly.
- Fixed a 64-bit integer assumption in the conditional transform that failed on 32-bit WebAssembly.

### Maintenance

- **No `# type: ignore` or `# noqa` left** (64 removed). Most were stale (leftovers from the removed `ty` checker, or redundant under the mypy config); the rest were fixed at the source: `y_prior_` is typed `Optional`, `finetune()` checks the prior explicitly, `logger` and `njit` are declared once, and the unused `TYPE_CHECKING` imports are gone. FAISS binning uses the public `faiss.Kmeans`.
- **Docstrings pass pydocstyle (Google convention) with no ignored rules**, and ruff now enforces it: the D100-D107, D200, D205, D212, D400 and D415 exemptions are removed. `marginal_somersd_selection` documents all its arguments and its return value (the parameter list was `...` placeholders).
- **Type checking passes again**: fixed the mypy errors that failed the Type Checking workflow since 0.1.8, across current and older `pandas-stubs`. mypy's `python_version` is now 3.10, the oldest mypy 2.x supports; runtime support for Python 3.9 is unchanged.

### Docs

- `examples/notebooks/fastwoe_piecewise.ipynb` runs on simulated data instead of a CSV that was not in the repository, labels the pieces correctly (positive WOE is higher risk), and reports log loss alongside Gini.
- New notebook `examples/notebooks/fastwoe_conditional.ipynb`: double counting under marginal WOE, the tree of conditional weights, what the conditioning order changes, conditional IV, calibration of four models, fallbacks, and explaining a prediction with `WeightOfEvidence`.
- Fixed the README link to `docs/woe_standard_errors.md`.

## Version 0.1.8 (2026-06-12)

**Piecewise WOE Output Mode (Anderson, 2015)**

### New Features

- **`transform(X, output="piecewise")`**: Piecewise weight-of-evidence per Anderson (2015)
  - New `PiecewiseWoeMixin` groups WOE bins into pieces, so each piece gets its own logistic-regression coefficient
  - `assign_pieces()` supports sign-based auto-assignment and custom piece maps
  - Raises for multiclass targets (binary/continuous only)
  - Added `"piecewise"` to the valid `transform()` output modes
- Includes `docs/piecewise_woe_guide.md` and `examples/notebooks/fastwoe_piecewise.ipynb`

> Bundles the previously unpublished 0.1.7.1 (unified transform API) and 0.1.7.2 (predict_ci variance fix) changes — see entries below.

## Version 0.1.7.2 (2026-05-03)

**Fix predict_ci: correct variance propagation and vectorize**

### Bug Fixes

- **`predict_ci()`**: Fixed confidence interval calculation for predicted probabilities
  - Previous: summed per-feature CI bounds (SE additive), producing overly conservative intervals
  - Corrected: variances add across independent features, `SE(total) = √(Σ SE_i²)`
  - See Section 3 of the WOE standard errors paper for the derivation

### Performance

- **`predict_ci()`**: Replaced double nested loop (O(n_rows × n_features) `.iloc` calls) with vectorized `.map()` per feature — significant speedup on large datasets

## Version 0.1.7.1 (2026-05-03)

**Unified Transform API & Cleanup**

### New Features

- **`transform(X, output=...)` unified API**: All WOE-derived outputs via a single method
  - `"woe"`: WOE values (default, unchanged behavior)
  - `"woe_norm"`: Normalized WOE scores (WOE / SE)
  - `"wald"`: Wald statistic per feature ((WOE + prior log-odds) / SE)
  - `"woe_upper_ci"`: Upper 95% confidence bound of WOE
  - `"woe_lower_ci"`: Lower 95% confidence bound of WOE

### Deprecated

- **`transform_standardized()`**: Use `transform(X, output='woe_norm')` or `transform(X, output='wald')` instead. Emits `DeprecationWarning`.

### Cleanup

- Removed `ty` type checker — project now uses `mypy` only
- Removed dead try/except plotting guard in `__init__.py`
- Removed `.cursor/` from git tracking

## Version 0.1.7 (2026-04-11)

**WOE Recalibration & Somers' D Standard Errors**

### New Features

- **`finetune(X_new, y_new)`**: WOE recalibration without redevelopment
  - Updates WOE values using new data while preserving bin structure (edges, categories)
  - Pass a full DataFrame to update all features, or a single-column DataFrame for one
  - Bins absent from new data retain their original WOE (with warning)
  - Unknown columns are skipped (with warning)
  - `update_prior=True` shifts the global prior and warns about stale features
  - Returns `self` for method chaining

- **Asymptotic Standard Errors of Somers' D**: Uncertainty quantification via Goktas & Oznur (2011)
  - Contingency-table ASE using per-cell concordant/discordant counts and the delta method
  - Works for binary, ordinal, and continuous targets (for binary targets Somers' D = Gini)
  - New `somersd_se()` function in `fastwoe.metrics`
  - New fields in `feature_stats_` and `get_feature_stats()`: `somersd_se`, `somersd_ci_lower`, `somersd_ci_upper`
  - Returns NaN gracefully for degenerate inputs

### Internal

- Extracted `_apply_binning_to_column()` helper from `transform()` for reuse by `finetune()`
- Added `_recalibrate_feature()` private method encapsulating per-feature recalibration logic

### Testing

- Added `TestFinetune` class with 13 test cases covering single-feature, full-DataFrame, numerical/categorical, error handling, prior update, missing bins, transform-after-finetune, and method chaining
- All 132 tests passing

### Examples

- Added `examples/notebooks/fastwoe_finetuning.ipynb` demonstrating recalibration workflow

## Version 0.1.6 (2026-01-07)

**Stable Release: Type Safety, Robustness & Code Quality** 🎯

### ✨ Improvements
- **Complete Type Safety**: All type checking passes with both `ty` and `mypy` type checkers
  - Full type annotations throughout the codebase
  - Proper type narrowing for `Optional` and `Union` types
  - Handled complex pandas/numpy/faiss type scenarios
- **Robust Numba Import**: Added fallback mechanism for numba/llvmlite compatibility issues
  - Graceful degradation when numba fails to import (common in some Python 3.12 environments)
  - Code continues to work without JIT compilation (with performance trade-off)
  - Clear warning messages when fallback is used
- **Enhanced Compatibility Testing**: Improved test robustness for cross-version compatibility
  - Better error handling for known environment-specific issues
  - More reliable test execution across Python and scikit-learn versions

### 🔧 Technical Improvements
- Added comprehensive type hints for better IDE support and static analysis
- Improved error handling for edge cases (numba/llvmlite, matplotlib optional dependencies)
- Enhanced code quality with strict type checking (no shortcuts or lenient mode)
- Fixed all type-related errors across the codebase

### 📦 Dependencies
- No changes to core dependencies
- Enhanced type checking support with `pandas-stubs`

### 🐛 Bug Fixes
- Fixed `UnboundLocalError` in `interpret_fastwoe.py` for `sample_series` variable
- Fixed `AttributeError` for matplotlib `Axes` type hints when matplotlib is optional
- Fixed compatibility test failures related to numba/llvmlite memory issues

## Version 0.1.6a3 (2025-12-14)

**Alpha Release: CAP Curves, Styled Display, MSD Feature Selection & Enhanced Metrics** 📊

### ✨ New Features
- **CAP Curve Visualization** (`plot_performance`): Unified function for binary (PD) and continuous (LGD) targets with multi-model support
- **Weighted Somers' D**: Numba-optimized weighted implementation for EAD-weighted Gini calculations
- **Rich HTML Display** (`fastwoe.display`): Styled DataFrames for Jupyter with decorator-based styling (`@iv_styled`, `@styled`)
- **WOE Visualization** (`visualize_woe`): Horizontal bar charts showing WOE impact per category
- **Marginal Somers' D Feature Selection** (`marginal_somersd_selection`): Residual-based forward selection using rank correlation, works with both binary and continuous targets
- **Somers' D Shapley Values** (`somersd_shapley`): Shapley value decomposition for feature contribution analysis

### 🔧 API Changes
- New: `plot_performance()`, `visualize_woe()`, `StyledDataFrame()`, `style_iv_analysis()`, `style_woe_mapping()`
- New: `marginal_somersd_selection()` in `fastwoe.screening` (renamed from `fastwoe.modeling`)
- New: `somersd_shapley()` for Shapley value decomposition
- Enhanced: `somersd_yx(y, x, weights=None)` now supports weighted calculations
- Changed: `somersd_clustered_matrix()` now binary-only (raises `ValueError` for non-binary labels)

### 📊 Documentation
- Added: `docs/marginal_somersd_guide.md` - Comprehensive guide with algorithm flowchart and variance decomposition diagrams
- Added: `examples/msd_feature_selection.ipynb` - Example notebook demonstrating MSD feature selection

### 📦 Dependencies
- Added: `loguru>=0.7.0`, `matplotlib>=3.5.0`

## Version 0.1.5 (2025-12-09)

**Performance Fix & Code Cleanup**: Eliminated DataFrame fragmentation warning and removed debug statements

- **Bug Fixes**:
  - **DataFrame Fragmentation Warning**: Fixed `PerformanceWarning: DataFrame is highly fragmented` in `transform()` method
    - Root cause: Iteratively adding columns to DataFrame with `woe_df[col] = woe_values` caused memory fragmentation
    - Solution: Collect all WOE columns in a dictionary first, then create DataFrame in one operation
    - Performance improvement: Eliminates repeated memory reallocation during transform
    - User impact: No more annoying performance warnings when transforming data
  - **Debug Print Statement**: Removed leftover debug `print("FAISS is available:", faiss)` statement in FAISS KMeans binning
    - Cleaned up console output when using `binning_method='faiss_kmeans'`
  - **Code Quality**: Improved transform method efficiency following pandas best practices

- **Technical Details**:
  - Changed from: `for col in columns: woe_df[col] = values` (causes fragmentation)
  - Changed to: `woe_columns = {col: values for col in columns}; woe_df = pd.DataFrame(woe_columns)` (single allocation)
  - Follows pandas recommendation to use `pd.concat(axis=1)` or dict-based DataFrame construction

- **Testing**:
  - All 102 tests passing successfully ✅
  - Verified no fragmentation warnings with multi-feature datasets
  - Backward compatible: transform output unchanged

## Version 0.1.5rc1 (2025-10-26)

**Clean API Refactoring & Pythonic Input Handling**: Release candidate with major UX improvements

- **Clean API Architecture**:
  - **Eliminated Conversion Logic**: Replaced 30+ lines of repetitive numpy/pandas conversion code with clean helper methods
    - Introduced `_ensure_dataframe()`, `_ensure_series()`, and `_validate_constraints()` helper methods
    - Clean, single-line conversion: `X = self._ensure_dataframe(X); y = self._ensure_series(y)`
    - Improved code maintainability and readability dramatically
  - **Smart Feature Naming**: Automatic detection of meaningful feature names from monotonic constraints
    - When numpy arrays are passed with monotonic constraints, uses constraint keys as column names
    - Example: `monotonic_cst={"Application_Score": -1}` automatically names the feature "Application_Score"
    - Eliminates need for manual DataFrame conversion in most cases
  - **1D Array Handling**: Properly handles 1D numpy arrays by auto-reshaping to 2D
    - Fixes `IndexError: tuple index out of range` when accessing `X.shape[1]` on 1D arrays
    - Seamless handling: `encoder.fit(x, y)` where `x` is 1D numpy array now works perfectly
  - **Consistent Transform Behavior**: Uses fitted column names in transform method for consistency
    - `_ensure_dataframe(X, use_fitted_names=True)` preserves names from fit phase

- **User Experience Improvements**:
  - **No More Warnings for Standard Usage**: Removed annoying warnings for common numpy array inputs
  - **Intuitive API**: Users can pass 1D arrays with meaningful constraint names seamlessly
  - **Backward Compatibility**: All existing functionality preserved, new features are additive
  - **Pythonic Design**: Follows Python principles of "it should just work" for common use cases

- **Example Usage** (now works seamlessly):
  ```python
  # Clean, intuitive usage - no more ugly conversion warnings!
  encoder = FastWoe(
      binning_method="tree",
      monotonic_cst={"Application_Score": -1}
  )
  encoder.fit(x, y)  # x can be 1D numpy array - works perfectly!
  ```

## Version 0.1.5a1 (Previous)

**Multiclass WOE Refactoring & Bug Fixes**: Major code organization improvements and multiclass prediction fixes

- **Code Organization**:
  - **Multiclass Separation**: Extracted multiclass functionality into dedicated `fastwoe_multiclass.py` module
    - Created `MulticlassWoeMixin` class for clean separation of concerns
    - FastWoe now inherits multiclass capabilities through mixin pattern
    - Improved maintainability and testability of multiclass code
    - Reduced main `fastwoe.py` file complexity by ~300 lines
  - **Type Stubs**: Added `typings/` folder with stub files for better IDE support
    - Included type stubs for scipy modules (special, stats)
    - Improves type checking and autocomplete in IDEs
    - Added `py.typed` marker for PEP 561 compliance
  - **Better Architecture**: Cleaner separation between binary and multiclass WOE logic
  - **Reusability**: Multiclass mixin can be reused for other WOE implementations

- **Multiclass WOE Bug Fixes**:
  - **Fixed Missing Parameter Bug**: Added missing `X` parameter to `_create_mapping_df()` method
    - Previously caused "divide by zero" warnings with all counts showing as 0
    - Fixed by passing `X` DataFrame from `_create_multiclass_encoders()` to enable proper count calculation
  - **Fixed Array Flattening Issue**: Enhanced `_transform_multiclass()` to properly handle 2D arrays from TargetEncoder
    - Added proper check: `if isinstance(event_rate, np.ndarray) and event_rate.ndim == 2: event_rate = event_rate.flatten()`
    - Previously caused NaN values that made LogisticRegression fail
  - **Fixed WOE Calculation Formula**: Removed incorrect epsilon addition
    - Previous: `odds_prior = (self.y_prior_[class_label] + 1e-10) / (1 - self.y_prior_[class_label] + 1e-10)`
    - Corrected: `odds_prior = self.y_prior_[class_label] / (1 - self.y_prior_[class_label])`
  - **Fixed Probability Prediction Logic**: Corrected `_predict_multiclass_proba()` implementation
    - Implemented proper simple-vs-composite hypothesis framework (Good, 1950)
    - Fixed formula: `log_posterior_odds = class_woe + log_prior` then `sigmoid(log_posterior_odds)`
    - Removed double sigmoid application bug
    - Fixed loop storage issue where `log_posterior_odds` was computed but never stored in output matrix
    - Added proper enumeration: `for i, class_label in enumerate(self.classes_)` with `woe_scores[:, i] = log_posterior_odds`

- **Monotonic Constraints Bug Fix**:
  - **Fixed Infinity Parsing**: Enhanced `_apply_isotonic_constraints()` to properly handle infinity symbols in bin labels
    - Added handling for `"-∞"` and `"∞"` strings in bin edge parsing
    - Implemented proper bin center calculation for infinite bounds:
      - Left-infinite bins: use `end - 1` as center
      - Right-infinite bins: use `start + 1` as center
    - Fixed bug where isotonic regression would fail on bins like `(-∞, 3.0]` and `(28.5, ∞)`

- **Testing & Quality**:
  - All 156 tests passing successfully ✅
  - Test coverage: 73% overall (1651 statements, 448 missed)
  - Comprehensive coverage of multiclass functionality
  - Verified monotonic constraints work across all binning methods
  - Type checking: All checks passing with `ty check`
  - Linting: All checks passing with `ruff check` and `ruff format`

- **Examples**:
  - **Updated**: `examples/fastwoe_multiclass.ipynb` with corrected probability calculations
  - **Updated**: `examples/fastwoe_monotonic.ipynb` with proper parameter name (`monotonic_cst`)

## Version 0.1.4.post2

**Monotonic Constraints Support**: Complete implementation across all binning methods

- **New Features**:
  - **Monotonic Constraints**: Added comprehensive monotonic constraints support for credit scoring compliance
    - **Tree Method**: Native scikit-learn monotonic constraints (`monotonic_cst` parameter)
    - **KBins Method**: Isotonic regression post-processing to enforce constraints
    - **FAISS KMeans Method**: Isotonic regression post-processing to enforce constraints
    - **Constraint Values**: `1` (increasing), `-1` (decreasing), `0` (no constraint)
    - **Validation**: Comprehensive input validation with clear error messages
    - **Binning Info**: Monotonic constraints stored in `binning_info_` and displayed in summaries
  - **Isotonic Regression Integration**: Added `_apply_isotonic_constraints` method
    - Uses scikit-learn's `IsotonicRegression` for KBins and FAISS methods
    - Enforces monotonic patterns on WOE values after initial binning
    - Handles bin center extraction and constraint application
  - **Comprehensive Testing**: Added extensive test coverage for monotonic constraints
    - Tests for all binning methods (Tree, KBins, FAISS)
    - Tests for multiclass and continuous targets
    - Tests for edge cases and validation
    - Tests for backward compatibility
  - **Enhanced Documentation**: Updated README and examples
    - Added detailed monotonic constraints section with examples
    - Updated API reference with `monotonic_cst` parameter
    - Created comprehensive example (`examples/fastwoe_monotonic.py`)

- **API Changes**:
  - **FastWoe**: Added `monotonic_cst` parameter to constructor
    - Type: `dict[str, int]` mapping feature names to constraint values
    - Default: `None` (no constraints applied)
    - Validation: Ensures valid constraint values (-1, 0, 1) and feature names
  - **Binning Summary**: Added `monotonic_constraint` column to `get_binning_summary()`
  - **Binning Info**: Added `monotonic_constraint` field to `binning_info_`

- **Bug Fixes**:
  - Fixed bare `except:` clause in isotonic constraints implementation
  - Updated test for unsupported methods warning (now tests invalid method instead)
  - Fixed FAISS API compatibility issue with `index.search` method

- **Examples**:
  - **New**: `examples/fastwoe_monotonic.py` - Comprehensive monotonic constraints demonstration
    - Shows all binning methods with constraints
    - Compares KBins strategies (uniform, quantile, kmeans)
    - Analyzes monotonic patterns and performance
    - Provides readable table outputs instead of plots

- **Technical Details**:
  - **Tree Method**: Uses scikit-learn's native `monotonic_cst` parameter
  - **KBins/FAISS Methods**: Applies isotonic regression after WOE calculation
  - **Performance**: Constraints may slightly affect performance but ensure business logic compliance
  - **Compatibility**: Fully backward compatible - existing code works unchanged

## Version 0.1.4.post1

**Bug Fix Release**: Fixed pyrefly type checking comments appearing in output

- **Bug Fixes**:
  - Fixed `# pyrefly: ignore` comments being printed in `WeightOfEvidence.summary()` output
  - Migrated from `pyrefly` to `ty` type checker
  - Updated all type checking comments to use standard `# type: ignore[error-code]` format
  - Fixed f-string formatting issues in summary method

- **Infrastructure**:
  - **Type Checking Migration**: Complete migration from `pyrefly` to `ty`
    - Moved `ty.toml` configuration into `pyproject.toml`
    - Updated GitHub Actions workflow to use `ty`
    - Updated Makefile targets for `ty` commands
    - Updated documentation for new type checking setup
  - **Dependencies**: Updated dev dependencies to use `ty>=0.0.1a21`

## Version 0.1.4 (Current)

**Multiclass Support & Enhanced Tree Binning**: Major feature additions and API improvements

- **New Features**:
  - **Multiclass WOE Support**: Added one-vs-rest Weight of Evidence encoding for multiclass targets
    - Automatic detection of multiclass targets (3+ unique values, not continuous proportions)
    - One-vs-rest binary encoding for each class against all others
    - Multiple output columns per feature: `feature_class_0`, `feature_class_1`, etc.
    - Support for both integer and string class labels
    - Class-specific priors stored in `y_prior_` dictionary
  - **Enhanced Tree Binning**: Improved decision tree-based numerical feature binning
    - Fixed NaN values in last bin issue with proper right-inclusive binning `(a, b]`
    - Added `get_tree_estimator(feature)` method to access underlying scikit-learn trees
    - Optimized default parameters for credit scoring: `max_depth=3`, `random_state=42`
    - Simplified default tree parameters (removed `min_samples_leaf`, `min_samples_split`)
  - **Unified Binner Parameters**: Streamlined API with single `binner_kwargs` parameter
    - Replaced separate `tree_kwargs` and `faiss_kwargs` with unified approach
    - Backward compatibility maintained for existing parameter names
    - Cleaner API: `FastWoe(binning_method="tree", binner_kwargs={"max_depth": 2})`

- **API Changes**:
  - **Default Binning Method**: Changed from `"kbins"` to `"tree"` for numerical features
  - **New Method**: `get_tree_estimator(feature)` to access fitted decision tree estimators
  - **Enhanced Target Detection**: Automatic multiclass detection with `is_multiclass_target` attribute
  - **Class Information**: Added `classes_` and `n_classes_` attributes for multiclass targets

- **Fixed**:
  - **Tree Binning NaN Bug**: Resolved issue where last bin always contained NaN values
  - **Binning Logic**: Implemented proper right-inclusive binning `(a, b]` instead of `np.digitize`
  - **Split Point Handling**: Improved `_create_bin_edges_from_splits` to handle duplicate splits
  - **Test Coverage**: Added comprehensive tests for multiclass and tree binning edge cases

- **Documentation & Examples**:
  - **New Example**: `examples/fastwoe_multiclass.py` demonstrating multiclass WOE usage
  - **Comprehensive Tests**: Added `TestMulticlassWoe` class with 9 test methods
  - **Updated Documentation**: Clarified multiclass WOE concept and usage patterns

- **Performance & Reliability**:
  - **Credit Scoring Optimization**: Default tree parameters optimized for 4-8 bins per feature
  - **Reproducible Results**: `random_state=42` as default for consistent binning
  - **Memory Efficiency**: Improved handling of multiclass target encoding
  - **Error Handling**: Enhanced validation for multiclass target types

## Version 0.1.3.post1

**Enhanced Statistical Analysis**: Added IV standard errors and Series support

- **New Features**:
  - **IV Standard Errors**: Added statistical rigor to Information Value calculations
    - `get_iv_analysis()` method for detailed IV analysis with confidence intervals
    - IV standard errors calculated using delta method with WOE variance propagation
    - Statistical significance testing for IV values (confidence intervals)
    - Enhanced `feature_stats_` with `iv_se`, `iv_ci_lower`, `iv_ci_upper` fields
  - **Mathematical Framework**: Implements proper uncertainty quantification for IV
    - Delta method for variance propagation: `Var(IV) ≈ Σ (bad_rate - good_rate)² * Var(WOE)`
    - Sampling variance corrections for rate differences
    - Normal approximation confidence intervals with lower bound ≥ 0

- **Fixed**:
  - **Series Input Support**: Resolved `'Series' object has no attribute 'columns'` error when passing Series to `fit()`/`transform()`
  - **Enhanced Input Handling**: Both methods now accept `pd.Series`, `pd.DataFrame`, and `np.ndarray` uniformly
  - **Automatic Conversion**: Series converted to single-column DataFrames with appropriate column names
  - **Updated Type Hints**: Method signatures now include `pd.Series` support

- **API Enhancements**:
  - **New Method**: `get_iv_analysis(col=None, alpha=0.05)` for comprehensive IV statistics
  - **Enhanced Feature Stats**: All feature statistics now include IV uncertainty measures
  - **Statistical Significance**: Automatic classification of IV significance based on confidence intervals

- **User Experience Improvements**:
  - **Silent Numerical Binning**: Changed default `warn_on_numerical=False` since numerical feature binning is now a core feature
  - **Cleaner Output**: No warnings by default for automatic binning (KBinsDiscretizer, FAISS KMeans, Decision Tree)
  - **Optional Warnings**: Users can still enable warnings with `warn_on_numerical=True` if desired

## Version 0.1.3

**Stable Release**: Enhanced input handling and Series support

- **Major Improvements**:
  - **Series Input Support**: `FastWoe.fit()` and `FastWoe.transform()` now accept `pd.Series` inputs
  - **Automatic Conversion**: Series are automatically converted to single-column DataFrames with appropriate column names
  - **Enhanced Type Hints**: Updated method signatures to include `pd.Series` in Union types
  - **Comprehensive Warnings**: Informative warnings guide users about automatic conversions

- **Bug Fixes**:
  - **Fixed Series AttributeError**: Resolved `'Series' object has no attribute 'columns'` error when passing Series to fit/transform
  - **Consistent API**: Both fit and transform methods now handle Series, DataFrame, and numpy array inputs uniformly

- **Testing**:
  - All existing tests continue to pass
  - Added comprehensive Series support verification
  - Verified compatibility with named and unnamed Series
  - Tested numerical Series with automatic binning

## Version 0.1.2a

**Alpha Release**: Stable dependency resolution and full Python 3.9-3.12 + NumPy 2.0 support

- **Major Improvements**:
  - **Simplified Dependencies**: Unified scikit-learn constraint `>=1.3.0,<1.7.0` (resolves to 1.6.1) across all Python versions
  - **Universal Compatibility**: Works seamlessly with Python 3.9-3.12 and NumPy 2.0
  - **Resolved Dependency Conflicts**: Eliminated `uv sync --dev` resolution errors
  - **NumPy 2.0 Support**: Full compatibility without ComplexWarning import issues
  - **FAISS Integration**: Verified working with latest FAISS + NumPy 2.0
  - **Bug Fix**: Added proper NumPy array support in `FastWoe.transform()` method

- **Testing**:
  - All 107 core tests pass
  - All 4 compatibility tests pass
  - Verified across Python 3.9 (NumPy 1.x) and Python 3.12 (NumPy 2.0)

## Version 0.1.2.post12

- **Fixed**:
  - **Compatibility Test Versions**: Updated to use scikit-learn 1.3.2 for Python 3.9 and scikit-learn 1.7.2 for Python 3.12
  - **NumPy 2.0 Support**: scikit-learn 1.7.2 properly supports NumPy 2.0 without ComplexWarning import errors
  - **Dependency Installation**: Fixed NumPy constraint installation to ensure correct versions are installed
  - **Test Matrix**: Simplified compatibility test matrix to focus on critical combinations

## Version 0.1.2.post11

- **Fixed**:
  - **CI Workflow Separation**: Separated main CI tests from compatibility tests to prevent failures
  - **Main CI**: Now skips compatibility tests with `-m "not compatibility"` to avoid scikit-learn/NumPy conflicts
  - **Compatibility Workflow**: Updated to use scikit-learn 1.5.2 for Python 3.12 + NumPy 2.0 support
  - **Test Organization**: Main CI runs 107 core tests, compatibility workflow runs 4 compatibility tests separately

## Version 0.1.2.post10

- **Fixed**:
  - **CI Compatibility Test**: Fixed dependency installation order and added version debugging
  - **scikit-learn Version**: Ensured scikit-learn 1.4.2 is correctly installed for NumPy 2.0 compatibility
  - **Installation Process**: Improved dependency resolution by installing all packages at once

## Version 0.1.2.post9

- **Fixed**:
  - **CI Compatibility Test**: Fixed Python 3.12 + NumPy 2.0 compatibility test by using scikit-learn 1.4.2 instead of latest
  - **ComplexWarning Import Error**: Resolved scikit-learn import error with NumPy 2.0 by pinning to compatible version
  - **Test Matrix Update**: Updated compatibility test to use scikit-learn 1.4.2 which supports NumPy 2.0

## Version 0.1.2.post8

- **Fixed**:
  - **NumPy 2.x Compatibility**: Removed `numpy<2.0` constraint to allow NumPy 2.x installation
  - **FAISS NumPy 2.x Support**: Updated FAISS dependency to `>=1.12.0` for full NumPy 2.x compatibility
  - **Dependency Resolution**: Fixed dependency conflicts when using `uv add "numpy>2.0.0"` with `fastwoe[faiss]`

## Version 0.1.2.post7

- **Fixed**:
  - **Python 3.12 Support**: Updated `faiss-cpu` dependency to `>=1.12.0` to support Python 3.12
  - **Compatibility Test**: Fixed failing compatibility test for Python 3.12 + latest sklearn

## Version 0.1.2.post6

- **Fixed**:
  - **FAISS Import Path**: Fixed `AttributeError: module 'faiss' has no attribute 'KMeans'` by using correct import path `faiss.extra_wrappers.Kmeans`
  - **FAISS NumPy Compatibility**: Updated `faiss-cpu` dependency from `>=1.7.0` to `>=1.12.0` for Python 3.12 support and better NumPy 2.x compatibility
- **Added**:
  - **Comprehensive FAISS Documentation**: Added troubleshooting section with solutions for common FAISS import errors
  - **Compatibility Notes**: Clear guidance on FAISS version requirements for different NumPy versions
  - **Verification Code**: Added test snippet for users to verify FAISS installation

## Version 0.1.2.post5

- **Fixed**:
  - **Numpy Array Support in Transform**: Fixed `AttributeError` when passing numpy arrays to `FastWoe.transform()`
    - Added automatic conversion of numpy arrays to pandas DataFrames with generic column names
    - Consistent behavior with `fit()` method which already supported numpy arrays
    - Added appropriate warning messages for users about column name conversion
    - Resolves issue where `encoder.transform(x_grid.reshape(-1, 1))` would crash with `'numpy.ndarray' object has no attribute 'index'`
- **Added**:
  - **Test Coverage**: Added comprehensive test cases for numpy array input to `transform()` method
    - Tests both single and multi-feature numpy arrays
    - Verifies proper conversion and output format
    - Ensures no more AttributeError crashes

## Version 0.1.2.post4

- **Added**:
  - **FAISS KMeans Binning**: New `faiss_kmeans` binning method for numerical features using FAISS clustering
    - Efficient clustering-based binning using Facebook's FAISS library
    - Optional dependency: install with `pip install fastwoe[faiss]`
    - Configurable parameters: `k` (clusters), `niter` (iterations), `verbose`, `gpu`
    - Creates meaningful bin labels based on cluster centroids
    - Handles missing values appropriately
    - GPU acceleration support for large datasets
  - **Comprehensive Testing**: Added 9 test cases covering all FAISS KMeans functionality
  - **Example Scripts**: Created `examples/fastwoe_faiss_kmeans.py` demonstrating usage and performance comparison
- **Improved**:
  - Enhanced `FastWoe` constructor with `faiss_kwargs` parameter for FAISS configuration
  - Updated `pyproject.toml` with optional FAISS dependency group
  - Consistent API integration with existing binning methods (`kbins`, `tree`, `faiss_kmeans`)

## Version 0.1.2.post3

- **Fixed**:
  - Resolved the continuous target calculation compatibility issue when calculating bin statistics and metrics.

## Version 0.1.2.post2

- **Fixed**:
  - Tree binning with continuous targets: Fixed `ValueError` when using `binning_method='tree'` with continuous target values (proportions). The code now automatically selects `DecisionTreeRegressor` for continuous targets and `DecisionTreeClassifier` for binary targets.
- **Improved**:
  - Enhanced tree binning logic to handle both classification and regression scenarios
  - Better target type detection for optimal tree estimator selection

##  Version 0.1.2.post1
- **Fixed**:
  - **Continuous target**: Allowed a case where the target is continuous.

## Version 0.1.2
- **Improved**:
  - Added decision tree-based binning (`DecisionTreeClassifier`) for numerical features
  - Implemented fast Somers' D in numba for non-binary target variables (e.g., loss rates)
    - Fastest Somers' D implementation in Python (3x faster than scipy)
    - Produces both `D_Y|X` and `D_X|Y` scores

### Version 0.1.2

**Decision Tree-Based Binning** 🌳

#### ✨ New Features
- **Tree-Based Binning**: Added `binning_method="tree"` for intelligent, target-aware numerical feature binning
- **Flexible Configuration**: `tree_kwargs` parameter for customizing tree hyperparameters
- **Automatic Bin Discovery**: Number of bins determined by tree structure rather than fixed structures

#### 🔧 API Enhancements
- **New Parameters**:
  - `binning_method`: Choose between "kbins" (default) and "tree" methods
  - `tree_estimator`: Tree estimator class
  - `tree_kwargs`: Dictionary of tree parameters
- **Enhanced Binning Summary**: Added "method" column to show which binning method was used

#### 📊 Benefits of Tree Binning
- **Target-Aware Splits**: Bins optimized for the target variable relationship
- **Non-Linear Pattern Capture**: Better handling of complex numerical relationships
- **Adaptive Bin Count**: Automatically determines optimal number of bins
- **Backward Compatibility**: All existing functionality preserved

#### 🎯 Usage Examples
```python
# Traditional binning (unchanged)
woe_encoder = FastWoe(binning_method="kbins")

# Tree-based binning
woe_encoder = FastWoe(
    binning_method="tree",
    tree_kwargs={"max_depth": 3, "min_samples_split": 20}
)
```

## Version 0.1.1.post3

- **Fixed**:
  - **sklearn Compatibility**: Simplified sklearn compatibility by always using `quantile_method="averaged_inverted_cdf"` parameter since FastWoe requires `scikit-learn>=1.3.0` where this parameter is always supported.

- **Improved**:
  - Removed unnecessary sklearn version detection code
  - Always applies `quantile_method="averaged_inverted_cdf"` for consistent binning behavior
  - Maintains `scikit-learn>=1.3.0` requirement

## Version 0.1.2.post1

- **Fixed**:
  - GitHub workflow compatibility: Fixed `TypeError` with `quantile_method` parameter in `KBinsDiscretizer` for older scikit-learn versions. The code now properly checks scikit-learn version (>= 1.7.0) before using the `quantile_method` parameter.
  - Added explicit `packaging>=21.0` dependency for reliable version checking
- **Improved**:
  - Enhanced version compatibility checking with proper fallback mechanisms
  - All GitHub workflow tests now pass successfully

## Version 0.1.1.post3

- **Fixed**:
  - sklearn version compatibility: Fixed `TypeError` with `quantile_method` parameter in `KBinsDiscretizer` for older sklearn versions (< 1.3.0). The code now checks sklearn version and only uses `quantile_method` when supported.
  - API consistency: `predict_ci()` method now returns a numpy array instead of ald  DataFrame, consistent with `predict_proba()`. Returns shape `(n_samples, 2)` with columns `[ci_lower, ci_upper]`.
- **Improved**:
  - Added comprehensive tests to verify compatibility across different sklearn versions
  - Updated `WeightOfEvidence` interpretability module to work with the new `predict_ci` format
- **Notes**:
  - All changes from `0.1.1.post2` are included in this release.
  - This release supersedes `0.1.1.post2`.

## Version 0.1.1.post2

- **Fixed**:
  - NumPy array input handling: `FastWoe.fit` and related methods now accept NumPy arrays as input, automatically converting them to pandas DataFrames/Series with a warning. This prevents `AttributeError` and improves user experience.
- **Notes**:
  - All changes from `0.1.1.post1` are included in this release.
  - This release supersedes `0.1.1.post1`.

## Version 0.1.1.post1

- **Bug Fixes**:
  - Fixed issues with pandas/numpy data type conversions
  - Improved handling of rare categories in WOE calculations
  - Better error messages for edge cases

## Version 0.1.1

**Enhanced Interpretability Module** 🚀

### ✨ New Features
- **WeightOfEvidence Interpretability**: Explanation module for FastWoe classifiers
- **Auto-Inference Capabilities**: Automatically detect and infer feature names, class names, and training data
- **Unified Explanation API**: Single `explain()` method supporting both single samples and dataset+index patterns
- **Enhanced Output Control**: `return_dict` parameter for clean formatted output vs dictionary return

### 🔧 Usability Improvements
- **Flexible Input Handling**: Support for numpy arrays, pandas Series/DataFrames, and mixed data types
- **Consistent Class Formatting**: Unified formatting between true labels and predicted classes
- **Enhanced Examples**: Comprehensive examples showing FastWoe vs traditional classifiers

### 📊 Enhanced API
- `WeightOfEvidence()`: Auto-inference factory with intelligent parameter detection
- `explain(sample)` and `explain(dataset, sample_idx)`: Dual usage patterns for maximum flexibility
- `explain_ci(sample, alpha=0.05)`: Explain with confidence intervals for uncertainty quantification

## Version 0.1.0

**Initial Release** 🎉

### ✨ Features
- **Core WOE Implementation**: Fast Weight of Evidence encoding using scikit-learn's TargetEncoder
- **Statistical Rigor**: MLE-based standard errors and confidence intervals for WOE estimates
- **High-Cardinality Support**: WoePreprocessor for handling features with many categories
- **Comprehensive Statistics**: Gini coefficient, Information Value (IV), and feature-level metrics
- **Integration with scikit-learn**: Full compatibility with sklearn pipelines and transformers
- **Cross-Version Testing**: Compatibility verified across Python 3.9-3.12 and sklearn 1.3.0+

### 📊 Supported Operations
- `fit()`, `transform()`, `fit_transform()`: Core WOE encoding
- `get_mapping()`: Detailed category-level WOE mappings
- `predict_ci()`: Predictions with confidence intervals
- `get_feature_stats()`: Feature-level discrimination metrics
- `transform_standardized()`: Wald scores and standardized outputs
