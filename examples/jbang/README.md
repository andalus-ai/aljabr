# Aljabr JBang Quickstarts & Python Migration Guide

Run a single-file Aljabr workflow on JDK 25 with [JBang](https://www.jbang.dev/):

```bash
jbang examples/jbang/TabularRegressionQuickstart.java
```

> **Note:** The classes used in this quickstart (`CsvDataFrameIO`, `DataFrameAdapter`,
> `MlPipeline`, `RidgeRegression`, `StandardScaler`, `TrainTestSplit`) landed on
> `main` after `0.2.0-alpha.2` and will ship in `0.2.0-alpha.3`. While artifacts are
> hosted on GitHub Packages (`andalus-ai/aljabr`), configure your Maven credentials
> (`read:packages`) in `~/.m2/settings.xml`.

## Python → Aljabr Cheat Sheet

| Python ecosystem | Aljabr equivalent |
|---|---|
| `pd.read_csv(path)` | `CsvDataFrameIO.read(path)` / `CsvDataFrameIO.parse(text)` |
| `df[["x1", "x2"]].to_numpy()` | `DataFrameAdapter.toMatrix(df, "x1", "x2")` |
| `Matrix` → PyTorch `torch.tensor(...)` | `MatrixTensorAdapter.toTensor(matrix, backend)` |
| `train_test_split(X, y, test_size=0.25, random_state=42)` | `TrainTestSplit.split(X, y, 0.25, 42L)` |
| `StandardScaler()` / `MinMaxScaler()` | `StandardScaler.fit(X)` / `MinMaxScaler.fit(X)` |
| `OneHotEncoder()` | `OneHotEncoder.fit(values)` |
| `Ridge(alpha=1.0)` | `RidgeRegression.fit(X, y, 1.0)` |
| `LogisticRegression()` | `LogisticRegression.fit(X, y)` |
| `Pipeline([...])` | `MlPipeline.regression(...)` / `MlPipeline.classification(...)` |
| `r2_score`, `root_mean_squared_error`, `roc_auc_score` | `RegressionMetrics.r2` / `rmse`, `ClassificationMetrics.rocAuc` |
| `scipy.stats.norm` / `t` / `chi2` / `gamma` / `beta` | `NormalDistribution`, `StudentTDistribution`, `ChiSquaredDistribution`, `GammaDistribution`, `BetaDistribution` |
| `scipy.stats.ttest_1samp` / `ttest_ind(..., equal_var=False)` | `HypothesisTests.oneSampleTTest` / `twoSampleWelchTTest` |
| `torch.nn.functional.mse_loss` / `binary_cross_entropy_with_logits` | `AutogradLosses.mseLoss` / `binaryCrossEntropyWithLogits` |
| `nn.RMSNorm` / `nn.LayerNorm` / SwiGLU | `DifferentiableRMSNorm` / `DifferentiableLayerNorm` / `DifferentiableSwiGLU` |
