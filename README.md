# clinical-metareg

[![CI](https://github.com/871922384/clinical-meta-regression-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-meta-regression-cli/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Meta-Regression, Mixed-Effects Moderator & Bubble Plot CLI** — a pure
standard-library Python 3.10+ toolkit for study-level meta-regression with
numerical parity to R's `metafor::rma`.

> English first, 中文见下文。

---

## Overview

`clinical-metareg` fits study-level meta-regression models with continuous or
categorical moderators and reports the full battery of statistics expected in a
meta-analysis: between-study heterogeneity, residual heterogeneity, the omnibus
moderator test, the proportion of heterogeneity explained, influence
diagnostics, a deterministic permutation test, and a publication-grade bubble
plot. It has **no third-party runtime dependencies** — only the Python standard
library.

## Features

- **Estimators**: fixed-effect (`FE`), DerSimonian–Laird (`DL`) and restricted
  maximum likelihood (`REML`) meta-regression.
- **Single or multiple moderators**, continuous or categorical (reference
  coding, matching R's default factor contrasts).
- **Knapp–Hartung** (`knha`) adjustment: `t`-based coefficient tests and an
  `F`-based omnibus moderator test with `df = k - p`.
- **Heterogeneity**: residual `Q_E` (fixed-effect weights, method independent as
  in `metafor`), residual `I²_res`, and `R²` (proportion of heterogeneity
  explained).
- **Omnibus moderator test** `Q_M` (Wald χ²) and its `F` form under `knha`.
- **Deterministic permutation test** for `Q_M` using a self-contained SplitMix64
  generator, so results are identical on every platform and Python version.
- **Influence diagnostics** per study: leverage, studentized residuals, Cook's
  distance, DFFITS.
- **Deterministic bubble plot** SVG: bubble radius proportional to the
  inverse-variance weight, regression line, 95% confidence band and 95%
  prediction band, with all coordinates snapped to 6 decimal places.
- **PRISMA Methods paragraph** generator — copy-ready prose with the computed
  statistics filled in.
- **JSON export** of the entire result for downstream tooling.

## Installation

```bash
python -m pip install .
# or, for development
python -m pip install -e ".[dev]"
```

## Quick start

Input is a CSV with an effect size, its sampling variance and one or more
moderator columns:

```csv
study,yi,vi,x
s1,0.10,0.02,0.0
s2,0.80,0.03,0.5
s3,0.25,0.02,0.2
```

```bash
clinical-metareg analyze \
  --data studies.csv --yi yi --vi vi --label study \
  --mod x --mod group:categorical \
  --method REML --knha \
  --permutations 999 \
  --diagnostics \
  --json results.json --bubble bubble.svg --methods methods.md
```

This prints a coefficient table and a heterogeneity summary, and writes a JSON
result, an SVG bubble plot and a PRISMA methods paragraph.

Generate only a bubble plot:

```bash
clinical-metareg bubble --data studies.csv --mod x --method DL --output bubble.svg
```

Print only a methods paragraph:

```bash
clinical-metareg methods --data studies.csv --mod x --knha
```

## Statistical notes

- **`Q_E`** is the residual heterogeneity computed with fixed-effect weights
  `1 / v_i`, which makes it independent of the `tau^2` estimator, matching
  `metafor`'s reported `QE`.
- **`Q_M`** is the Wald statistic `beta_m' V_m^-1 beta_m` over all non-intercept
  coefficients. Under `knha` the reported statistic is `F = Q_M / df` with
  `df1 = #moderators` and `df2 = k - p`, and its p-value comes from the
  `F` distribution — exactly as `metafor` reports it.
- **REML** is the exact maximiser of the restricted log-likelihood, obtained by
  finding the root of the REML score. `metafor`'s *default* iterative fitter
  stops at a looser convergence threshold; with
  `control = list(threshold = 1e-12)` it converges to the same exact optimum
  (verified to `< 1e-13`). This repository's `tests/r_verify.R` uses the tight
  threshold so that the comparison is against the exact REML solution.
- **`R²`** is `(tau^2_null - tau^2) / tau^2_null` for the mixed-effects
  estimators, and the mean-square ratio `1 - (Q_E/(k-p)) / (Q_null/(k-1))` for
  `FE`.
- **Bubble plot** prediction bands use `tau^2 + var(pred)` (the true effect of a
  new study); confidence bands use `var(pred)` only.

## Cross-verification against R

`tests/r_verify.R` recomputes `tau^2`, coefficients, Knapp–Hartung standard
errors, `Q_M`, `Q_E` and `R²` for several datasets with R 4.6.1 + `metafor`
(tight convergence) and compares them to the values produced by this package,
asserting an absolute difference `<= 1e-8`.

```bash
Rscript tests/r_verify.R
```

## Library use

```python
from clinical_metareg.data import Study, Dataset, ModeratorSpec, build_design
from clinical_metareg.estimators import fit

studies = [
    Study("s1", 0.10, 0.02, {"x": "0.0"}),
    Study("s2", 0.80, 0.03, {"x": "0.5"}),
    Study("s3", 0.25, 0.02, {"x": "0.2"}),
    # ...
]
dataset = Dataset(studies)
design = build_design(dataset, [ModeratorSpec("x", "continuous")])
model = fit(design, dataset.y, dataset.v, method="REML", knha=True)
print(model.coefficient_table)
```

## Scope and limitations

This tool implements statistical methods for evidence synthesis. It does **not**
provide clinical or medical advice, does not access paywalled content, and does
not evaluate or rank journals. Effect sizes and their variances must be prepared
by the analyst from the underlying studies.

## License

MIT — see [LICENSE](LICENSE). Citation metadata is in [CITATION.cff](CITATION.cff).

---

## 中文说明

**元回归、混合效应调节变量与气泡图命令行工具** —— 纯 Python 标准库实现的
研究级元回归，数值结果与 R 的 `metafor::rma` 对齐。

### 主要功能

- **估计方法**：固定效应（`FE`）、DerSimonian–Laird（`DL`）、限制性最大似然
  （`REML`）元回归。
- **单个或多个调节变量**，连续或分类（参照编码，与 R 默认因子对比一致）。
- **Knapp–Hartung** 校正：基于 `t` 分布的系数检验，以及基于 `F` 的联合调节
  变量检验（`df = k - p`）。
- **异质性**：残差 `Q_E`、残差 `I²_res`、以及解释异质性比例的 `R²`。
- **联合调节变量检验** `Q_M`，`knha` 下同时给出 `F` 形式。
- **确定性置换检验**：内置 SplitMix64 随机数发生器，任何平台与 Python 版本
  结果完全一致。
- **影响诊断**：杠杆值、学生化残差、Cook 距离、DFFITS。
- **确定性气泡图** SVG：气泡半径与逆方差权重成正比，含回归线、95% 置信带与
  95% 预测带，所有坐标保留 6 位小数。
- **PRISMA 方法学段落**：自动填入统计量的可复制文字。
- **JSON 导出**完整结果。

### 快速开始

```bash
clinical-metareg analyze \
  --data studies.csv --yi yi --vi vi --label study \
  --mod x --method REML --knha \
  --permutations 999 --diagnostics \
  --json results.json --bubble bubble.svg --methods methods.md
```

### 范围与免责声明

本工具仅实现证据合成所需的统计方法，**不提供任何临床或医疗建议**，不访问
付费全文，也不评价或排序期刊。效应量及其方差需由分析者依据原始研究准备。

### 许可

MIT，详见 [LICENSE](LICENSE)。
