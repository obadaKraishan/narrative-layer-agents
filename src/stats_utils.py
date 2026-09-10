"""Regression models with clustered standard errors, effect sizes and bootstrap intervals."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _pl_sys, pathlib as _pl
    _pl_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "describe", "cliffs_delta", "cohens_d", "bootstrap_ci", "icc",
    "logit_clustered", "ols_clustered", "ModelFit", "coef_table",
    "holm", "mediation", "spearman",
]


# descriptives

def describe(s: pd.Series) -> dict[str, Any]:
    """Everything the APA descriptives table needs, in one pass."""
    v = pd.to_numeric(s, errors="coerce").dropna()
    if not len(v):
        return {"n": 0}
    q1, q3 = v.quantile([0.25, 0.75])
    return {"n": int(len(v)), "M": float(v.mean()), "SD": float(v.std()),
            "Mdn": float(v.median()), "IQR": float(q3 - q1),
            "min": float(v.min()), "max": float(v.max()),
            "skew": float(v.skew())}


# effect sizes

def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> tuple[float, tuple[float, float]]:
    """Non-parametric effect size for two independent groups, with a
    bootstrap CI. Robust to the skew these distributions all have."""
    a = np.asarray(pd.to_numeric(pd.Series(a), errors="coerce").dropna(), dtype=float)
    b = np.asarray(pd.to_numeric(pd.Series(b), errors="coerce").dropna(), dtype=float)
    if not len(a) or not len(b):
        return float("nan"), (float("nan"), float("nan"))

    def _d(x, y):
        # rank-based, O(n log n): delta = (2*U)/(n*m) - 1
        from scipy.stats import mannwhitneyu
        try:
            u = mannwhitneyu(x, y, alternative="two-sided").statistic
        except ValueError:
            return float("nan")
        return 2.0 * u / (len(x) * len(y)) - 1.0

    point = _d(a, b)
    rng = np.random.default_rng(20260910)
    boots = [_d(rng.choice(a, len(a), replace=True), rng.choice(b, len(b), replace=True))
             for _ in range(400)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(point), (float(lo), float(hi))


def cohens_d(a: Sequence[float], b: Sequence[float]) -> tuple[float, tuple[float, float]]:
    a = np.asarray(pd.Series(a).dropna(), dtype=float)
    b = np.asarray(pd.Series(b).dropna(), dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan"), (float("nan"), float("nan"))
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp if sp else float("nan")
    se = np.sqrt((na + nb) / (na * nb) + d ** 2 / (2 * (na + nb)))
    return float(d), (float(d - 1.96 * se), float(d + 1.96 * se))


def bootstrap_ci(x: Sequence[float], stat=np.mean, n: int = 5000,
                 level: float = 0.95, seed: int = 20260910) -> tuple[float, float, float]:
    v = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(v) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(v, len(v), replace=True)) for _ in range(n)])
    a = (1 - level) / 2 * 100
    return float(stat(v)), float(np.percentile(boots, a)), float(np.percentile(boots, 100 - a))


def icc(df: pd.DataFrame, value: str, group: str) -> float:
    """ICC(1): share of variance between clusters. Justifies clustering."""
    d = df[[value, group]].dropna()
    if d[group].nunique() < 2:
        return float("nan")
    grand = d[value].mean()
    gm = d.groupby(group)[value].agg(["mean", "count"])
    k = gm["count"].mean()
    msb = (gm["count"] * (gm["mean"] - grand) ** 2).sum() / max(len(gm) - 1, 1)
    msw = d.groupby(group)[value].apply(
        lambda s: ((s - s.mean()) ** 2).sum()).sum() / max(len(d) - len(gm), 1)
    if msb + (k - 1) * msw == 0:
        return float("nan")
    return float((msb - msw) / (msb + (k - 1) * msw))


def spearman(a, b, n_boot: int = 1000,
             seed: int = 20260910) -> tuple[float, float, int, tuple[float, float]]:
    """Rank correlation with a bootstrap CI. The report template requires a
    confidence interval on every effect size, so this returns one."""
    from scipy.stats import spearmanr
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 4:
        return float("nan"), float("nan"), len(d), (float("nan"), float("nan"))
    r = spearmanr(d.a, d.b)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(d))
    boots = []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        try:
            boots.append(spearmanr(d.a.values[s], d.b.values[s]).statistic)
        except Exception:
            continue
    boots = np.asarray([x for x in boots if np.isfinite(x)])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) > 50
              else (float("nan"), float("nan")))
    return float(r.statistic), float(r.pvalue), len(d), (float(lo), float(hi))


# models

@dataclass
class ModelFit:
    name: str
    formula: str
    n: int
    n_clusters: int
    coefs: pd.DataFrame           # term, b, se, z, p, ci_low, ci_high, or/exp
    aic: float
    bic: float
    llf: float
    pseudo_r2: float
    converged: bool
    family: str

    def term(self, name: str) -> dict[str, Any] | None:
        hit = self.coefs[self.coefs.term == name]
        return None if hit.empty else hit.iloc[0].to_dict()


def _fit(formula: str, data: pd.DataFrame, cluster: str, family: str,
         name: str) -> ModelFit:
    import statsmodels.formula.api as smf

    d = data.dropna(subset=[cluster]).copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.logit(formula, data=d) if family == "binomial" else smf.ols(formula, data=d)
        res = model.fit(disp=0, cov_type="cluster",
                        cov_kwds={"groups": d.loc[model.data.row_labels, cluster]})

    ci = res.conf_int()
    coefs = pd.DataFrame({
        "term": res.params.index, "b": res.params.values,
        "se": res.bse.values,
        "z": (res.tvalues.values if family != "binomial" else res.tvalues.values),
        "p": res.pvalues.values,
        "ci_low": ci[0].values, "ci_high": ci[1].values,
    })
    if family == "binomial":
        coefs["OR"] = np.exp(coefs.b)
        coefs["OR_low"] = np.exp(coefs.ci_low)
        coefs["OR_high"] = np.exp(coefs.ci_high)
        pseudo = float(getattr(res, "prsquared", np.nan))
    else:
        pseudo = float(getattr(res, "rsquared", np.nan))
    return ModelFit(name=name, formula=formula, n=int(res.nobs),
                    n_clusters=int(d.loc[model.data.row_labels, cluster].nunique()),
                    coefs=coefs, aic=float(res.aic), bic=float(res.bic),
                    llf=float(res.llf), pseudo_r2=pseudo,
                    converged=bool(getattr(res, "mle_retvals", {}).get("converged", True)),
                    family=family)


def logit_clustered(formula: str, data: pd.DataFrame, cluster: str = "repo_id",
                    name: str = "logistic") -> ModelFit:
    return _fit(formula, data, cluster, "binomial", name)


def ols_clustered(formula: str, data: pd.DataFrame, cluster: str = "repo_id",
                  name: str = "ols") -> ModelFit:
    return _fit(formula, data, cluster, "gaussian", name)


def coef_table(fit: ModelFit) -> list[dict[str, Any]]:
    """Rows for the CSV and the APA model table."""
    out = []
    for _, r in fit.coefs.iterrows():
        row = {"model": fit.name, "term": r.term, "b": r.b, "SE": r.se,
               "z": r.z, "p": r.p, "ci_low": r.ci_low, "ci_high": r.ci_high}
        if "OR" in fit.coefs:
            row.update(OR=r.OR, OR_low=r.OR_low, OR_high=r.OR_high)
        out.append(row)
    return out


# corrections and mediation

def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni. Default family-wise correction for this project."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return [float(x) for x in adj]


def mediation(df: pd.DataFrame, x: str, m: str, y: str, cluster: str = "repo_id",
              n_boot: int = 5000, seed: int = 20260910) -> dict[str, Any]:
    """Bootstrap indirect effect for RQ3: divergence -> fidelity -> recoverability.

    Percentile bootstrap over sessions, resampled within cluster structure by
    resampling clusters, which is what makes the CI honest under nesting.
    """
    import statsmodels.formula.api as smf
    d = df[[x, m, y, cluster]].dropna()
    if len(d) < 30:
        return {"error": f"only {len(d)} complete cases; mediation not fitted"}

    def paths(sample: pd.DataFrame) -> tuple[float, float, float]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = smf.ols(f"{m} ~ {x}", data=sample).fit().params.get(x, np.nan)
            full = smf.ols(f"{y} ~ {x} + {m}", data=sample).fit()
        return a, full.params.get(m, np.nan), full.params.get(x, np.nan)

    a, b, cprime = paths(d)
    rng = np.random.default_rng(seed)
    clusters = d[cluster].unique()
    inds = []
    for _ in range(n_boot):
        pick = rng.choice(clusters, len(clusters), replace=True)
        samp = pd.concat([d[d[cluster] == c] for c in pick], ignore_index=True)
        try:
            aa, bb, _ = paths(samp)
            inds.append(aa * bb)
        except Exception:
            continue
    inds = np.asarray([i for i in inds if np.isfinite(i)])
    lo, hi = (np.percentile(inds, [2.5, 97.5]) if len(inds) > 100
              else (np.nan, np.nan))
    return {"a": float(a), "b": float(b), "c_prime": float(cprime),
            "indirect": float(a * b), "indirect_ci": (float(lo), float(hi)),
            "n": int(len(d)), "n_boot": int(len(inds)),
            "proportion_mediated": float(a * b / (a * b + cprime))
            if np.isfinite(cprime) and (a * b + cprime) else float("nan")}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 800
    df = pd.DataFrame({
        "repo_id": rng.choice([f"r{i}" for i in range(25)], n),
        "divergence": rng.beta(2, 3, n),
    })
    lp = -0.8 + 1.6 * df.divergence
    df["human_intervened"] = rng.binomial(1, 1 / (1 + np.exp(-lp)))
    fit = logit_clustered("human_intervened ~ divergence", df, name="demo")
    t = fit.term("divergence")
    print(f"n={fit.n} clusters={fit.n_clusters} converged={fit.converged}")
    print(f"b={t['b']:.3f} SE={t['se']:.3f} p={t['p']:.4f} "
          f"OR={t['OR']:.2f} [{t['OR_low']:.2f}, {t['OR_high']:.2f}]")
    print("ICC:", round(icc(df, "divergence", "repo_id"), 4))
    print("Holm:", [round(x, 4) for x in holm([0.01, 0.04, 0.03])])
    a = df[df.human_intervened == 1].divergence
    b = df[df.human_intervened == 0].divergence
    d, ci = cliffs_delta(a, b)
    print(f"Cliff's delta = {d:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
