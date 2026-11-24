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
    "holm", "spearman", "kappa_ci", "kappa_from_labels", "equivalence", "SESOI", "SESOI_LN_OR",
    "weighted_binary_agreement", "stratified_weighted_agreement", "wilson_ci",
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


# corrections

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


# agreement and equivalence

def kappa_ci(confusion, n_boot: int = 5000, seed: int = 20260910,
             level: float = 0.95) -> dict[str, Any]:
    """Cohen's kappa with the Fleiss-Cohen-Everitt (1969) SE and a bootstrap CI."""
    from scipy.stats import norm
    m = np.asarray(confusion, dtype=float)
    n = m.sum()
    if n == 0:
        return {"n": 0, "kappa": float("nan")}
    p = m / n

    def _k(q):
        po, pe = np.trace(q), float(q.sum(1) @ q.sum(0))
        return (po - pe) / (1 - pe) if pe < 1 else float("nan")

    po, pe, k = float(np.trace(p)), float(p.sum(1) @ p.sum(0)), _k(p)
    row, col = p.sum(1), p.sum(0)
    term = sum(p[i, i] * (1 - (row[i] + col[i]) * (1 - k)) ** 2 for i in range(len(p)))
    term += (1 - k) ** 2 * sum(p[i, j] * (col[i] + row[j]) ** 2
                               for i in range(len(p)) for j in range(len(p)) if i != j)
    term -= (k - pe * (1 - k)) ** 2
    se = float(np.sqrt(max(term, 0.0) / (n * (1 - pe) ** 2)))
    z = norm.ppf(0.5 + level / 2)
    se_1960 = float(np.sqrt(po * (1 - po) / n) / (1 - pe))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(int(n), p.ravel(), size=n_boot).reshape(n_boot, *p.shape) / n
    boots = np.array([_k(d) for d in draws])
    a = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(boots, [a, 100 - a])
    return {"n": int(n), "kappa": float(k), "agreement": po, "expected": pe, "se": se,
            "ci_analytic": [float(k - z * se), float(k + z * se)],
            "se_cohen1960": se_1960,
            "ci_cohen1960": [float(k - z * se_1960), float(k + z * se_1960)],
            "ci_bootstrap": [float(lo), float(hi)], "n_boot": n_boot}


def kappa_from_labels(a: Sequence, b: Sequence, labels: Sequence | None = None,
                      n_boot: int = 5000, seed: int = 20260910) -> dict[str, Any]:
    ser_a, ser_b = pd.Series(list(a), dtype=object), pd.Series(list(b), dtype=object)
    keep = ser_a.notna() & ser_b.notna()
    ser_a, ser_b = ser_a[keep], ser_b[keep]
    labs = list(labels) if labels is not None else sorted(set(ser_a) | set(ser_b), key=str)
    m = pd.crosstab(ser_a, ser_b).reindex(index=labs, columns=labs, fill_value=0).to_numpy()
    out = kappa_ci(m, n_boot=n_boot, seed=seed)
    out["labels"], out["confusion"] = labs, m.tolist()
    return out


def weighted_binary_agreement(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Shares, raw agreement and Cohen's kappa for two binary raters under case weights."""
    a, b, w = np.asarray(a, bool), np.asarray(b, bool), np.asarray(w, float)
    w = w / w.sum()
    pa, pb, po = float(w @ a), float(w @ b), float(w @ (a == b))
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"share_a": pa, "share_b": pb, "agreement": po,
            "kappa": (po - pe) / (1 - pe) if pe < 1 else float("nan")}


def stratified_weighted_agreement(a, b, strata, population_shares: dict, n_boot: int = 5000,
                                  seed: int = 20260910, level: float = 0.95,
                                  sample_shares: dict | None = None) -> dict[str, Any]:
    """Agreement and kappa reweighted from a stratified sample to the population's stratum shares.

    Each case's weight is its stratum's population share over its sample share. Pass the whole
    sample's shares as sample_shares when scoring a subset, so each case keeps its sampling
    weight. The interval resamples cases with replacement within each stratum.
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = np.asarray(list(strata), dtype=object)
    levels = [k for k in population_shares if (s == k).any()]
    idx = {k: np.flatnonzero(s == k) for k in levels}
    total = sum(population_shares[k] for k in levels)

    def weights(take):
        w = np.zeros(len(take), float)
        n = len(take)
        for k in levels:
            m = s[take] == k
            if m.any():
                share = sample_shares[k] if sample_shares is not None else m.sum() / n
                w[m] = (population_shares[k] / total) / share
        return w

    full = np.arange(len(a))
    est = weighted_binary_agreement(a, b, weights(full))
    unw = weighted_binary_agreement(a, b, np.ones(len(a)))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in est}
    draws_u = {k: [] for k in unw}
    for _ in range(n_boot):
        take = np.concatenate([rng.choice(idx[k], len(idx[k]), replace=True) for k in levels])
        r = weighted_binary_agreement(a[take], b[take], weights(take))
        u = weighted_binary_agreement(a[take], b[take], np.ones(len(take)))
        for k in est:
            draws[k].append(r[k])
            draws_u[k].append(u[k])
    q = [(1 - level) / 2 * 100, 100 - (1 - level) / 2 * 100]
    ci = lambda v: [float(x) for x in np.nanpercentile(v, q)]
    return {"n": int(len(a)), "strata": {k: int(len(idx[k])) for k in levels},
            "population_shares": {k: population_shares[k] / total for k in levels},
            "weighted": {k: {"estimate": est[k], "ci": ci(draws[k])} for k in est},
            "unweighted": {k: {"estimate": unw[k], "ci": ci(draws_u[k])} for k in unw},
            "n_boot": n_boot, "seed": seed}


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    from scipy.stats import norm
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(mid - half), float(mid + half)


SESOI = {"r": 0.10, "beta": 0.10, "d": 0.20}
SESOI_LN_OR = 0.20 * np.pi / np.sqrt(3)


def equivalence(estimate: float, se: float, bound: float, scale: str = "linear",
                alpha: float = 0.05) -> dict[str, Any]:
    """TOST on a symmetric bound, with the four-way label.

    estimate and se are on the analysis scale (ln OR for logistic models, Fisher
    z for correlations); bound is the half-width on that scale.
    """
    from scipy.stats import norm
    z90, z95 = norm.ppf(1 - alpha), norm.ppf(1 - alpha / 2)
    ci90 = (estimate - z90 * se, estimate + z90 * se)
    ci95 = (estimate - z95 * se, estimate + z95 * se)
    p_low = 1 - norm.cdf((estimate + bound) / se) if se > 0 else 0.0
    p_high = norm.cdf((estimate - bound) / se) if se > 0 else 0.0
    within = ci90[0] > -bound and ci90[1] < bound
    differs = ci95[0] > 0 or ci95[1] < 0
    label = ("different but within bounds" if within and differs
             else "equivalent" if within
             else "different" if differs else "inconclusive")
    back = (lambda v: float(np.exp(v))) if scale == "log" else \
           (lambda v: float(np.tanh(v))) if scale == "fisher" else float
    return {"estimate": back(estimate), "se": float(se), "bound_low": back(-bound),
            "bound_high": back(bound), "ci90": [back(ci90[0]), back(ci90[1])],
            "ci95": [back(ci95[0]), back(ci95[1])], "tost_p": float(max(p_low, p_high)),
            "label": label}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 800
    df = pd.DataFrame({
        "repo_id": rng.choice([f"r{i}" for i in range(25)], n),
        "divergence": rng.beta(2, 3, n),
    })
    lp = -0.8 + 1.6 * df.divergence
    df["later_human_edit"] = rng.binomial(1, 1 / (1 + np.exp(-lp)))
    fit = logit_clustered("later_human_edit ~ divergence", df, name="demo")
    t = fit.term("divergence")
    print(f"n={fit.n} clusters={fit.n_clusters} converged={fit.converged}")
    print(f"b={t['b']:.3f} SE={t['se']:.3f} p={t['p']:.4f} "
          f"OR={t['OR']:.2f} [{t['OR_low']:.2f}, {t['OR_high']:.2f}]")
    print("ICC:", round(icc(df, "divergence", "repo_id"), 4))
    print("Holm:", [round(x, 4) for x in holm([0.01, 0.04, 0.03])])
    a = df[df.later_human_edit == 1].divergence
    b = df[df.later_human_edit == 0].divergence
    d, ci = cliffs_delta(a, b)
    print(f"Cliff's delta = {d:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
