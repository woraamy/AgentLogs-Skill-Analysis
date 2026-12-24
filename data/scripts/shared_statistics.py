"""Statistics shared by the RQ scripts: every repository counts once.

Rates, shares and averages are computed inside a repository first and then summarized over repositories.
  - a comparison of two groups inside a repository needs at least five units (sessions or tasks) in each group
  - 95% confidence intervals come from a bootstrap that resamples repositories (2,000 draws, fixed seeds)
  - paired differences are tested with a two-sided Wilcoxon signed-rank test over repositories
  - regressions have repository fixed effects, weight every repository equally, and cluster standard errors by repository
"""
import numpy as np
import pandas as pd
from scipy import stats

MIN_UNITS = 5
DRAWS = 2000
SEED = 20261222


def boot(values, func=np.mean) -> tuple[float, float]:
    """95% percentile interval of a statistic over repositories."""
    x = np.asarray(pd.Series(values).dropna(), float)
    if len(x) < 2:
        return (np.nan, np.nan)
    sample = func(x[np.random.default_rng(SEED).integers(0, len(x), (DRAWS, len(x)))], axis=1)
    return tuple(float(v) for v in np.percentile(sample, [2.5, 97.5]))


def summary(values) -> dict:
    """Median, quartiles and mean of one value per repository."""
    x = pd.Series(values).dropna().astype(float)
    return {"repositories": len(x), "median": x.median(), "median_ci": boot(x, np.median), "q1": x.quantile(.25), "q3": x.quantile(.75),
            "mean": x.mean(), "mean_ci": boot(x)}


def equal_mean(frame: pd.DataFrame, value: str, minimum: int = 1, scale: float = 100.0) -> dict:
    """Mean over repositories of the per-repository mean of a value."""
    g = frame.dropna(subset=[value]).groupby("repository")[value]
    m = g.mean()[g.size() >= minimum] * scale
    return {"repositories": len(m), "units": int(g.size()[g.size() >= minimum].sum()), "mean": m.mean(), "ci": boot(m), "median": m.median()}


def per_repository(frame: pd.DataFrame, value: str, how: str, group: str = "skill", minimum: int = MIN_UNITS) -> pd.DataFrame:
    """One row per repository with enough units: the value in group True (a), in group False (b), and their difference (d).
    how = "rate": means in %, d = a - b. how = "ratio": medians, d = log((a + 1) / (b + 1))."""
    g = frame[frame[value].notna()].groupby(["repository", group])[value]
    size = g.size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    keep = size.index[(size[True] >= minimum) & (size[False] >= minimum)]
    v = (100 * g.mean() if how == "rate" else g.median()).unstack().reindex(index=keep, columns=[True, False])
    d = v[True] - v[False] if how == "rate" else np.log((v[True] + 1) / (v[False] + 1))
    return pd.DataFrame({"a": v[True], "b": v[False], "d": d, "units_a": size.loc[keep, True], "units_b": size.loc[keep, False]})


def paired(frame: pd.DataFrame, value: str, how: str, group: str = "skill") -> dict:
    """Compare group True with group False inside each repository, then summarize over repositories: the mean difference of
    rates (in %), or the geometric mean of the ratios of medians."""
    v = per_repository(frame, value, how, group)
    out = {"repositories": len(v), "units": [int(v.units_a.sum()), int(v.units_b.sum())]}
    if len(v) < 2:
        return out
    ci = boot(v.d)
    out |= {"medians": [v.a.median(), v.b.median()], "means": [v.a.mean(), v.b.mean()]}
    out |= {"difference": v.d.mean(), "ci": ci} if how == "rate" else {"ratio": float(np.exp(v.d.mean())), "ci": [float(np.exp(x)) for x in ci]}
    return out | {"p": float(stats.wilcoxon(v.d).pvalue) if (v.d != 0).any() else 1.0,
                  "repositories_higher_%": 100 * (v.d > 0).mean(), "repositories_lower_%": 100 * (v.d < 0).mean()}


def regression(frame: pd.DataFrame, outcome: str, terms: dict[str, pd.Series], controls: list[str], weight: str = "group",
               group: str = "skill", min_model: int = 50) -> dict:
    """Weighted least squares with repository fixed effects, dummies for the controls, and repository-clustered (CR1) errors.
    weight = "group": repositories with at least five units in each group, weighted so that without controls the coefficient
    of the group equals the plain mean of the per-repository differences. weight = "repository": every repository has the
    same total weight (for continuous terms). Models with fewer than min_model units are pooled."""
    f = frame.dropna(subset=[outcome]).copy()
    T = pd.DataFrame({k: v.reindex(f.index).astype(float) for k, v in terms.items()})
    f, T = f[T.notna().all(axis=1)], T[T.notna().all(axis=1)]
    r = f.repository
    if weight == "group":
        t = f[group].astype(float)
        n, n1 = t.groupby(r).transform("size"), t.groupby(r).transform("sum")
        keep, w = (n1 >= MIN_UNITS) & (n - n1 >= MIN_UNITS), 1 / (n1 * (n - n1) / n)
    else:
        n = r.groupby(r).transform("size")
        keep, w = n >= MIN_UNITS, 1 / n
    f, T, w, r = f[keep], T[keep], w[keep], r[keep]
    C = f[controls].copy()
    if "model" in controls:
        C["model"] = C.model.where(C.model.map(C.model.value_counts()) >= min_model, "other")
    D = pd.get_dummies(C.astype(object).fillna("<missing>"), drop_first=True, dtype=float)
    data = pd.concat([f[outcome].astype(float).rename("_y"), T, D], axis=1)
    data = data - data.groupby(r.to_numpy()).transform("mean")   # weights are constant inside a repository
    X = data.drop(columns="_y")
    X = X.loc[:, X.abs().sum() > 1e-9]
    names, root = list(X.columns), np.sqrt(w.to_numpy())
    Xw, yw = X.to_numpy() * root[:, None], data["_y"].to_numpy() * root
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    residual, bread = yw - Xw @ beta, np.linalg.pinv(Xw.T @ Xw)
    codes = pd.factorize(r)[0]
    clusters = codes.max() + 1
    scores = np.zeros((clusters, len(names)))
    np.add.at(scores, codes, Xw * residual[:, None])
    se = np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread * clusters / (clusters - 1)))
    out = {"units": len(f), "repositories": int(clusters)}
    for k in terms:
        if k in names:
            b, e = beta[names.index(k)], se[names.index(k)]
            out[k] = {"b": b, "ci": [b - 1.96 * e, b + 1.96 * e], "p": 2 * stats.norm.sf(abs(b / e))}
    return out


def adjusted(frame, outcome: str, controls: list[str], how: str, group: str = "skill", hold: dict | None = None) -> dict:
    """Group difference after controls, as a rate difference in % or as a ratio (for an outcome on the log scale)."""
    fit = regression(frame, outcome, {group: frame[group], **(hold or {})}, controls, group=group)
    b, (lo, hi), p = fit[group].values()
    size = {"repositories": fit["repositories"], "units": fit["units"]}
    if how == "rate":
        return size | {"difference": 100 * b, "ci": [100 * lo, 100 * hi], "p": p}
    return size | {"ratio": float(np.exp(b)), "ci": [float(np.exp(lo)), float(np.exp(hi))], "p": p, "log_ratio": b}


def cliffs_delta(frame: pd.DataFrame, value: str, group: str = "skill") -> dict:
    """Mean over repositories of Cliff's delta, group True against group False."""
    deltas = {}
    for repository, g in frame[frame[value].notna()].groupby("repository"):
        a, b = g[g[group]][value].to_numpy(float), np.sort(g[~g[group]][value].to_numpy(float))
        if min(len(a), len(b)) >= MIN_UNITS:
            deltas[repository] = (np.searchsorted(b, a, "left").sum() - (len(b) - np.searchsorted(b, a, "right")).sum()) / (len(a) * len(b))
    return equal_summary(pd.Series(deltas))


def equal_summary(values: pd.Series) -> dict:
    return {"repositories": len(values), "mean": values.mean(), "ci": boot(values)}


def odds_ratio(frame: pd.DataFrame, value: str) -> dict:
    """Mantel-Haenszel type odds ratio, every repository with the same weight."""
    v = per_repository(frame, value, "rate") / 100
    x, y = (v.a * (1 - v.b)).to_numpy(), (v.b * (1 - v.a)).to_numpy()
    i = np.random.default_rng(SEED).integers(0, len(v), (DRAWS, len(v)))
    return {"repositories": len(v), "odds_ratio": x.sum() / y.sum(), "ci": np.percentile(x[i].sum(1) / y[i].sum(1), [2.5, 97.5])}


def cramers_v(rows: pd.Series, columns: pd.Series, corrected: bool = False) -> float:
    """Cramér's V of two categorical variables; corrected = bias correction of Bergsma (2013)."""
    table = pd.crosstab(rows, columns)
    n, (r, c) = table.to_numpy().sum(), table.shape
    if min(r, c) < 2:
        return np.nan
    phi2 = stats.chi2_contingency(table, correction=False)[0] / n
    if not corrected:
        return float(np.sqrt(phi2 / (min(r, c) - 1)))
    phi2 = max(0, phi2 - (r - 1) * (c - 1) / (n - 1))
    return float(np.sqrt(phi2 / min(r - (r - 1) ** 2 / (n - 1) - 1, c - (c - 1) ** 2 / (n - 1) - 1)))


class RepositoryBootstrap:
    """Bootstrap of means over repositories in which several statistics share the same resampled repositories, so that
    their differences and ratios are resampled consistently."""

    def __init__(self, repositories: pd.Series, seed: int = 20261029):
        self.index = pd.Index(sorted(repositories.unique()))
        size = len(self.index)
        self.weights = np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=DRAWS).astype(float)

    def mean(self, frame: pd.DataFrame, values) -> tuple[float, np.ndarray]:
        """Mean over repositories of the per-repository mean, and its bootstrap draws."""
        codes = self.index.get_indexer(frame.repository)
        count = np.bincount(codes, minlength=len(self.index)).astype(float)
        total = np.bincount(codes, weights=np.asarray(values, dtype=float), minlength=len(self.index))
        means = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.weights @ means) / (self.weights @ (count > 0).astype(float))
        return means[count > 0].mean(), draws

    @classmethod
    def ratio(cls, a: tuple, b: tuple) -> tuple[float, float, float]:
        """Ratio of two means of this bootstrap, with its 95% interval."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a[0] / b[0], *cls.interval(a[1] / b[1]))

    @staticmethod
    def interval(draws: np.ndarray) -> tuple[float, float]:
        return tuple(np.nanpercentile(draws, [2.5, 97.5])) if np.isfinite(draws).any() else (np.nan, np.nan)
