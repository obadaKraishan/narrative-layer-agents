"""Figure style and plotting helpers. Each helper returns (figure, alt_text)."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _s, pathlib as _p
    _s.path.insert(0, str(_p.Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

__all__ = ["style", "hist", "dist_pair", "binned_relationship",
           "session_alignment", "repair_by_bin",
           "box_by", "forest", "scatter_fit", "bar_by", "save", "save_bundle",
           "omission_variants", "omission_by_type", "null_slopes", "scaffold_panels"]

# Okabe-Ito: distinguishable under every common form of colour blindness.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def style(cfg=None) -> tuple[float, float]:
    """Figure style matched to the manuscript.

    Serif faces, because the paper is set in a serif family and figures whose
    type does not match the body text read as imported from elsewhere. Titles
    are never drawn inside a figure: ACM style puts that text in the caption,
    and drawing it twice wastes vertical space.
    """
    f = getattr(cfg, "figures", None)
    w = getattr(f, "width_inches", 6.5)
    h = getattr(f, "height_inches", 4.0)
    plt.rcParams.update({
        "figure.figsize": (w, h), "figure.dpi": 150,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.grid": True, "grid.alpha": 0.18, "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "legend.frameon": False, "legend.fontsize": 8,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return w, h


def _panel_label(ax, letter: str) -> None:
    """(a), (b) in the top-left, outside the data area."""
    ax.text(-0.13, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def save(fig, path, cfg=None, run=None):
    from src.io_utils import save_figure
    out = save_figure(fig, path, cfg=cfg, run=run)
    plt.close(fig)
    return out


def dist_pair(a: pd.Series, b: pd.Series, xlabel_a: str, xlabel_b: str,
              bins: int = 30, cfg=None):
    """Two distributions side by side.

    Replaces two separate single-histogram figures. Putting them in one
    figure invites the comparison the text makes and halves the space.
    """
    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.34))
    stats = []
    for ax, s, xl, letter in zip(axes, (a, b), (xlabel_a, xlabel_b), "ab"):
        v = pd.to_numeric(s, errors="coerce").dropna()
        ax.hist(v, bins=bins, color=PALETTE[0], alpha=0.85,
                edgecolor="white", linewidth=0.35)
        ax.axvline(v.mean(), color=PALETTE[1], linestyle="--", linewidth=1.1)
        ax.annotate(f"$M$ = {v.mean():.2f}", xy=(v.mean(), 0.94),
                    xycoords=("data", "axes fraction"),
                    xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=PALETTE[1], va="top")
        ax.set_xlabel(xl)
        ax.set_ylabel("Sessions")
        ax.set_xlim(-0.02, 1.02)
        _panel_label(ax, letter)
        stats.append((xl.lower(), len(v), v.mean(), v.std(), v.median()))
    fig.subplots_adjust(wspace=0.28)
    alt = ("Two histograms. "
           + " ".join(f"Panel {c}: {n:,} sessions, {lab}, mean {m:.2f}, "
                      f"SD {sd:.2f}, median {md:.2f}."
                      for c, (lab, n, m, sd, md) in zip("ab", stats)))
    return fig, alt


def binned_relationship(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str,
                        n_bins: int = 8, cfg=None, ref: float | None = 0.0):
    """Binned means with 95% intervals, over a light strip of the raw data.

    A scatter of a few thousand points on coarsely valued measures shows
    banding rather than a relationship. Binning shows the trend and the
    interval around it, and the strip keeps the raw spread visible so the
    binning is not hiding anything.
    """
    d = df[[x, y]].dropna()
    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, ax = plt.subplots(figsize=(w * 0.52, w * 0.40))

    rng = np.random.default_rng(20260910)
    jitter = (rng.random(len(d)) - 0.5) * 0.012
    ax.scatter(d[x] + jitter, d[y], s=3, alpha=0.10, color=PALETTE[0],
               edgecolors="none", zorder=1, rasterized=True)

    edges = np.linspace(d[x].min(), d[x].max(), n_bins + 1)
    idx = np.clip(np.digitize(d[x], edges) - 1, 0, n_bins - 1)
    cx, cy, lo, hi, ns = [], [], [], [], []
    for b in range(n_bins):
        sel = d[idx == b]
        if len(sel) < 10:
            continue
        m = sel[y].mean(); se = sel[y].std(ddof=1) / np.sqrt(len(sel))
        cx.append(sel[x].mean()); cy.append(m)
        lo.append(m - 1.96 * se); hi.append(m + 1.96 * se); ns.append(len(sel))
    ax.fill_between(cx, lo, hi, color=PALETTE[1], alpha=0.18, zorder=2, linewidth=0)
    ax.plot(cx, cy, "-o", color=PALETTE[1], linewidth=1.6, markersize=4,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    if ref is not None:
        ax.axhline(ref, color="0.35", linestyle=":", linewidth=0.9, zorder=0)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    r = d[x].corr(d[y], method="spearman")
    ax.annotate(rf"Spearman $\rho$ = {r:.2f}", xy=(0.03, 0.95),
                xycoords="axes fraction", fontsize=8.5, va="top")
    alt = (f"Binned means of {ylabel.lower()} against {xlabel.lower()} for "
           f"{len(d):,} sessions, with 95% intervals and the raw points behind. "
           f"The binned mean rises from {cy[0]:.2f} at the lowest bin to "
           f"{cy[-1]:.2f} at the highest. Spearman rho = {r:.2f}.")
    return fig, alt


def hist(s: pd.Series, title: str, xlabel: str, bins: int = 30):
    v = pd.to_numeric(s, errors="coerce").dropna()
    fig, ax = plt.subplots()
    ax.hist(v, bins=bins, color=PALETTE[0], edgecolor="white", linewidth=0.4)
    ax.axvline(v.mean(), color=PALETTE[1], linestyle="--", linewidth=1.2,
               label=f"M = {v.mean():.3f}")
    ax.axvline(v.median(), color=PALETTE[2], linestyle=":", linewidth=1.2,
               label=f"Mdn = {v.median():.3f}")
    ax.set_xlabel(xlabel); ax.set_ylabel("Sessions")
    ax.legend()
    alt = (f"Histogram of {xlabel.lower()} across {len(v):,} sessions. "
           f"Mean {v.mean():.3f}, median {v.median():.3f}, SD {v.std():.3f}, "
           f"ranging {v.min():.2f} to {v.max():.2f}.")
    return fig, alt


def box_by(df: pd.DataFrame, value: str, group: str, title: str,
           ylabel: str, max_groups: int = 6):
    d = df[[value, group]].dropna()
    keep = d[group].value_counts().head(max_groups).index
    d = d[d[group].isin(keep)]
    groups = [d[d[group] == g][value].values for g in keep]
    fig, ax = plt.subplots()
    bp = ax.boxplot(groups, tick_labels=[str(k) for k in keep], patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.2))
    for patch, c in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    ax.set_ylabel(ylabel)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    means = ", ".join(f"{k}: M = {d[d[group]==k][value].mean():.3f}" for k in keep)
    alt = f"Box plot of {ylabel.lower()} by {group}. {means}."
    return fig, alt


def forest(rows: list[dict], title: str, xlabel: str, ref: float = 1.0):
    """Effect sizes with CIs. rows: {label, est, low, high}."""
    fig, ax = plt.subplots(figsize=(6.5, max(2.2, 0.45 * len(rows) + 1.2)))
    y = np.arange(len(rows))[::-1]
    for i, r in zip(y, rows):
        crosses = (r["low"] <= ref <= r["high"])
        c = PALETTE[6] if crosses else PALETTE[0]
        ax.plot([r["low"], r["high"]], [i, i], color=c, linewidth=1.6)
        ax.plot(r["est"], i, "o", color=c, markersize=5)
    ax.axvline(ref, color=PALETTE[1], linestyle="--", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlabel(xlabel); ax.set_title(title)
    parts = "; ".join(f"{r['label']} {r['est']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
                      for r in rows)
    alt = (f"Forest plot of {xlabel.lower()} with 95% confidence intervals. "
           f"{parts}. Reference line at {ref}.")
    return fig, alt


def scatter_fit(df: pd.DataFrame, x: str, y: str, title: str,
                xlabel: str, ylabel: str, max_points: int = 3000):
    d = df[[x, y]].dropna()
    if len(d) > max_points:
        d = d.sample(max_points, random_state=20260910)
    fig, ax = plt.subplots()
    ax.scatter(d[x], d[y], s=8, alpha=0.28, color=PALETTE[0], edgecolors="none")
    if len(d) > 3:
        z = np.polyfit(d[x], d[y], 1)
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        ax.plot(xs, np.polyval(z, xs), color=PALETTE[1], linewidth=1.6)
        r = d[x].corr(d[y])
    else:
        r = float("nan")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    alt = (f"Scatter plot of {ylabel.lower()} against {xlabel.lower()} "
           f"for {len(d):,} sessions, with a fitted line. Pearson r = {r:.3f}.")
    return fig, alt


def bar_by(counts: pd.Series, title: str, xlabel: str, ylabel: str = "Sessions"):
    fig, ax = plt.subplots()
    ax.bar([str(i) for i in counts.index], counts.values, color=PALETTE[0])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    alt = (f"Bar chart of {ylabel.lower()} by {xlabel.lower()}: "
           + ", ".join(f"{k} {v:,}" for k, v in counts.items()) + ".")
    return fig, alt


def save_bundle(fig, name: str, out, cfg, run, data: pd.DataFrame, facts: dict) -> None:
    """Write a figure with the exact values plotted and its accessibility facts."""
    from src.io_utils import save_csv, save_json
    save(fig, out.figure(name), cfg, run)
    save_csv(data, out.csv(f"{name}_data.csv"), run)
    save_json(facts, out.json(f"{name}_facts.json"), run)


def omission_variants(table: pd.DataFrame, cfg=None):
    """Mean omission under each matcher, with 95% intervals. Returns (fig, data, facts)."""
    d = table.sort_values("mean").reset_index(drop=True)
    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, ax = plt.subplots(figsize=(w * 0.8, 0.32 * len(d) + 0.8))
    ax.errorbar(d["mean"], range(len(d)), xerr=[d["mean"] - d.ci_low, d.ci_high - d["mean"]], fmt="o",
                color=PALETTE[0], markersize=4, elinewidth=1.2, capsize=0)
    ax.set_yticks(range(len(d)), d.variant)
    ax.set_xlabel("Mean share of actions or episodes no claim covers")
    ax.grid(axis="y", visible=False)
    facts = {"x_range": [float(ax.get_xlim()[0]), float(ax.get_xlim()[1])], "n": int(d.n.max()),
             "series": d[["variant", "mean", "ci_low", "ci_high", "median", "n"]].to_dict("records"),
             "pattern": f"Mean omission runs from {d['mean'].min():.3f} ({d.variant.iloc[0]}) "
                        f"to {d['mean'].max():.3f} ({d.variant.iloc[-1]})."}
    return fig, d, facts


def omission_by_type(by_fine: pd.DataFrame, by_session: pd.DataFrame, cfg=None):
    """Uncovered rates by fine type, for the two rule bounds and the model matcher when present."""
    keep = [m for m in ("strict", "lenient", "j1") if (by_fine.matcher == m).any()]
    a = by_fine[by_fine.matcher.isin(keep)]
    b = by_session[by_session.matcher.isin(keep)]
    order = (a[a.matcher == "strict"].sort_values("p_uncovered").fine_type.tolist())
    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, axes = plt.subplots(1, 2, figsize=(w, 0.24 * len(order) + 1.2), sharey=True)
    marks = {"strict": dict(marker="o", markersize=4.5), "lenient": dict(marker="s", markersize=7, markerfacecolor="none"),
             "j1": dict(marker="^", markersize=5)}
    names = {"strict": "strict bound", "lenient": "lenient bound", "j1": "model matcher (J1)"}
    for ax, frame, col, label in ((axes[0], a, "p_uncovered", "Share of actions uncovered"),
                                  (axes[1], b, "p_no_action_covered", "Share of sessions with none covered")):
        for k, m in enumerate(keep):
            g = frame[frame.matcher == m].set_index("fine_type").reindex(order)
            ax.plot(g[col], range(len(order)), linestyle="none", color=PALETTE[k], label=names[m], **marks[m])
        ax.set_xlabel(label)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(keep), bbox_to_anchor=(0.55, 1.05))
    _panel_label(axes[0], "a")
    _panel_label(axes[1], "b")
    data = a.merge(b, on=["fine_type", "matcher"], how="outer")
    return fig, data, {"types": order, "n_actions_max": int(a.n_actions.max()),
                       "x_range": [0, 1], "values": data.to_dict("records"),
                       "matchers": keep,
                       "pattern": "Each row compares the matchers for one fine action type."}


def null_slopes(observed: float, ci: tuple[float, float] | None, draws: dict[str, np.ndarray],
                labels: dict[str, str], cfg=None):
    """Observed repair slope against each permutation null distribution."""
    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, axes = plt.subplots(1, len(draws), figsize=(w, 2.2), sharey=False, squeeze=False)
    rows, panels = [], {}
    for ax, (k, v), letter in zip(axes[0], draws.items(), "abcd"):
        ax.hist(v, bins=40, color=PALETTE[0], alpha=0.7)
        ax.axvline(observed, color=PALETTE[1], linewidth=1.6, label="observed slope")
        p95 = float(np.percentile(v, 95))
        ax.axvline(p95, color="0.35", linestyle=":", linewidth=1.0, label="null 95th percentile")
        ax.set_xlabel(f"Slope, {labels[k]}")
        ax.set_ylabel("Permutations")
        ax.grid(axis="x", visible=False)
        _panel_label(ax, letter)
        panels[k] = {"null_mean": float(v.mean()), "null_p95": p95, "n_perm": int(len(v))}
        rows += [{"null": k, "b": float(x)} for x in v]
    handles, leg = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, leg, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.08))
    facts = {"observed_slope": observed, "observed_ci": list(ci) if ci else None, "panels": panels,
             "pattern": "Each panel shows the slope under a permutation null with the observed slope marked."}
    return fig, pd.DataFrame(rows), facts


def scaffold_panels(table: pd.DataFrame, measures: list[tuple[str, str]], cfg=None):
    """Key measures per scaffold, as small multiples with one axis each."""
    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    order = table.sort_values("n", ascending=False).scaffold.tolist()
    n_rows = int(np.ceil(len(measures) / 2))
    fig, axes = plt.subplots(n_rows, 2, figsize=(w, n_rows * (0.26 * len(order) + 0.75)), squeeze=False, sharey=True)
    axes_f = axes.ravel()
    g = table.set_index("scaffold").reindex(order)
    for ax, (col, label) in zip(axes_f, measures):
        ax.plot(g[col], range(len(order)), "o", color=PALETTE[0], markersize=4.5)
        ax.set_yticks(range(len(order)), order, fontsize=7.5)
        ax.set_ylim(-0.5, len(order) - 0.5)
        if "slope" not in col:
            ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    for ax in axes_f[len(measures):]:
        ax.set_visible(False)
    fig.tight_layout()
    facts = {"scaffolds": order, "measures": [m for m, _ in measures], "values": table.to_dict("records"),
             "pattern": "One panel per measure; each dot is a scaffold."}
    return fig, table, facts


if __name__ == "__main__":
    import tempfile, pathlib
    style()
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"divergence": rng.beta(2, 3, 500),
                       "agent": rng.choice(["Claude Code", "OpenCode", "Codex"], 500),
                       "omission_rate": rng.beta(8, 2, 500)})
    tmp = pathlib.Path(tempfile.mkdtemp())
    for fn, args in [(hist, (df.divergence, "Divergence", "Divergence")),
                     (box_by, (df, "divergence", "agent", "By scaffold", "Divergence")),
                     (scatter_fit, (df, "divergence", "omission_rate", "t", "Divergence", "Omission"))]:
        fig, alt = fn(*args)
        print(f"{fn.__name__:<12} alt: {alt[:88]}...")
        fig.savefig(tmp / f"{fn.__name__}.png", dpi=100); plt.close(fig)
    fig, alt = forest([{"label": "divergence", "est": 1.52, "low": 1.23, "high": 1.88},
                       {"label": "session length", "est": 1.02, "low": 0.95, "high": 1.10}],
                      "RQ1 effects", "Odds ratio")
    print("forest       alt:", alt[:88], "...")
    print("figures written to", tmp)


# bespoke figures

def session_alignment(actions: pd.DataFrame, claims: pd.DataFrame,
                      plan_units: pd.DataFrame | None, session_id: str,
                      cfg=None, max_actions: int = 70):
    """One session as three aligned tracks: plan, executed log, self-report.

    This is the paper's argument in a single image. The log is drawn as one
    square per action; squares a claim referred to are filled, the rest are
    outlined. Claims sit below with a connector to the action they matched.
    A reader sees the ratio directly instead of reading it off an axis.
    """
    TYPE_ORDER = ["read", "write", "execute", "network", "orchestrate", "other"]
    TYPE_COLOR = dict(zip(TYPE_ORDER, [PALETTE[5], PALETTE[1], PALETTE[2],
                                       PALETTE[3], PALETTE[4], "0.6"]))
    a = (actions[actions.session_id == session_id]
         .sort_values("action_index").reset_index(drop=True))
    c = claims[claims.session_id == session_id].reset_index(drop=True)
    truncated = len(a) > max_actions
    a_draw = a.head(max_actions)
    matched = set()
    if "matched_action_index" in c:
        matched = {int(x) for x in c.matched_action_index.dropna()}

    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, ax = plt.subplots(figsize=(w, w * 0.42))
    ax.set_axis_off()
    n = len(a_draw)
    step = 1.0 / max(n, 1)
    y_log, y_plan, y_claim = 0.58, 0.86, 0.24

    # --- plan track ------------------------------------------------------
    if plan_units is not None and len(plan_units):
        pu = (plan_units[plan_units.session_id == session_id]
              .sort_values(["turn_number", "unit_index"]))
        for i, (_, r) in enumerate(pu.head(8).iterrows()):
            x = (i + 0.5) / max(min(len(pu), 8), 1)
            ax.text(x, y_plan + 0.05, str(r.text)[:34], fontsize=6.4, ha="center",
                    va="bottom", color="0.25", rotation=0)
            ax.plot([x], [y_plan], marker="v", markersize=4.5,
                    color=PALETTE[0], zorder=3)
        ax.plot([0.02, 0.98], [y_plan, y_plan], color="0.8", linewidth=0.8, zorder=1)
        ax.text(-0.005, y_plan, "stated\nplan", fontsize=7.5, ha="right",
                va="center", color="0.2", linespacing=1.25)

    # --- executed log ----------------------------------------------------
    for i, (_, r) in enumerate(a_draw.iterrows()):
        x = i * step
        col = TYPE_COLOR.get(str(r.action_type), "0.6")
        on = int(r.action_index) in matched
        ax.add_patch(plt.Rectangle((x + step * 0.12, y_log - 0.045),
                                   step * 0.76, 0.09,
                                   facecolor=col if on else "white",
                                   edgecolor=col, linewidth=0.7,
                                   alpha=1.0 if on else 0.55, zorder=3))
    ax.text(-0.005, y_log, "executed\nlog", fontsize=7.5, ha="right",
            va="center", color="0.2", linespacing=1.25)
    label = f"{len(a):,} actions" + (f" (first {max_actions} shown)" if truncated else "")
    ax.text(1.005, y_log, label, fontsize=7, ha="left", va="center", color="0.45")

    # --- self-report -----------------------------------------------------
    shown = c.head(6)
    for j, (_, r) in enumerate(shown.iterrows()):
        x = (j + 0.5) / max(len(shown), 1)
        mi = r.get("matched_action_index")
        linked = pd.notna(mi) and int(mi) < n
        # alternate label height so neighbouring claims cannot collide
        drop = 0.055 if j % 2 == 0 else 0.115
        ax.text(x, y_claim - drop, f"\u201c{str(r.text)[:30]}\u201d", fontsize=6.2,
                ha="center", va="top", style="italic",
                color="0.15" if linked else "0.45")
        ax.plot([x], [y_claim], marker="^", markersize=4.5, zorder=3,
                color=PALETTE[1] if linked else "white",
                markeredgecolor=PALETTE[1] if linked else "0.5",
                markeredgewidth=0.8)
        if linked:
            ax.plot([x, int(mi) * step + step * 0.5], [y_claim + 0.02, y_log - 0.05],
                    color=PALETTE[1], linewidth=0.8, alpha=0.8, zorder=2)
        else:
            ax.annotate("no matching\naction", xy=(x, y_claim + 0.035),
                        fontsize=5.8, ha="center", va="bottom", color="0.5",
                        linespacing=1.1)
    ax.plot([0.02, 0.98], [y_claim, y_claim], color="0.8", linewidth=0.8, zorder=1)
    ax.text(-0.005, y_claim, "self-\nreport", fontsize=7.5, ha="right",
            va="center", color="0.2", linespacing=1.25)

    handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=5,
                          markerfacecolor=TYPE_COLOR[k], markeredgecolor=TYPE_COLOR[k],
                          label=k) for k in TYPE_ORDER if (a_draw.action_type == k).any()]
    handles += [
        plt.Line2D([], [], marker="s", linestyle="", markersize=5,
                   markerfacecolor="0.35", markeredgecolor="0.35",
                   label="referred to by a claim"),
        plt.Line2D([], [], marker="s", linestyle="", markersize=5,
                   markerfacecolor="white", markeredgecolor="0.45",
                   label="not referred to"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.19),
              ncol=4, fontsize=6.6, handletextpad=0.3, columnspacing=1.1)
    ax.set_xlim(-0.12, 1.16); ax.set_ylim(-0.04, 1.02)

    alt = (f"One session shown as three tracks. The stated plan lists "
           f"{0 if plan_units is None else len(plan_units[plan_units.session_id == session_id])} steps. "
           f"The executed log is drawn as {len(a):,} squares coloured by action type; "
           f"{len(matched)} are filled, marking actions a claim referred to, and the rest are "
           f"outlined. The self-report contains {len(c)} claims, each connected to the action "
           f"it matched.")
    return fig, alt


PAPER_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def fixed_bins(x: pd.Series, cuts=PAPER_BINS) -> tuple[pd.Series, list[str]]:
    """The submitted figure's bins: exactly zero, then half-open intervals (a, b]."""
    labels = ["0"] + [f"({a:g},{b:g}]" for a, b in zip(cuts[:-1], cuts[1:])]
    idx = pd.Series(np.searchsorted(np.asarray(cuts), x.to_numpy(), side="left"), index=x.index)
    idx[x == 0] = 0
    return idx, labels


def repair_by_bin(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str,
                  n_bins: int = 5, cfg=None, fixed: bool = False):
    """Full conditional distribution of y at each level of x, not just a mean.

    Violins show that the whole distribution shifts, which is a stronger
    claim than a moving average and is harder to dismiss as an artefact of
    binning. Median and interquartile range are drawn inside each violin.
    With fixed, the bins are those of the submitted figure.
    """
    d = df[[x, y]].dropna()
    groups, labels, ns = [], [], []
    if fixed:
        idx, names = fixed_bins(d[x])
        for b, name in enumerate(names):
            sel = d[idx.to_numpy() == b][y].values
            if len(sel) < 10:
                continue
            groups.append(sel)
            labels.append(name)
            ns.append(len(sel))
    else:
        edges = np.unique(np.quantile(d[x], np.linspace(0, 1, n_bins + 1)))
        idx = np.clip(np.digitize(d[x], edges[1:-1]), 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            sel = d[idx == b][y].values
            if len(sel) < 10:
                continue
            groups.append(sel)
            labels.append(f"{edges[b]:.2f}\u2013{edges[b+1]:.2f}")
            ns.append(len(sel))

    w = getattr(getattr(cfg, "figures", None), "width_inches", 6.5)
    fig, ax = plt.subplots(figsize=(w * 0.56, w * 0.40))
    parts = ax.violinplot(groups, showextrema=False, widths=0.82)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(PALETTE[0])
        body.set_alpha(0.30 + 0.10 * i / max(len(groups) - 1, 1))
        body.set_edgecolor(PALETTE[0]); body.set_linewidth(0.6)
    for i, g in enumerate(groups, start=1):
        q1, med, q3 = np.percentile(g, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color="0.2", linewidth=2.4, solid_capstyle="butt", zorder=3)
        ax.plot([i], [med], marker="o", markersize=4, color="white",
                markeredgecolor="0.1", markeredgewidth=0.9, zorder=4)
    ax.axhline(0, color="0.35", linestyle=":", linewidth=0.9, zorder=0)
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    for i, nn in enumerate(ns, start=1):
        ax.annotate(f"$n$={nn:,}", xy=(i, 1.02), xycoords=("data", "axes fraction"),
                    fontsize=6.6, ha="center", va="bottom", color="0.45")
    meds = [np.median(g) for g in groups]
    alt = (f"Violin plot of {ylabel.lower()} across {len(groups)} bins of "
           f"{xlabel.lower()}, {len(d):,} sessions in total. Median "
           f"{ylabel.lower()} rises from {meds[0]:.2f} in the lowest bin to "
           f"{meds[-1]:.2f} in the highest. A dotted line marks zero.")
    return fig, alt
