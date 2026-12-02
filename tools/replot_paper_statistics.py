#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replot Figures 5--7 from saved statistics; never run trajectories.

Figure 5 consumes the *pooled* tail_ratios.csv from tail_analyze.py. Its R,
low95 and high95 columns are plotted as saved, without re-estimating them.
Figures 6--7 consume v5/v6 figure_metrics_per_seed.csv and retain the original
mean and standard error across seeds. They do not replace the pooled estimator.
The Gaussian reference formulas and quadrature are retained from the archived
tail_analyze.py, model.py and analyze.py.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TIMES = [2.0, 6.0, 10.0]


def configure_style():
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "mathtext.default": "it",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def read_rows(path, required):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("%s: missing columns %s" % (path, sorted(missing)))
        rows = list(reader)
    if not rows:
        raise ValueError("Empty CSV: %s" % path)
    return rows


def save_figure(fig, out, name, dpi=300):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.0)
    fig.savefig(str(out / (name + ".pdf")), bbox_inches="tight")
    fig.savefig(str(out / (name + ".png")), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("Saved %s.[pdf,png]" % (out / name))


def plot_pooled_figure5(csv_path, out, dpi=300):
    """Use archived pooled ratios and intervals verbatim, one campaign only."""
    required = ["tau", "N", "q", "n_colored", "hits_colored", "n_white",
                "hits_white", "R", "low95", "high95", "status"]
    raw = read_rows(csv_path, required)
    rows = []
    seen = set()
    for row in raw:
        numeric = {k: float(row[k]) for k in required if k != "status"}
        numeric["status"] = row["status"]
        key = tuple(numeric[k] for k in ("tau", "N", "q"))
        if key in seen:
            raise ValueError("Duplicate tau/N/q: use one pooled campaign per plot")
        seen.add(key)
        rows.append(numeric)
    expected = {(t, n, q) for t in [0.05, 0.1, 0.2, 0.5, 1.0]
                for n in TIMES for q in [2.0, 3.0, 4.0]}
    if not expected.issubset(seen):
        raise ValueError("Incomplete pooled table; missing %s" % sorted(expected - seen))
    configure_style()
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.7))
    for i, N in enumerate(TIMES):
        ax = axes[i]
        unresolved = False
        for qi, q in enumerate([2, 3, 4]):
            selected = sorted((r for r in rows if r["N"] == N and r["q"] == q),
                              key=lambda r: r["tau"])
            for r in selected:
                if r["hits_white"] <= 0:
                    unresolved = True
                    continue
                if r["hits_colored"] == 0 and np.isfinite(r["high95"]):
                    ax.errorbar(r["tau"], r["high95"],
                                yerr=max(r["high95"] * 0.2, 1e-6),
                                uplims=True, fmt="v", color="C%d" % qi)
                elif np.isfinite([r["R"], r["low95"], r["high95"]]).all():
                    if not 0 <= r["low95"] <= r["R"] <= r["high95"]:
                        raise ValueError("Invalid interval in pooled row: %s" % r)
                    ax.errorbar(r["tau"], r["R"],
                                yerr=[[r["R"] - r["low95"]],
                                      [r["high95"] - r["R"]]],
                                fmt="o", color="C%d" % qi)
                else:
                    unresolved = True
            # Same source-only free-integration reference as tail_analyze.py.
            ts = np.linspace(0.001, 1, 200)
            s = np.sqrt(1 - ts / N * (1 - np.exp(-N / ts)))
            ax.plot(ts, norm.sf(q / s) / norm.sf(q), ":", color="C%d" % qi,
                    label=r"$q=%g$" % q)
        if unresolved:
            ax.text(0.02, 0.02, "Unbounded intervals omitted; see CSV",
                    transform=ax.transAxes, fontsize=8)
        ax.axhline(1, color="grey", lw=0.7)
        ax.set(xlabel=r"Correlation time $\tau_c$",
               ylabel=r"Pooled tail ratio $R_q$",
               title=r"(%s) $N=%g$" % (chr(97 + i), N))
        ax.legend(loc="lower left", ncol=3, frameon=False)
    save_figure(fig, out, "Figure5_pooled", dpi)
    return rows


def free_variance(t, B, tau, kernel="ou"):
    """Unchanged expression from v5 model.py (reference curves only)."""
    t = np.asarray(t, dtype=float)
    if tau == 0:
        return B * B * t
    if kernel == "md":
        x = t / tau
        return B * B * tau * (np.logaddexp(x, -x) - np.log(2))
    x = t / tau
    f = x + np.expm1(-x)
    f = np.where(x < 1e-3, x*x/2 - x**3/6 + x**4/24 - x**5/120, f)
    return B * B * tau * f


def gaussian_js(s):
    """Unchanged quadrature from v5 analyze.py (reference curves only)."""
    def integrand(x):
        p, q = norm.pdf(x), norm.pdf(x, scale=s)
        m = (p + q) / 2
        if m == 0:
            return 0.0
        return 0.5 * ((p*np.log(p/m) if p > 0 else 0) +
                      (q*np.log(q/m) if q > 0 else 0))
    return np.sqrt(max(0, quad(integrand, -12*max(1, s),
                               12*max(1, s), epsabs=1e-10)[0]))


def metric_rows(csv_path):
    keys = ["B0", "tau", "N", "seed", "JS", "Q", "W1", "R3"]
    raw = read_rows(csv_path, keys + ["kernel"])
    rows, seen = [], set()
    for row in raw:
        r = {k: float(row[k]) for k in keys}
        r["kernel"] = row["kernel"]
        key = tuple(r[k] for k in ("B0", "kernel", "tau", "N", "seed"))
        if key in seen:
            raise ValueError("Duplicate per-seed metric row: %s" % (key,))
        seen.add(key)
        rows.append(r)
    return rows


def plot_metrics_figures(csv_path, out, dpi=300, V0=1e-10, phi0=5.5):
    """Original seed means/SE; no raw sample reconstruction or smoothing."""
    rows = metric_rows(csv_path)
    configure_style()
    e = np.exp(-np.sqrt(2/3) * phi0)
    bvac = np.sqrt(V0 * (1-e)**2 / 3) / (2*np.pi)
    summaries = {}

    def selected(b, k, t, N):
        rr = [r for r in rows if r["B0"] == b and r["kernel"] == k
              and r["tau"] == t and r["N"] == N]
        if not rr:
            raise ValueError("Missing saved metrics B0=%g kernel=%s tau=%g N=%g" %
                             (b, k, t, N))
        return rr

    def pred(b, k, t, N):
        return np.sqrt((free_variance(N, b, t, k) + bvac*bvac*N) /
                       ((b*b + bvac*bvac)*N))

    def point(ax, x, rr, metric, label=None, color=None):
        y = np.array([r[metric] for r in rr])
        y = y[np.isfinite(y)]
        if not len(y):
            raise ValueError("No finite %s values for requested point" % metric)
        se = y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else None
        ax.errorbar(x, y.mean(), yerr=se, fmt="o", label=label, color=color)
        r = rr[0]
        key = (r["B0"], r["kernel"], r["tau"], r["N"], metric)
        summaries[key] = dict(B0=r["B0"], kernel=r["kernel"], tau=r["tau"],
                              N=r["N"], metric=metric, n_valid=len(y),
                              mean=float(y.mean()), SE=float(se) if se is not None else None)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    for bi, b in enumerate([0.005, 0.01, 0.02]):
        for t in [0, 0.2, 1]:
            point(axes[0], t, selected(b, "ou", t, 10.0), "Q",
                  label=r"$B_0=%g$" % b if t == 0 else None, color="C%d" % bi)
        ts = np.linspace(0, 1, 101)
        axes[0].plot(ts, [pred(b, "ou", t, 10.0) for t in ts], ":", color="C%d" % bi)
    for ti, t in enumerate([0.2, 1]):
        for b in [0.005, 0.01, 0.02]:
            point(axes[1], b, selected(b, "ou", t, 10.0), "W1",
                  label=r"$\tau_c=%g$" % t if b == 0.01 else None, color="C%d" % ti)
    axes[0].set(xlabel=r"$\tau_c$", ylabel=r"$Q_{0.99}/Q_{0.99}^{(0)}$",
                title=r"(a) $N=10$")
    axes[1].set(xlabel=r"$B_0$", ylabel=r"$W_1$ ($\zeta$ proxy)", title=r"(b) $N=10$")
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].legend(loc="upper left", frameon=False)
    save_figure(fig, out, "Figure6", dpi)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    labels = [r"$d_{\mathrm{JS}}$", r"$R_3$", r"$Q_{0.99}/Q_{0.99}^{(0)}$"]
    for i, N in enumerate([2.0, 10.0]):
        for ki, k in enumerate(["ou", "md"]):
            for t in [0.2, 1]:
                rr = selected(0.01, k, t, N)
                for j, metric in enumerate(["JS", "R3", "Q"]):
                    point(axes[i, j], t, rr, metric,
                          label={"ou": "OU", "md": "Mahbub–De"}[k] if t == 1 else None,
                          color="C%d" % ki)
            ts = np.linspace(0.2, 1, 51)
            ss = [pred(0.01, k, t, N) for t in ts]
            predictions = [[gaussian_js(s) for s in ss],
                           [norm.sf(3/s)/norm.sf(3) for s in ss], ss]
            for j, ys in enumerate(predictions):
                axes[i, j].plot(ts, ys, ":", color="C%d" % ki)
        for j in range(3):
            axes[i, j].set(xlabel=r"Matched $\tau_{\mathrm{int}}$", ylabel=labels[j],
                           title=r"(%s) $N=%g$" % (chr(97 + i*3+j), N))
            axes[i, j].set_xticks([0.2, 0.6, 1.0])
            axes[i, j].legend(loc="best", fontsize=8, frameon=False)
    save_figure(fig, out, "Figure7", dpi)
    return list(summaries.values())


def input_info(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pooled-tail-csv", help="One tail_analyze.py pooled tail_ratios.csv")
    parser.add_argument("--metrics-csv", help="v5/v6 figure_metrics_per_seed.csv")
    parser.add_argument("--out", required=True, help="New figure directory")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--V0", type=float, default=1e-10,
                        help="Plateau V0 for the original Figure6/7 reference curves")
    parser.add_argument("--phi0", type=float, default=5.5,
                        help="Initial field for the original Figure6/7 reference curves")
    args = parser.parse_args(argv)
    if not (args.pooled_tail_csv or args.metrics_csv):
        parser.error("Supply --pooled-tail-csv and/or --metrics-csv")
    if args.dpi <= 0 or args.V0 < 0:
        parser.error("dpi must be positive and V0 nonnegative")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audit = dict(simulations_run=False, pooled_intervals="Saved low95/high95, unchanged",
                 metric_error_bars="SE across seeds, as in original v5 figures",
                 reference_parameters=dict(V0=args.V0, phi0=args.phi0))
    if args.pooled_tail_csv:
        audit["pooled_input"] = input_info(args.pooled_tail_csv)
        plotted = plot_pooled_figure5(args.pooled_tail_csv, out, args.dpi)
        audit["pooled_rows"] = len(plotted)
    if args.metrics_csv:
        audit["metrics_input"] = input_info(args.metrics_csv)
        audit["plotted_metric_summaries"] = plot_metrics_figures(
            args.metrics_csv, out, args.dpi, args.V0, args.phi0)
    (out / "replot_provenance.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
