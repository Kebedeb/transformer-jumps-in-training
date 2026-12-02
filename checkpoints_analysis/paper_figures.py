"""Paper figures drawn from existing results only (no new analysis).

    python -m checkpoints_analysis.paper_figures

Inputs (read only):
  logs/run_results.md            batch-1 t50 (per-run jump table)
  logs/confirmation_results.md   batch-2 t50 (3.1), replication (4), specificity (6),
                                 control validity (2) and snapped anchors (1)
  logs/stress_results.md         S3/S4 vs main comparison (5)
  logs/sensitivity_results.md    S1 grid, batch 1 ("Number of variants" table)
  logs/sensitivity_batch2.md     S1 grid, batch 2 (same table)
  runs/*_main/metrics.csv        behaviour curves (fig 1)
  runs/*_main, runs/*_ctrl_*/signals.csv
                                 attention-entropy curves (fig 2), smoothed and
                                 centred with the unchanged precursor_analysis functions
                                 and pre-registered defaults, as in the confirmation figure.

Outputs: paper/figures/fig{1..4}_*.png (300 dpi) and .pdf, logs/paper_figures_report.md.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from checkpoints_analysis import precursor_analysis as pa
from checkpoints_analysis.jump_detection import TASKS as JD_TASKS, read_metrics, stays_above_step
from checkpoints_analysis.sensitivity import parse_confirmation_t50

REPO = Path(__file__).resolve().parent.parent
LOGS = REPO / "logs"
OUT_DIR = REPO / "paper" / "figures"
REPORT = LOGS / "paper_figures_report.md"
SRC = {
    "run_results": LOGS / "run_results.md",
    "confirmation": LOGS / "confirmation_results.md",
    "stress": LOGS / "stress_results.md",
    "sens1": LOGS / "sensitivity_results.md",
    "sens2": LOGS / "sensitivity_batch2.md",
}
TASKS = pa.TASK_ORDER
TASK_TITLE = {"induction": "Induction heads", "icl": "In-context learning", "grokking": "Grokking"}
METRIC_LABEL = {"induction": "Held-out accuracy", "icl": "Fresh-map accuracy",
                "grokking": "Validation accuracy"}
SIG_SHORT = {
    "weight_norm_total": "Weight norm",
    "resid{L}_eff_rank": "Effective rank",
    "resid{L}_part_ratio": "Participation ratio",
    "1 - resid{L}_cka_prev": "1 − CKA (prev.)",
    "mean attn_L*H*_entropy": "Attention entropy",
    "max attn_L*H*_prev_token": "Prev-token score",
}
STRESS_EXP = {"induction": "induction_s4_lr1e3", "icl": "icl_s4_lr3e4", "grokking": "grokking_s3_2L64"}
ENTROPY = "mean attn_L*H*_entropy"
# Reference palette (dataviz skill, references/palette.md): categorical slots 1-2 (validated
# all-pairs, light mode), neutral gray for controls, blue sequential ramp for magnitude/status.
C_B1, C_B2, C_CTRL = "#2a78d6", "#eb6834", "#8a8a8a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BLUE_RAMP = ["#ffffff", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
STATUS_STYLE = {  # face, hatch, text colour
    "not confirmed": ("#f0efec", None, INK),
    "confirmed but non-specific": ("#9ec5f4", "////", INK),
    "confirmed and specific": ("#1c5cab", None, "#ffffff"),
}
COL_W = 3.4  # single-column width, inches


# ----------------------------------------------------------------------------- parsing
def table_after(path: Path, heading: str, stop: str | None = None):
    """Rows (list of cell lists) of the first markdown table after `heading`."""
    text = path.read_text(encoding="utf-8")
    sec = text.split(heading, 1)[1]
    if stop:
        sec = sec.split(stop, 1)[0]
    rows, started = [], False
    for line in sec.splitlines():
        if line.startswith("|"):
            started = True
            if set(line) <= set("|- "):
                continue
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif started:
            break
    return rows[0], rows[1:]


def sig_from_label(label):
    label = label.strip("`")
    for s in pa.SIGNALS:
        if pa.sig_label(s) == label:
            return s
    raise KeyError(label)


def parse_status():
    hdr, rows = table_after(SRC["confirmation"], "## 6. Specificity table")
    status = {(r[1], sig_from_label(r[0])): r[4] for r in rows}
    hdr, rows = table_after(SRC["confirmation"], "## 4. Replication table")
    i1, i2 = hdr.index("B1 dir"), hdr.index("B2 dir")
    dirs = {(r[1], sig_from_label(r[0])): (r[i1], r[i2]) for r in rows}
    return status, dirs


def parse_stress():
    hdr, rows = table_after(SRC["stress"], "## 5. Comparison with main configs")
    ia, ib, idr = (hdr.index("Status vs main (A)"), hdr.index("Status vs main (B)"),
                   hdr.index("Direction vs main"))
    out = {}
    for r in rows:
        exp = r[0].strip("`")
        task = next(t for t, e in STRESS_EXP.items() if e == exp)
        out[(task, sig_from_label(r[1]))] = {"A": r[ia], "B": r[ib], "dir": r[idr]}
    return out


def parse_sens(path):
    hdr, rows = table_after(path, "Number of variants (of 9)")
    out = {}
    for r in rows:
        s = sig_from_label(r[0])
        for t, cell in zip(hdr[1:], r[1:]):
            m = re.fullmatch(r"(\d+) \(default: (yes|no)\)", cell)
            out[(t, s)] = (int(m.group(1)), m.group(2) == "yes")
    return out


def parse_anchors_and_valid():
    text = SRC["confirmation"].read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.startswith("- Control anchors:"))
    anchors = {m.group(1): int(m.group(2))
               for m in re.finditer(r"(\w+) mean t50 [\d.]+ → snapped (\d+)", line)}
    hdr, rows = table_after(SRC["confirmation"], "Control validity")
    valid = {r[0]: (r[1], r[2], r[-1] == "valid") for r in rows}
    return anchors, valid


def parse_t50():
    _, rows = table_after(SRC["run_results"], "## Per-run jump steps")
    t50 = {(r[0], int(r[1])): int(r[3]) for r in rows}
    t50.update(parse_confirmation_t50(SRC["confirmation"]))
    return t50


# ----------------------------------------------------------------------------- run data
def main_runs():
    out = []
    for task in TASKS:
        for d in sorted((REPO / "runs").glob(f"*-{task}_main")):
            if not d.is_dir():
                continue
            seed = int(json.loads((d / "config.json").read_text())["seed"])
            if 1 <= seed <= 10:
                out.append({"task": task, "seed": seed, "dir": d,
                            "batch": 1 if seed <= 5 else 2})
    return out


def entropy_curve(d: Path, anchor: int, n_layers: int, a):
    cols = pa.read_csv_columns(d / "signals.csv")
    sigs, _, _ = pa.build_signals(cols, n_layers)
    steps, v = sigs[ENTROPY]
    sm = pa.rolling_median_centered(v, a.smooth_window)
    res = pa.detect_onset(steps, sm, anchor, a)
    return (steps - anchor) / anchor, sm - res["m"]


# ----------------------------------------------------------------------------- style
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    return plt


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = OUT_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.02)
        paths.append(p)
    return paths


def thousands(ax):
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda x, _: f"{x / 1000:g}k" if abs(x) >= 1000 else f"{x:g}"))


# ----------------------------------------------------------------------------- figures
def fig1(plt, runs, t50, notes):
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 4.6), constrained_layout=True)
    for ax, task in zip(axes, TASKS):
        rs = [r for r in runs if r["task"] == task]
        metric = JD_TASKS[task][0]
        for r in sorted(rs, key=lambda r: -r["batch"]):
            _, series = read_metrics(r["dir"] / "metrics.csv", metric)
            st = np.array([s for s, _ in series])
            v = np.array([x for _, x in series])
            c = C_B1 if r["batch"] == 1 else C_B2
            ax.plot(st, v, color=c, lw=0.8, alpha=0.85, zorder=2)
            t = t50[(task, r["seed"])]
            if stays_above_step(series, 0.5) != t:
                notes.append(f"fig1: {task} seed {r['seed']}: report t50 {t} ≠ recomputed "
                             f"{stays_above_step(series, 0.5)}")
            ax.plot([t], [v[st == t][0]], "o", ms=3.6, color=c, mec="white", mew=0.6, zorder=3)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(TASK_TITLE[task])
        ax.set_ylabel(f"{METRIC_LABEL[task]}\n(fraction correct)")
        thousands(ax)
        n1 = sum(r["batch"] == 1 for r in rs)
        n2 = sum(r["batch"] == 2 for r in rs)
        ax.text(0.99, 0.06, f"batch 1 n = {n1}, batch 2 n = {n2}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6, color=INK2)
    axes[-1].set_xlabel("Training step")
    H = [plt.Line2D([], [], color=C_B1, lw=1.2), plt.Line2D([], [], color=C_B2, lw=1.2),
         plt.Line2D([], [], marker="o", ls="", ms=3.6, color=INK2, mec="white"),
         plt.Line2D([], [], color=INK2, lw=0.6, ls=(0, (3, 2)))]
    fig.legend(H, ["Batch 1 (seeds 1–5)", "Batch 2 (seeds 6–10)", "t50", "0.5 threshold"],
               loc="outside lower center", ncol=2, frameon=False, handlelength=1.6,
               columnspacing=1.2)
    p = save(fig, "fig1_jumps")
    plt.close(fig)
    return p


def fig2(plt, runs, t50, anchors, valid):
    a = pa.parse_args([])
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 4.8), constrained_layout=True)
    used_ctrl, clipped = [], {}
    for ax, task in zip(axes, TASKS):
        ctrl = [(name, ct) for name, (t, ct, ok) in valid.items() if t == task and ok]
        for name, ct in ctrl:
            d = REPO / "runs" / name
            L = int(json.loads((d / "config.json").read_text())["model"]["n_layers"])
            x, y = entropy_curve(d, anchors[task], L, a)
            ax.plot(x, y, color=C_CTRL, lw=0.7, ls="-" if ct == "C1" else (0, (2.5, 1.5)),
                    alpha=0.9, zorder=1)
            used_ctrl.append(name)
        for r in sorted((r for r in runs if r["task"] == task), key=lambda r: -r["batch"]):
            L = int(json.loads((r["dir"] / "config.json").read_text())["model"]["n_layers"])
            x, y = entropy_curve(r["dir"], t50[(task, r["seed"])], L, a)
            clipped[task] = max(clipped.get(task, -np.inf), float(np.nanmax(x)))
            ax.plot(x, y, color=C_B1 if r["batch"] == 1 else C_B2, lw=0.8, alpha=0.85, zorder=2)
        ax.axvline(0, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
        ax.axhline(0, color=INK2, lw=0.4)
        ax.set_xlim(-1, 1)
        types = sorted({ct for _, ct in ctrl})
        ax.set_title(TASK_TITLE[task] + f"   (controls: {', '.join(types)})")
        ax.set_ylabel("Δ entropy (nats)")
    axes[-1].set_xlabel("(step − t50) / t50   (controls: step relative to anchor)")
    H = [plt.Line2D([], [], color=C_B1, lw=1.2), plt.Line2D([], [], color=C_B2, lw=1.2),
         plt.Line2D([], [], color=C_CTRL, lw=1.0),
         plt.Line2D([], [], color=C_CTRL, lw=1.0, ls=(0, (2.5, 1.5)))]
    fig.legend(H, ["Batch 1", "Batch 2", "C1 control", "C2 control"],
               loc="outside lower center", ncol=4, frameon=False, handlelength=1.8,
               columnspacing=0.9)
    p = save(fig, "fig2_entropy")
    plt.close(fig)
    return p, used_ctrl, clipped


def fig3(plt, status, dirs_, stress):
    from matplotlib.patches import Patch, Rectangle
    sigs = pa.SIGNALS
    fig, ax = plt.subplots(figsize=(COL_W, 3.0), constrained_layout=True)
    ax.grid(False)
    marked = []
    for i, s in enumerate(sigs):
        for j, t in enumerate(TASKS):
            st = status[(t, s)]
            face, hatch, tc = STATUS_STYLE[st]
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, facecolor=face,
                                   edgecolor="#ffffff" if hatch is None else "#5598e7",
                                   hatch=hatch, lw=0.0 if hatch is None else 0.0))
            d1, d2 = dirs_[(t, s)]
            label = d1 if st != "not confirmed" and d1 == d2 else "·"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center",
                    fontsize=11 if label != "·" else 8, color=tc, fontweight="bold")
            cmp = stress[(t, s)]
            which = [R for R in ("A", "B") if cmp[R] == "different"]
            if cmp["dir"] == "different":
                which.append("dir")
            if which:
                marked.append((t, s, which))
                ax.add_patch(plt.Polygon([[j + 0.97, i + 0.05], [j + 0.72, i + 0.05],
                                          [j + 0.97, i + 0.30]], closed=True,
                                         facecolor=INK, lw=0))
                ax.text(j + 0.06, i + 0.12, "S≠" + ("" if which == ["A", "B"] else
                                                    "(" + ",".join(which) + ")"),
                        ha="left", va="top", fontsize=5.5, color=tc)
    ax.set_xlim(0, 3)
    ax.set_ylim(len(sigs), 0)
    ax.set_xticks([j + 0.5 for j in range(3)], ["Induction", "ICL", "Grokking"])
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(sigs))], [SIG_SHORT[s] for s in sigs])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    H = [Patch(facecolor=STATUS_STYLE[k][0], hatch=STATUS_STYLE[k][1],
               edgecolor="#5598e7" if STATUS_STYLE[k][1] else STATUS_STYLE[k][0], label=k.capitalize())
         for k in STATUS_STYLE]
    H.append(plt.Polygon([[0, 0], [1, 0], [1, 1]], facecolor=INK, label="S3/S4 disagrees with main"))
    fig.legend(handles=H, loc="outside lower center", ncol=2, frameon=False, fontsize=6,
               handlelength=1.4, columnspacing=1.0)
    p = save(fig, "fig3_matrix")
    plt.close(fig)
    return p, marked


def fig4(plt, s1, s2):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    sigs = pa.SIGNALS
    ramp = ["#f0efec"] + [BLUE_RAMP[k] for k in (1, 3, 5, 6, 7, 8, 10, 12, 13)]  # 0 = neutral, 1..9
    cmap = ListedColormap(ramp)
    norm = BoundaryNorm(np.arange(-0.5, 10.5, 1), cmap.N)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.6), constrained_layout=True, sharey=True)
    for ax, (title, data) in zip(axes, (("Batch 1", s1), ("Batch 2", s2))):
        ax.grid(False)
        M = np.array([[data[(t, s)][0] for t in TASKS] for s in sigs])
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i, s in enumerate(sigs):
            for j, t in enumerate(TASKS):
                n, dflt = data[(t, s)]
                ax.text(j, i, str(n), ha="center", va="center", fontsize=7,
                        color="#ffffff" if n >= 5 else INK, fontweight="bold" if n else "normal")
                if dflt:
                    ax.plot(j + 0.3, i - 0.25, marker="o", ms=2.2,
                            color="#ffffff" if n >= 5 else INK, mew=0)
        for k in range(1, 3):
            ax.axvline(k - 0.5, color="#ffffff", lw=1.5)
        for k in range(1, len(sigs)):
            ax.axhline(k - 0.5, color="#ffffff", lw=1.5)
        ax.set_xticks(range(3), ["Ind.", "ICL", "Grok."])
        ax.set_yticks(range(len(sigs)), [SIG_SHORT[s] for s in sigs])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title)
    cb = fig.colorbar(im, ax=axes, ticks=[0, 3, 6, 9], fraction=0.05, pad=0.02)
    cb.set_label("Variants changing verdict (of 9)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.ax.minorticks_off()
    cb.set_ticks([0, 3, 6, 9])
    fig.text(0.0, -0.01, "● = precursor under default settings", fontsize=6, color=INK2,
             ha="left", va="top")
    p = save(fig, "fig4_sensitivity")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- main
def main():
    for k, p in SRC.items():
        if not p.is_file():
            sys.exit(f"missing input {p}")
    plt = setup_mpl()
    notes = []
    t50 = parse_t50()
    runs = main_runs()
    missing = [r for r in runs if (r["task"], r["seed"]) not in t50]
    if missing:
        sys.exit(f"no reported t50 for {[(r['task'], r['seed']) for r in missing]}")
    status, dirs_ = parse_status()
    stress = parse_stress()
    s1, s2 = parse_sens(SRC["sens1"]), parse_sens(SRC["sens2"])
    anchors, valid = parse_anchors_and_valid()

    out = {}
    out["fig1"] = fig1(plt, runs, t50, notes)
    out["fig2"], used_ctrl, xmax = fig2(plt, runs, t50, anchors, valid)
    out["fig3"], marked = fig3(plt, status, dirs_, stress)
    out["fig4"] = fig4(plt, s1, s2)

    rel = lambda p: p.resolve().relative_to(REPO).as_posix()  # noqa: E731
    lab = lambda s: SIG_SHORT[s]  # noqa: E731
    n_runs = {t: (sum(r["task"] == t and r["batch"] == 1 for r in runs),
                  sum(r["task"] == t and r["batch"] == 2 for r in runs)) for t in TASKS}
    split = [(t, s) for (t, s), c in stress.items() if "split" in c["A"] or "split" in c["B"]]
    non_conf_dir = [(t, s) for (t, s), st in status.items() if st == "not confirmed"]
    invalid_ctrl = [n for n, (_, _, ok) in valid.items() if not ok]
    L = ["# Paper figures report\n",
         "Generated by `python -m checkpoints_analysis.paper_figures`. Figures are drawn from "
         "existing reports and run files; no new analysis, definitions, signals or parameters.\n",
         f"Python {sys.version.split()[0]} (`{sys.executable}`). Output directory: `paper/figures/`. "
         "Each figure is saved as PNG (300 dpi) and PDF (fonts embedded as TrueType), sized for a "
         f"single column ({COL_W} in wide), base font 7 pt.\n",
         "Palette: batch 1 `#2a78d6` (blue) and batch 2 `#eb6834` (orange), slots 1-2 of the "
         "dataviz reference palette, which validate all-pairs for colour-vision deficiency; "
         "controls neutral gray `#8a8a8a` with line style (solid C1, dashed C2) as a second "
         "cue; the status matrix and sensitivity heatmap use one blue ramp, with hatching or "
         "printed values so no information is carried by colour alone.\n"]

    L.append("## Figure 1: behavioural jumps (`fig1_jumps`)\n")
    L.append("Files: " + ", ".join(f"`{rel(p)}`" for p in out["fig1"]) + "\n")
    L.append("- Content: main metric (fraction correct) vs training step for every main run, "
             "one panel per task (induction `heldout_acc`, ICL `fresh_map_acc`, grokking "
             "`val_acc`); dot = t50; dashed line = 0.5.")
    L.append("- Runs: " + "; ".join(f"{t} batch 1 n = {n_runs[t][0]}, batch 2 n = {n_runs[t][1]}"
                                    for t in TASKS) + ".")
    L.append("- Sources: `runs/*-<task>_main/metrics.csv` (curves); t50 from the per-run jump table "
             "of `logs/run_results.md` (batch 1) and table 3.1 of `logs/confirmation_results.md` "
             "(batch 2). Each reported t50 was checked against the stays-above rule on the plotted "
             "curve: " + ("all match." if not notes else "; ".join(notes)))
    L.append("- Omitted: grokking seed 5 (`_INCOMPLETE`, excluded in the pre-registration); "
             "training loss and other metrics; stress and control runs.\n")

    L.append("## Figure 2: attention entropy around the jump (`fig2_entropy`)\n")
    L.append("Files: " + ", ".join(f"`{rel(p)}`" for p in out["fig2"]) + "\n")
    L.append("- Content: mean attention entropy over all heads (nats), smoothed with the "
             "pre-registered centred 5-checkpoint rolling median, minus the run's reference "
             "median m (5-30% of t50); x = (step − t50)/t50. Blue = batch 1, orange = batch 2, "
             "gray = valid controls (C1 solid, C2 dashed), placed at the snapped batch-1 mean t50 "
             "anchor (" + ", ".join(f"{t} {anchors[t]}" for t in TASKS) + ").")
    L.append("- Sources: `signals.csv` of the main runs and of the valid controls listed in the "
             "control-validity table (section 2) of `logs/confirmation_results.md`; t50 as in "
             "figure 1; anchors from its provenance line. The curves are computed with "
             "`precursor_analysis.build_signals`, `rolling_median_centered` and `detect_onset` "
             "(for m only), unchanged and with defaults, i.e. the same quantity as the "
             "confirmation figures.")
    L.append(f"- Controls drawn: {len(used_ctrl)} (" + ", ".join(f"`{n}`" for n in used_ctrl) + ")."
             + (" Invalid controls omitted: " + ", ".join(invalid_ctrl) + "." if invalid_ctrl
                else " No control was invalid."))
    L.append("- Omitted: the x-axis is cut at +1 (step = 2 × t50); later checkpoints exist up to "
             + ", ".join(f"{t} {xmax[t]:.2f}" for t in TASKS)
             + " in normalized units and are not shown. Onset markers and the ±3σ band are not "
             "drawn. Induction has only C2 controls (no natural no-jump control was pre-registered "
             "for induction).\n")

    L.append("## Figure 3: signal × task status matrix (`fig3_matrix`)\n")
    L.append("Files: " + ", ".join(f"`{rel(p)}`" for p in out["fig3"]) + "\n")
    L.append("- Content: one cell per signal × task. Fill = final status from the specificity "
             "table: light gray = not confirmed, hatched light blue = confirmed but non-specific, "
             "dark blue = confirmed and specific. Symbol = precursor direction (+ / −), shown only "
             "for confirmed cells, where both batches have the same direction; “·” = not "
             "confirmed (no single precursor direction). Black corner triangle and “S≠” = the S3/S4 "
             "stress experiment for that task disagrees with the main config; “S≠” alone means "
             "different under both readings A and B, “S≠(A)” / “S≠(B)” under one reading only, "
             "“dir” = direction differs.")
    L.append("- Sources: section 6 (final status) and section 4 (B1/B2 direction) of "
             "`logs/confirmation_results.md`; section 5 (“Status vs main (A)/(B)”, “Direction vs "
             "main”) of `logs/stress_results.md`.")
    L.append("- Marked cells: " + ("; ".join(f"{t} × {lab(s)} ({', '.join(w)})" for t, s, w in marked)
                                   or "none") + ".")
    L.append("- Omitted: the stress comparison's “main split across batches” cells are not marked "
             "(the stress report gives them no same/different status): "
             + ", ".join(f"{t} × {lab(s)}" for t, s in split) + ". Stress specificity is not "
             "assessed, so the marks compare precursor status only. Direction for the "
             f"{len(non_conf_dir)} not-confirmed cells, per-batch counts and normalized leads "
             "are not shown (they are in the source tables). The stress comparison is against "
             "“precursor in both batches” (confirmed), not against the specificity status.\n")

    L.append("## Figure 4: sensitivity of verdicts to the S1 grid (`fig4_sensitivity`)\n")
    L.append("Files: " + ", ".join(f"`{rel(p)}`" for p in out["fig4"]) + "\n")
    L.append("- Content: for each signal × task, the number of the 9 one-at-a-time S1 variants in "
             "which the per-task precursor verdict differs from the default, for batch 1 (left) "
             "and batch 2 (right). Count printed in each cell; small dot = precursor under the "
             "default settings.")
    L.append("- Sources: the “Number of variants (of 9) in which each verdict differs from default” "
             "tables of `logs/sensitivity_results.md` (batch 1) and `logs/sensitivity_batch2.md` "
             "(batch 2).")
    L.append("- Totals: batch 1 " + str(sum(v[0] > 0 for v in s1.values())) + " of 18 cells change "
             "in at least one variant, batch 2 " + str(sum(v[0] > 0 for v in s2.values())) + " of 18.")
    L.append("- Omitted: which variants cause each change, the direction of the change, the "
             "cross-task candidate table and the drift diagnostic (all in the source reports). "
             "The S1 grid was not run on stress or control runs, so they are not shown.\n")

    L.append("## General\n")
    L.append("- Signal names are shortened in figures 3 and 4: " + "; ".join(
        f"{SIG_SHORT[s]} = `{pa.sig_label(s)}`" for s in pa.SIGNALS) + ". “L” = final layer "
        "(resid2 for induction and ICL, resid1 for main-config grokking).")
    L.append("- The positive control `attn_max_pattern` is not shown in any figure.")
    L.append("- Captions are not written here; the content lines above are descriptions for "
             "drafting them.")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(REPORT.resolve())


if __name__ == "__main__":
    main()
