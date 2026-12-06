"""Export the same wrist-recording results shown in the local demonstration."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PPG_COLOR = "#2563EB"
MOTION_COLOR = "#0284C7"
WARNING_COLOR = "#BA5427"
TEXT_COLOR = "#173047"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": TEXT_COLOR, "text.color": TEXT_COLOR,
    "axes.edgecolor": "#BBC7D1", "xtick.color": TEXT_COLOR, "ytick.color": TEXT_COLOR,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white",
})


def save_figure(fig, output, stem):
    fig.savefig(Path(output) / f"{stem}.png", dpi=120)
    fig.savefig(Path(output) / f"{stem}.pdf")
    plt.close(fig)


def plot_case(case, output, motion=True, reveal=True):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.08, 0.93, "Can we trust this wrist heart rate?", fontsize=29, weight="bold")
    fig.text(0.08, 0.875,
             f"Held-out participant {case['subject']}  |  {case['start_s']:g}-{case['start_s'] + 8:g} s  |  Fold {case['fold']}",
             fontsize=15)
    fields = [
        ("Wrist reading", f"{case['ppg_hr_bpm']:.2f} bpm"),
        ("NN reliability", f"{case['nn_reliability']:.3f}"),
        ("Combined risk", f"{case['fuzzy_risk']:.3f}" if motion else "Hidden"),
        ("ECG reference", f"{case['reference_hr_bpm']:.2f} bpm" if reveal else "Hidden"),
    ]
    for x, (label, value) in zip((0.08, 0.31, 0.54, 0.77), fields):
        fig.text(x, 0.80, label, fontsize=15, color="#586C7C")
        fig.text(x, 0.735, value, fontsize=27, weight="bold")
    warn = case["fuzzy_warn"] if motion else case["nn_warn"]
    decision = "WARN" if warn else "ALLOW"
    method = "NN + motion" if motion else "NN only"
    status = f"{method}: {decision}"
    if reveal:
        status += f"    |    Absolute error: {case['absolute_error_bpm']:.2f} bpm"
    if motion:
        status += f"    |    Motion overlap: {case['motion_overlap']:.3f}"
    fig.text(0.08, 0.66, status, fontsize=19,
             color=WARNING_COLOR if warn else MOTION_COLOR, weight="bold")
    axes = fig.subplots(2, 1)
    fig.subplots_adjust(left=0.10, right=0.94, bottom=0.14, top=0.58, hspace=0.55)
    axes[0].plot(np.arange(len(case["ppg"])) / 64, case["ppg"], color=PPG_COLOR, linewidth=1.4)
    axes[0].set_ylabel("PPG (a.u.)")
    axes[0].set_xlim(0, 8)
    axes[0].set_xticklabels([])
    if motion:
        axes[1].plot(np.arange(len(case["acc_dynamic"])) / 32, case["acc_dynamic"],
                     color=MOTION_COLOR, linewidth=1.4)
        axes[1].set_ylabel("Dynamic ACC (g)")
        axes[1].set_xlim(0, 8)
        axes[1].set_xlabel("Time within the 8-second window (s)")
        axes[1].set_ylim(bottom=0)
    else:
        axes[1].set_axis_off()
        axes[1].text(0.5, 0.5, "Enable the motion reference to compare the decision",
                     ha="center", va="center", transform=axes[1].transAxes, fontsize=19)
    fig.text(0.08, 0.045, "PPG-DaLiA  |  Held-out test window  |  Warning threshold 0.5  |  Accuracy tolerance 10 bpm",
             fontsize=13, color="#586C7C")
    save_figure(fig, output, "window_result")


def plot_summary(summary, output):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.07, 0.91, "Movement information adds useful warnings", fontsize=29, weight="bold")
    fig.text(0.07, 0.85, f"{summary['subjects']} held-out participants  |  {summary['windows']:,} test windows  |  Five-fold evaluation",
             fontsize=17)
    columns = (0.07, 0.46, 0.62, 0.77, 0.92)
    headers = ("Method", "Error detection", "False warnings", "Retained", "Retained MAE")
    for x, text in zip(columns, headers):
        fig.text(x, 0.71, text, ha="left" if x == columns[0] else "center", fontsize=17, color="#586C7C")
    for y, row in zip((0.61, 0.49, 0.37), summary["policies"]):
        values = (row["label"], f"{row['bad_detection_rate']:.2%}", f"{row['false_warning_rate']:.2%}",
                  f"{row['coverage']:.2%}", f"{row['mae_accepted_bpm']:.2f} bpm")
        for x, text in zip(columns, values):
            fig.text(x, y, text, ha="left" if x == columns[0] else "center", fontsize=21,
                     color=MOTION_COLOR if row["id"] == "nn_plus_fuzzy" else TEXT_COLOR,
                     weight="bold" if row["id"] == "nn_plus_fuzzy" else "normal")
    fig.text(0.07, 0.23, f"Adding motion flags {summary['additional_bad']:,} more large-error windows",
             fontsize=23, weight="bold", color=MOTION_COLOR)
    fig.text(0.07, 0.17, f"and adds {summary['additional_false']:,} false warnings.", fontsize=23, color=WARNING_COLOR)
    fig.text(0.07, 0.07,
             "Large error >10 bpm. Detection and false-warning rates use different denominators.\n"
             "Pooled test windows; descriptive results. MAE is measured on retained readings.",
             fontsize=13, color="#586C7C", linespacing=1.6)
    save_figure(fig, output, "overall_comparison")
