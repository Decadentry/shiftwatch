"""Figures for the README and technical note, drawn only from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 11})

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "docs" / "figures"
COLORS = {"muks": "#4C72B0", "mmd": "#DD8452", "c2st": "#55A868"}
LABEL = {("muks", "inputs+output"): "MUKS (inputs+output)", ("mmd", "inputs+output"): "MMD",
         ("c2st", "inputs+output"): "C2ST", ("muks", "output"): "MUKS (output only)",
         ("muks", "softmax"): "MUKS (softmax)", ("mmd", "embedding"): "MMD (embedding)",
         ("c2st", "embedding"): "C2ST (embedding)"}


def grid(path: Path, scenarios: list[str], out: Path, ncols: int = 3, title: str = "") -> None:
    d = json.loads(path.read_text())
    rows = [r for r in d["rows"] if r.get("feasible")]
    n = len(scenarios)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.6 * nrows), sharey=True, squeeze=False)
    for ax, sc in zip(axes.flat, scenarios, strict=False):
        for key in dict.fromkeys((r["method"], r["features"]) for r in rows):
            pts = sorted((r for r in rows if r["scenario"] == sc and (r["method"], r["features"]) == key),
                         key=lambda r: r["n"])
            if not pts:
                continue
            ls = "--" if key[1] == "output" else "-"
            ax.errorbar([p["n"] for p in pts], [p["rate"] for p in pts],
                        yerr=[[p["rate"] - p["ci_low"] for p in pts], [p["ci_high"] - p["rate"] for p in pts]],
                        color=COLORS[key[0]], ls=ls, marker="o", ms=3, lw=1.2, capsize=2, label=LABEL[key])
        ax.axhline(0.05, color="grey", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(d["sizes"])
        ax.set_xticklabels([str(v) for v in d["sizes"]])
        ax.minorticks_off()
        ax.set_xlim(d["sizes"][0] * 0.8, d["sizes"][-1] * 1.25)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(sc, fontsize=12)
        ax.tick_params(labelsize=10)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("detection rate", fontsize=11)
    for ax in axes[-1, :]:
        ax.set_xlabel("sample size per side", fontsize=11)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=11, frameon=False)
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97 if title else 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def panel(path: Path, out: Path) -> None:
    """Small single-panel C2ST figure (used for the social-preview image)."""
    d = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for sc, col in (("no shift", "#94A3B8"), ("brightness -0.05", "#5EEAD4"), ("noise SD 0.03", "#FBBF24"),
                    ("blur sigma 0.5", "#F472B6")):
        pts = sorted((r for r in d["rows"] if r["scenario"] == sc and r["method"] == "c2st" and r.get("feasible")),
                     key=lambda r: r["n"])
        ax.plot([p["n"] for p in pts], [p["rate"] for p in pts], marker="o", ms=4, lw=2, color=col, label=sc)
    ax.set_xscale("log")
    ax.set_xticks(d["sizes"])
    ax.set_xticklabels([str(v) for v in d["sizes"]])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("images per sample")
    ax.set_ylabel("detection rate (C2ST)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    nh = json.loads((RES / "nhanes_power.json").read_text())
    grid(RES / "nhanes_power.json", list(dict.fromkeys(r["scenario"] for r in nh["rows"])),
         FIG / "nhanes_power.png", ncols=5,
         title="NHANES 2011-2014: simulated population shifts (dotted line: alpha = 0.05)")
    rt = json.loads((RES / "retina_power.json").read_text())
    grid(RES / "retina_power.json", list(dict.fromkeys(r["scenario"] for r in rt["rows"])),
         FIG / "retina_power.png", ncols=5,
         title="RetinaMNIST: simulated acquisition and prevalence shifts")
    panel(RES / "retina_power.json", FIG / "preview_panel.png")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
