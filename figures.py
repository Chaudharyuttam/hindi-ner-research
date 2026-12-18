"""Report figures, drawn only from results files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPES = ("PER", "ORG", "LOC")
STYLE = [("#0B5CAD", "o", "-"), ("#B45309", "s", "--"), ("#4B5563", "^", ":"), ("#7C3AED", "D", "-."), ("#0F766E", "v", "-")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titlesize": 9, "legend.frameon": False, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def training_curves(runs, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
    for i, (name, r) in enumerate(runs.items()):
        color, marker, dash = STYLE[i % len(STYLE)]
        for ax, key, size in ((a, "loss", 0), (b, "eval_loss", 4)):
            pts = [(h["step"], h[key]) for h in r["history"] if key in h]
            ax.plot(*zip(*pts), color=color, ls=dash, marker=marker, ms=size, lw=1.4, label=name)
    a.set(title="Training loss", xlabel="Optimiser step", ylabel="Loss on answer tokens")
    b.set(title="Validation loss", xlabel="Optimiser step")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    _save(fig, path)


def f1_with_ci(ci, path):
    """Dot and 95% interval per entity type, baseline against fine-tuned."""
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for k, (system, label) in enumerate((("baseline", "Pretrained, prompted"), ("finetuned", "Fine-tuned"))):
        color, marker, _ = STYLE[1 - k]
        for i, kind in enumerate(("overall", *TYPES)):
            s = ci["systems"][system][kind]
            y = i + (k - 0.5) * 0.28
            ax.plot(s["ci95"], [y, y], color=color, lw=1.6)
            ax.plot(s["f1"], y, marker=marker, color=color, ms=6, ls="", label=label if i == 0 else None)
    ax.set_yticks(range(4), ["Overall", "Person", "Organisation", "Location"])
    ax.invert_yaxis()
    ax.set(xlim=(-0.02, 1.02), xlabel="Entity F1 on test (95% bootstrap interval)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    _save(fig, path)


def type_distribution(stats, path):
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    for k, (split, hatch) in enumerate((("train", ""), ("validation", "///"), ("test", "..."))):
        share = stats[split]["entity_share_by_type"]
        ax.bar([i + (k - 1) * 0.26 for i in range(3)], [100 * share.get(t, 0) for t in TYPES], 0.24, label=split,
               color=["#0B5CAD", "#9DC3E6", "#F3B562"][k], hatch=hatch, edgecolor="#374151", lw=0.6)
    ax.set_xticks(range(3), ["Person", "Organisation", "Location"])
    ax.set_ylabel("Share of entities (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    _save(fig, path)
