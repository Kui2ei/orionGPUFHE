import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(row, key):
    value = row.get(key, "")
    return float(value) if value not in {"", None} else None


def to_int(row, key):
    value = row.get(key, "")
    return int(value) if value not in {"", None} else None


def select_rows(rows):
    selected = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        if row.get("auto_load_keys") != "1":
            continue
        if row.get("log_bs_slots") != "13":
            continue
        if row.get("level_budget_left") != "5" or row.get("level_budget_right") != "5":
            continue
        if row.get("encode_bs_fft") != "1":
            continue
        if row.get("rot_list_limit") != "30":
            continue
        if row.get("source_csv") != "memory_sweep_summary_20260427_161938.csv":
            continue
        selected.append(row)
    return sorted(selected, key=lambda r: (to_int(r, "logN"), to_int(r, "dnum")))


def build_plot_rows(rows):
    out = []
    for row in rows:
        total = to_float(row, "ctx_total_known_cuda_mb")
        rot = to_float(row, "ctx_rotation_keys_cuda_mb")
        enc = to_float(row, "ctx_encode_cache_cuda_mb")
        other = total - rot - enc
        out.append({
            "logN": to_int(row, "logN"),
            "dnum": to_int(row, "dnum"),
            "rot_key_count": to_int(row, "rot_key_count"),
            "ctx_total_known_cuda_mb": total,
            "ctx_rotation_keys_cuda_mb": rot,
            "ctx_encode_cache_cuda_mb": enc,
            "ctx_other_cuda_mb": other,
            "rot_share_pct": 100.0 * rot / total if total else 0.0,
            "source_csv": row["source_csv"],
        })
    return out


def write_csv(path, rows):
    fieldnames = [
        "logN",
        "dnum",
        "rot_key_count",
        "ctx_total_known_cuda_mb",
        "ctx_rotation_keys_cuda_mb",
        "ctx_encode_cache_cuda_mb",
        "ctx_other_cuda_mb",
        "rot_share_pct",
        "source_csv",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_plot(rows, output_png):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax0, ax1 = axes

    x = list(range(len(rows)))
    labels = [f"logN={r['logN']}\ndnum={r['dnum']}" for r in rows]
    rot = [r["ctx_rotation_keys_cuda_mb"] for r in rows]
    enc = [r["ctx_encode_cache_cuda_mb"] for r in rows]
    other = [r["ctx_other_cuda_mb"] for r in rows]

    ax0.bar(x, rot, color="#C44900", label="rotation_keys")
    ax0.bar(x, enc, bottom=rot, color="#2D6A4F", label="encode_cache")
    ax0.bar(x, other, bottom=[r + e for r, e in zip(rot, enc)], color="#6C757D", label="other_cuda")
    ax0.set_title("CUDA Memory Breakdown")
    ax0.set_ylabel("CUDA memory (MB)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.legend(loc="upper left")
    ax0.grid(axis="y", alpha=0.25)

    ymax = max(r + e + o for r, e, o in zip(rot, enc, other))
    ax0.set_ylim(0, ymax * 1.12)
    for idx, row in enumerate(rows):
        total = row["ctx_total_known_cuda_mb"]
        ax0.text(
            idx,
            total + ymax * 0.015,
            f"rot {row['rot_share_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#7A2E00",
            fontweight="bold",
        )

    # Heatmap-style panel for the rotation share itself.
    logN_values = sorted({row["logN"] for row in rows})
    dnum_values = sorted({row["dnum"] for row in rows})
    grid = [[0.0 for _ in dnum_values] for _ in logN_values]
    for row in rows:
        i = logN_values.index(row["logN"])
        j = dnum_values.index(row["dnum"])
        grid[i][j] = row["rot_share_pct"]

    im = ax1.imshow(grid, cmap="YlOrRd", vmin=35, vmax=85)
    ax1.set_title("rotation_keys Share of Known CUDA Memory")
    ax1.set_xticks(range(len(dnum_values)))
    ax1.set_xticklabels([f"dnum={v}" for v in dnum_values])
    ax1.set_yticks(range(len(logN_values)))
    ax1.set_yticklabels([f"logN={v}" for v in logN_values])
    for i, logN in enumerate(logN_values):
        for j, dnum in enumerate(dnum_values):
            ax1.text(j, i, f"{grid[i][j]:.1f}%", ha="center", va="center", color="black", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("rotation_keys share (%)")

    fig.suptitle(
        "AESPA load_fhe_context: rotation_keys dominate under AUTO_LOAD_KEYS=1\n"
        "Fixed: log_bs_slots=13, levelBudget=(5,5), encode_bs_fft=1, rot_list_limit=30",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    rows = read_rows(Path(args.input))
    plot_rows = build_plot_rows(select_rows(rows))
    write_csv(Path(args.output_csv), plot_rows)
    make_plot(plot_rows, Path(args.output_png))


if __name__ == "__main__":
    main()
