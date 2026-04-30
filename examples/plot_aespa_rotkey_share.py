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


def select_rot_sweep(rows):
    selected = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        if row.get("auto_load_keys") != "1":
            continue
        if row.get("logN") != "16":
            continue
        if row.get("dnum") != "1":
            continue
        if row.get("log_bs_slots") != "15":
            continue
        if row.get("level_budget_left") != "5" or row.get("level_budget_right") != "5":
            continue
        if row.get("encode_bs_fft") != "1":
            continue
        if row.get("source_csv") not in {
            "memory_sweep_summary_20260427_113732.csv",
            "memory_sweep_summary_20260427_114146.csv",
            "memory_sweep_summary_20260427_115558.csv",
        }:
            continue
        selected.append(row)

    # Dedupe repeated rot_list_limit entries and prefer the latest source.
    latest_rank = {
        "memory_sweep_summary_20260427_113732.csv": 1,
        "memory_sweep_summary_20260427_114146.csv": 2,
        "memory_sweep_summary_20260427_115558.csv": 3,
    }
    best = {}
    for row in selected:
        rot_limit = to_int(row, "rot_list_limit")
        if rot_limit not in best or latest_rank[row["source_csv"]] >= latest_rank[best[rot_limit]["source_csv"]]:
            best[rot_limit] = row
    return [best[k] for k in sorted(best)]


def build_plot_rows(rows):
    plot_rows = []
    for row in rows:
        total = to_float(row, "ctx_total_known_cuda_mb")
        encode_cache = to_float(row, "ctx_encode_cache_cuda_mb")
        rot_cuda = to_float(row, "ctx_rotation_keys_cuda_mb")
        rot_key_count = to_int(row, "rot_key_count")
        other_cuda = total - encode_cache - rot_cuda
        rot_share_pct = 100.0 * rot_cuda / total if total else 0.0
        plot_rows.append({
            "rot_list_limit": to_int(row, "rot_list_limit"),
            "rot_key_count": rot_key_count,
            "ctx_total_known_cuda_mb": total,
            "ctx_rotation_keys_cuda_mb": rot_cuda,
            "ctx_encode_cache_cuda_mb": encode_cache,
            "ctx_other_cuda_mb": other_cuda,
            "rot_share_pct": rot_share_pct,
            "source_csv": row["source_csv"],
        })
    return plot_rows


def write_plot_data(path, rows):
    fieldnames = [
        "rot_list_limit",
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
    xlabels = [f"{r['rot_list_limit']}\n({r['rot_key_count']} keys)" for r in rows]
    x = range(len(rows))
    rot = [r["ctx_rotation_keys_cuda_mb"] for r in rows]
    enc = [r["ctx_encode_cache_cuda_mb"] for r in rows]
    other = [r["ctx_other_cuda_mb"] for r in rows]
    share = [r["rot_share_pct"] for r in rows]

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.bar(x, rot, color="#C44900", label="rotation_keys")
    ax.bar(x, enc, bottom=rot, color="#2D6A4F", label="encode_cache")
    ax.bar(x, other, bottom=[r + e for r, e in zip(rot, enc)], color="#6C757D", label="other_cuda")

    ax.set_title("AESPA load_fhe_context CUDA Memory Breakdown\nAUTO_LOAD_KEYS=1, logN=16, dnum=1, log_bs_slots=15, levelBudget=(5,5)")
    ax.set_ylabel("CUDA memory (MB)")
    ax.set_xlabel("rot_list_limit (loaded rot key count)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(xlabels)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    ymax = max(r + e + o for r, e, o in zip(rot, enc, other))
    ax.set_ylim(0, ymax * 1.12)

    for idx, row in enumerate(rows):
        total = row["ctx_total_known_cuda_mb"]
        ax.text(
            idx,
            total + ymax * 0.015,
            f"rot {row['rot_share_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#7A2E00",
            fontweight="bold",
        )
        ax.text(
            idx,
            row["ctx_rotation_keys_cuda_mb"] / 2.0,
            f"{row['ctx_rotation_keys_cuda_mb']:.0f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )
        ax.text(
            idx,
            row["ctx_rotation_keys_cuda_mb"] + row["ctx_encode_cache_cuda_mb"] / 2.0,
            f"{row['ctx_encode_cache_cuda_mb']:.0f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    rows = read_rows(Path(args.input))
    plot_rows = build_plot_rows(select_rot_sweep(rows))
    write_plot_data(Path(args.output_csv), plot_rows)
    make_plot(plot_rows, Path(args.output_png))


if __name__ == "__main__":
    main()
