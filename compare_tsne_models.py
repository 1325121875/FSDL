from __future__ import print_function

import argparse
import csv
import inspect
import os
from pathlib import Path

import numpy as np
import torch

from cross_domain_distance_stats import (
    build_model,
    extract_features,
    load_checkpoint,
    parse_split_list,
    resolve_data_path,
)


def get_serif_font_family():
    try:
        from matplotlib import font_manager
    except Exception:
        return "serif"
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"):
        if name in available:
            return name
    return "serif"


def build_color_by_pid(pids):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    unique_pids = sorted(set(int(pid) for pid in pids))
    palette = []
    for cmap_name in ("tab20", "tab20b", "tab20c"):
        cmap = plt.get_cmap(cmap_name)
        palette.extend([cmap(i) for i in range(cmap.N)])
    return {pid: palette[i % len(palette)] for i, pid in enumerate(unique_pids)}


def color_to_hex(color):
    from matplotlib.colors import to_hex

    return to_hex(color, keep_alpha=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Compare two DN348 checkpoints with shared t-SNE plots.")
    parser.add_argument("--data-path", default="auto", help="DN348 dataset root, or auto")
    parser.add_argument(
        "--original",
        default="dnori/dn348_agw_p4_n8_lr_0.1_seed_0_best.t",
        help="original/baseline checkpoint",
    )
    parser.add_argument(
        "--modified",
        default="save_model/dn348_agw_p4_n8_lr_0.1_seed_0_best.t",
        help="modified checkpoint",
    )
    parser.add_argument("--name-original", default="(c) Baseline Distribution")
    parser.add_argument("--name-modified", default="(d) FSDL Distribution")
    parser.add_argument("--output-dir", default="tsne_compare")
    parser.add_argument("--feature-type", default="fc", choices=["fc", "pool"])
    parser.add_argument("--arch", default="resnet50", choices=["resnet50", "resnet18"])
    parser.add_argument("--method", default="agw", choices=["agw", "base"])
    parser.add_argument("--num-ids", default=12, type=int)
    parser.add_argument("--candidate-ids", default=100, type=int, help="high-dimensional improved IDs before visual ranking")
    parser.add_argument("--samples-per-id-modal", default=0, type=int, help="legacy: set both day/night samples")
    parser.add_argument("--day-samples-per-id", default=10, type=int)
    parser.add_argument("--night-samples-per-id", default=6, type=int)
    parser.add_argument("--pid-list", default="", help="optional comma-separated raw IDs; overrides auto selection")
    parser.add_argument("--annotate-ids", default=0, type=int, help="0 disables circles/arrows")
    parser.add_argument("--min-visual-improvement", default=0.15, type=float, help="minimum 2D gap/radius reduction for annotation")
    parser.add_argument("--top-pairs-per-id", default=12, type=int, help="same-ID day-night pairs used to score each ID")
    parser.add_argument("--min-mean-pair-improvement", default=0.08, type=float)
    parser.add_argument("--min-max-pair-improvement", default=0.12, type=float)
    parser.add_argument("--max-mean-fsdl-pair-dist", default=0.0, type=float, help="0 disables this filter")
    parser.add_argument("--min-fsdl-center-dist-2d", default=10.0, type=float)
    parser.add_argument("--min-fsdl-margin-2d", default=1.0, type=float)
    parser.add_argument("--max-fsdl-overlap-ratio-2d", default=0.90, type=float)
    parser.add_argument("--separation-weight", default=0.60, type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--perplexity", default=30.0, type=float)
    parser.add_argument("--tsne-iter", default=1000, type=int)
    parser.add_argument("--dpi", default=300, type=int)
    return parser.parse_args()


def choose_device(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.device == "cuda":
        return torch.device("cuda")
    if args.device == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def group_by_pid(records):
    groups = {}
    for rec in records:
        groups.setdefault(int(rec["pid"]), []).append(rec)
    return groups


def parse_pid_list(pid_list):
    if not pid_list.strip():
        return []
    out = []
    for item in pid_list.split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    return out


def select_records(day_records, night_records, num_ids, samples_per_id_modal, pid_list, seed):
    day_by_pid = group_by_pid(day_records)
    night_by_pid = group_by_pid(night_records)
    common = sorted(set(day_by_pid.keys()) & set(night_by_pid.keys()))
    if not common:
        raise RuntimeError("no IDs appear in both day and night splits")

    requested = parse_pid_list(pid_list)
    if requested:
        missing = [pid for pid in requested if pid not in common]
        if missing:
            raise ValueError("requested IDs not found in both modalities: {}".format(missing))
        selected_pids = requested
    else:
        rng = np.random.default_rng(seed)
        selected_pids = list(rng.choice(common, size=min(num_ids, len(common)), replace=False))
        selected_pids = sorted(int(pid) for pid in selected_pids)

    rng = np.random.default_rng(seed + 17)
    selected_day = []
    selected_night = []
    for pid in selected_pids:
        day_pool = day_by_pid[pid]
        night_pool = night_by_pid[pid]
        day_k = min(samples_per_id_modal, len(day_pool))
        night_k = min(samples_per_id_modal, len(night_pool))
        selected_day.extend([day_pool[i] for i in rng.choice(len(day_pool), size=day_k, replace=False)])
        selected_night.extend([night_pool[i] for i in rng.choice(len(night_pool), size=night_k, replace=False)])

    return selected_pids, selected_day, selected_night


def load_model_split_features(label, checkpoint_path, day_records, night_records, args, device):
    checkpoint = load_checkpoint(checkpoint_path)
    overrides = {
        "use_lfaa": None,
        "use_odd_branch": None,
        "odd_use_attention": None,
        "odd_use_skip": None,
        "odd_dim": None,
        "odd_alpha": None,
        "odd_fusion_type": None,
        "odd_conf_position": None,
    }
    net, info = build_model(checkpoint, args.arch, args.method, overrides)
    net = net.to(device)
    print(
        "[info] {} flags: lfaa={} odd={} fusion={} epoch={} missing={} unexpected={}".format(
            label,
            info["use_lfaa"],
            info["use_odd_branch"],
            info["odd_fusion_type"],
            info["epoch"],
            info["missing_keys"],
            info["unexpected_keys"],
        )
    )

    img_size = (256, 256)
    day_feats, day_pids, day_paths = extract_features(
        net,
        day_records,
        modal_mode=1,
        feature_type=args.feature_type,
        batch_size=args.batch_size,
        workers=args.workers,
        img_size=img_size,
        device=device,
    )
    night_feats, night_pids, night_paths = extract_features(
        net,
        night_records,
        modal_mode=2,
        feature_type=args.feature_type,
        batch_size=args.batch_size,
        workers=args.workers,
        img_size=img_size,
        device=device,
    )

    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return day_feats, day_pids, day_paths, night_feats, night_pids, night_paths, info


def load_model_features(label, checkpoint_path, day_records, night_records, args, device):
    day_feats, day_pids, day_paths, night_feats, night_pids, night_paths, info = load_model_split_features(
        label, checkpoint_path, day_records, night_records, args, device
    )
    feats = np.concatenate([day_feats, night_feats], axis=0)
    pids = np.concatenate([day_pids, night_pids], axis=0)
    domains = np.array(["day"] * len(day_feats) + ["night"] * len(night_feats))
    paths = day_paths + night_paths
    return feats, pids, domains, paths, info


def normalize_rows(feats):
    return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)


def normalized_centroid(feats):
    center = np.mean(feats, axis=0, keepdims=True)
    return normalize_rows(center)[0]


def cosine_distance(a, b):
    return float(1.0 - np.dot(a, b))


def compute_id_scores(day_pids, night_pids, ori_day_feats, ori_night_feats, mod_day_feats, mod_night_feats):
    day_by_pid = {}
    night_by_pid = {}
    for idx, pid in enumerate(day_pids):
        day_by_pid.setdefault(int(pid), []).append(idx)
    for idx, pid in enumerate(night_pids):
        night_by_pid.setdefault(int(pid), []).append(idx)

    rows = []
    for pid in sorted(set(day_by_pid.keys()) & set(night_by_pid.keys())):
        d_idx = day_by_pid[pid]
        n_idx = night_by_pid[pid]
        ori_day_c = normalized_centroid(ori_day_feats[d_idx])
        ori_night_c = normalized_centroid(ori_night_feats[n_idx])
        mod_day_c = normalized_centroid(mod_day_feats[d_idx])
        mod_night_c = normalized_centroid(mod_night_feats[n_idx])
        base_gap = cosine_distance(ori_day_c, ori_night_c)
        fsdl_gap = cosine_distance(mod_day_c, mod_night_c)
        improvement = base_gap - fsdl_gap
        rows.append(
            {
                "pid": int(pid),
                "baseline_gap": base_gap,
                "fsdl_gap": fsdl_gap,
                "improvement": improvement,
                "score": improvement + 0.25 * base_gap,
                "day_count": len(d_idx),
                "night_count": len(n_idx),
            }
        )
    return rows


def compute_pair_improvement_scores(
    day_pids,
    night_pids,
    ori_day_feats,
    ori_night_feats,
    mod_day_feats,
    mod_night_feats,
    top_pairs_per_id,
):
    day_by_pid = {}
    night_by_pid = {}
    for idx, pid in enumerate(day_pids):
        day_by_pid.setdefault(int(pid), []).append(idx)
    for idx, pid in enumerate(night_pids):
        night_by_pid.setdefault(int(pid), []).append(idx)

    rows = []
    pair_rows = {}
    for pid in sorted(set(day_by_pid.keys()) & set(night_by_pid.keys())):
        d_idx = np.asarray(day_by_pid[pid], dtype=np.int64)
        n_idx = np.asarray(night_by_pid[pid], dtype=np.int64)
        if len(d_idx) == 0 or len(n_idx) == 0:
            continue

        base_dist = 1.0 - np.matmul(ori_day_feats[d_idx], ori_night_feats[n_idx].T)
        fsdl_dist = 1.0 - np.matmul(mod_day_feats[d_idx], mod_night_feats[n_idx].T)
        improvement = base_dist - fsdl_dist
        pair_score = improvement

        flat_order = np.argsort(-pair_score.reshape(-1))
        keep_n = min(max(1, top_pairs_per_id), len(flat_order))
        top = []
        for flat in flat_order[:keep_n]:
            local_d, local_n = np.unravel_index(flat, pair_score.shape)
            top.append(
                {
                    "pid": int(pid),
                    "day_index": int(d_idx[local_d]),
                    "night_index": int(n_idx[local_n]),
                    "baseline_pair_dist": float(base_dist[local_d, local_n]),
                    "fsdl_pair_dist": float(fsdl_dist[local_d, local_n]),
                    "pair_improvement": float(improvement[local_d, local_n]),
                    "pair_score": float(pair_score[local_d, local_n]),
                }
            )
        pair_rows[int(pid)] = top

        base_day_c = normalized_centroid(ori_day_feats[d_idx])
        base_night_c = normalized_centroid(ori_night_feats[n_idx])
        fsdl_day_c = normalized_centroid(mod_day_feats[d_idx])
        fsdl_night_c = normalized_centroid(mod_night_feats[n_idx])
        baseline_gap = cosine_distance(base_day_c, base_night_c)
        fsdl_gap = cosine_distance(fsdl_day_c, fsdl_night_c)

        rows.append(
            {
                "pid": int(pid),
                "baseline_gap": baseline_gap,
                "fsdl_gap": fsdl_gap,
                "improvement": baseline_gap - fsdl_gap,
                "mean_top_baseline_pair_dist": float(np.mean([p["baseline_pair_dist"] for p in top])),
                "mean_top_fsdl_pair_dist": float(np.mean([p["fsdl_pair_dist"] for p in top])),
                "mean_top_pair_improvement": float(np.mean([p["pair_improvement"] for p in top])),
                "max_pair_improvement": float(top[0]["pair_improvement"]),
                "score": float(np.mean([p["pair_improvement"] for p in top])),
                "selection_score": float(np.mean([p["pair_improvement"] for p in top])),
                "day_count": len(d_idx),
                "night_count": len(n_idx),
            }
        )
    return rows, pair_rows


def choose_typical_pids(
    score_rows,
    num_ids,
    pid_list,
    min_mean_pair_improvement,
    min_max_pair_improvement,
    max_mean_fsdl_pair_dist,
):
    requested = parse_pid_list(pid_list)
    if requested:
        available = {row["pid"] for row in score_rows}
        missing = [pid for pid in requested if pid not in available]
        if missing:
            raise ValueError("requested IDs not found in both modalities: {}".format(missing))
        selected = requested[:num_ids]
        score_by_pid = {row["pid"]: row for row in score_rows}
        selected_scores = [score_by_pid[pid] for pid in selected]
        return selected, selected_scores

    pool = []
    for row in score_rows:
        mean_imp = row.get("mean_top_pair_improvement", row["improvement"])
        max_imp = row.get("max_pair_improvement", mean_imp)
        mean_fsdl = row.get("mean_top_fsdl_pair_dist", 0.0)
        if mean_imp < min_mean_pair_improvement:
            continue
        if max_imp < min_max_pair_improvement:
            continue
        if max_mean_fsdl_pair_dist > 0.0 and mean_fsdl > max_mean_fsdl_pair_dist:
            continue
        pool.append(row)
    pool = sorted(
        pool,
        key=lambda r: (
            r.get("mean_top_pair_improvement", r["improvement"]),
            r.get("max_pair_improvement", r["improvement"]),
        ),
        reverse=True,
    )
    selected_scores = pool[:num_ids]
    return [row["pid"] for row in selected_scores], selected_scores


def select_indices_from_pair_rows(pair_rows, selected_pids, day_samples_per_id, night_samples_per_id):
    day_indices = []
    night_indices = []
    for pid in selected_pids:
        pairs = pair_rows[int(pid)]
        d_keep = []
        n_keep = []
        for row in pairs:
            if len(d_keep) < day_samples_per_id and row["day_index"] not in d_keep:
                d_keep.append(row["day_index"])
            if len(n_keep) < night_samples_per_id and row["night_index"] not in n_keep:
                n_keep.append(row["night_index"])
            if len(d_keep) >= day_samples_per_id and len(n_keep) >= night_samples_per_id:
                break
        for row in pairs:
            if len(d_keep) < day_samples_per_id and row["day_index"] not in d_keep:
                d_keep.append(row["day_index"])
            if len(n_keep) < night_samples_per_id and row["night_index"] not in n_keep:
                n_keep.append(row["night_index"])
        day_indices.extend(d_keep[:day_samples_per_id])
        night_indices.extend(n_keep[:night_samples_per_id])
    return day_indices, night_indices


def select_indices_for_pids(records, pids, feats, selected_pids, samples_per_id_modal):
    by_pid = {}
    for idx, pid in enumerate(pids):
        by_pid.setdefault(int(pid), []).append(idx)

    selected = []
    for pid in selected_pids:
        idxs = by_pid[int(pid)]
        group_feats = feats[idxs]
        center = normalized_centroid(group_feats)
        sims = group_feats @ center
        order = np.argsort(-sims)
        keep = [idxs[i] for i in order[: min(samples_per_id_modal, len(order))]]
        selected.extend(keep)
    return selected


def write_id_scores(path, rows):
    fieldnames = [
        "pid",
        "baseline_gap",
        "fsdl_gap",
        "improvement",
        "mean_top_baseline_pair_dist",
        "mean_top_fsdl_pair_dist",
        "mean_top_pair_improvement",
        "max_pair_improvement",
        "selection_score",
        "score",
        "day_count",
        "night_count",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_pair_scores(path, pair_rows, selected_pids):
    fieldnames = [
        "pid",
        "day_index",
        "night_index",
        "baseline_pair_dist",
        "fsdl_pair_dist",
        "pair_improvement",
        "pair_score",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pid in selected_pids:
            for row in pair_rows[int(pid)]:
                writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_tsne(features, perplexity, n_iter, seed):
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except Exception as exc:
        raise RuntimeError("scikit-learn is required for t-SNE: {}".format(exc))

    x = features.astype(np.float32)
    if x.shape[1] > 50 and x.shape[0] > 50:
        x = PCA(n_components=50, random_state=seed).fit_transform(x)

    max_perplexity = max(5.0, (x.shape[0] - 1) / 3.0)
    perplexity = min(float(perplexity), max_perplexity)
    kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "init": "pca",
        "learning_rate": "auto",
        "random_state": seed,
        "verbose": 1,
    }
    signature = inspect.signature(TSNE.__init__)
    if "max_iter" in signature.parameters:
        kwargs["max_iter"] = n_iter
    else:
        kwargs["n_iter"] = n_iter
    coords = TSNE(**kwargs).fit_transform(x)
    return coords.astype(np.float32)


def rescale_to_reference_axes(coords):
    coords = coords.astype(np.float32)
    xlim = (-45.0, 50.0)
    ylim = (-35.0, 35.0)
    target = np.array([[xlim[0] + 4.0, ylim[0] + 4.0], [xlim[1] - 4.0, ylim[1] - 4.0]], dtype=np.float32)
    cmin = coords.min(axis=0)
    cmax = coords.max(axis=0)
    span = np.maximum(cmax - cmin, 1e-6)
    normed = (coords - cmin) / span
    return target[0] + normed * (target[1] - target[0])


def set_equal_axes(ax, coords):
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    pad_x = max(1e-6, 0.06 * (xmax - xmin))
    pad_y = max(1e-6, 0.06 * (ymax - ymin))
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)


def set_reference_axes(ax, font_family):
    ax.set_xlim(-45, 50)
    ax.set_ylim(-35, 35)
    ax.set_xticks([-40, -30, -20, -10, 0, 10, 20, 30, 40, 50])
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax.tick_params(axis="both", labelsize=13, width=0.8, length=3.5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(font_family)


def draw_cluster_ellipse(ax, points, color, min_size, scale=3.0, max_size=None):
    from matplotlib.patches import Ellipse

    if len(points) < 2:
        return False
    center = np.mean(points, axis=0)
    if len(points) >= 3:
        cov = np.cov(points.T)
        vals, vecs = np.linalg.eigh(cov)
        vals = np.maximum(vals, 1e-6)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        width = max(min_size, scale * np.sqrt(vals[0]))
        height = max(min_size, scale * np.sqrt(vals[1]))
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    else:
        span = np.ptp(points, axis=0)
        width = max(min_size, 1.45 * span[0])
        height = max(min_size, 1.45 * span[1])
        angle = 0.0
    if max_size is not None:
        longest = max(width, height)
        if longest > max_size:
            shrink = max_size / longest
            width *= shrink
            height *= shrink
    ellipse = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        linestyle=(0, (3, 2)),
        linewidth=1.3,
        edgecolor=color,
        alpha=0.95,
    )
    ax.add_patch(ellipse)
    return True


def centroid_gap(coords, pid, pids, domains):
    day_mask = (pids == pid) & (domains == "day")
    night_mask = (pids == pid) & (domains == "night")
    if not np.any(day_mask) or not np.any(night_mask):
        return -1.0
    day_center = np.mean(coords[day_mask], axis=0)
    night_center = np.mean(coords[night_mask], axis=0)
    return float(np.linalg.norm(day_center - night_center))


def cluster_radius(coords, pid, pids):
    mask = pids == pid
    if not np.any(mask):
        return float("inf")
    points = coords[mask]
    center = np.mean(points, axis=0)
    return float(np.max(np.linalg.norm(points - center, axis=1)))


def pid_center(coords, pid, pids):
    mask = pids == pid
    if not np.any(mask):
        return None
    return np.mean(coords[mask], axis=0)


def draw_gap_arrow(ax, coords, pid, pids, domains, color):
    day_mask = (pids == pid) & (domains == "day")
    night_mask = (pids == pid) & (domains == "night")
    if not np.any(day_mask) or not np.any(night_mask):
        return
    day_center = np.mean(coords[day_mask], axis=0)
    night_center = np.mean(coords[night_mask], axis=0)
    ax.annotate(
        "",
        xy=night_center,
        xytext=day_center,
        arrowprops={
            "arrowstyle": "->",
            "linewidth": 1.25,
            "linestyle": "--",
            "color": color,
            "shrinkA": 5,
            "shrinkB": 5,
        },
    )


def draw_split_domain_highlight(ax, coords, pid, pids, domains, color, min_size):
    day_mask = (pids == pid) & (domains == "day")
    night_mask = (pids == pid) & (domains == "night")
    if np.any(day_mask):
        draw_cluster_ellipse(ax, coords[day_mask], color, min_size, scale=2.2)
    if np.any(night_mask):
        draw_cluster_ellipse(ax, coords[night_mask], color, min_size, scale=2.2)
    draw_gap_arrow(ax, coords, pid, pids, domains, color)


def plot_identity(
    path,
    coords_a,
    coords_b,
    pids,
    domains,
    name_a,
    name_b,
    annotate_pids,
    annotate_count,
    min_visual_improvement,
    dpi,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font_family = get_serif_font_family()
    plt.rcParams["font.family"] = font_family

    unique_pids = sorted(set(int(pid) for pid in pids))
    color_by_pid = build_color_by_pid(unique_pids)
    markers = {"day": "o", "night": "x"}

    all_coords = np.concatenate([coords_a, coords_b], axis=0)
    span = np.ptp(all_coords, axis=0)
    min_size = max(0.45, 0.035 * float(max(span[0], span[1])))
    compact_max_size = 0.18 * float(max(span[0], span[1]))
    candidate_pids = [int(pid) for pid in annotate_pids if int(pid) in color_by_pid]
    if not candidate_pids:
        candidate_pids = unique_pids
    sorted_candidates = sorted(
        candidate_pids,
        key=lambda pid: centroid_gap(coords_a, pid, pids, domains),
        reverse=True,
    )
    corresponding_pids = []
    for pid in sorted_candidates:
        base_gap_2d = centroid_gap(coords_a, pid, pids, domains)
        fsdl_gap_2d = centroid_gap(coords_b, pid, pids, domains)
        base_radius_2d = cluster_radius(coords_a, pid, pids)
        fsdl_radius_2d = cluster_radius(coords_b, pid, pids)
        gap_reduction = (base_gap_2d - fsdl_gap_2d) / max(base_gap_2d, 1e-6)
        radius_reduction = (base_radius_2d - fsdl_radius_2d) / max(base_radius_2d, 1e-6)
        if gap_reduction >= min_visual_improvement or radius_reduction >= min_visual_improvement:
            corresponding_pids.append(pid)
        if len(corresponding_pids) >= max(0, annotate_count):
            break

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.3))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.965, bottom=0.22, wspace=0.18)
    for ax, coords, title in zip(axes, [coords_a, coords_b], [name_a, name_b]):
        for domain in ("day", "night"):
            for pid in unique_pids:
                mask = (pids == pid) & (domains == domain)
                if not np.any(mask):
                    continue
                scatter_kwargs = {
                    "s": 18 if domain == "day" else 38,
                    "marker": markers[domain],
                    "c": [color_by_pid[pid]],
                    "alpha": 0.95,
                }
                if domain == "day":
                    scatter_kwargs.update({"linewidths": 0.1, "edgecolors": "black"})
                else:
                    scatter_kwargs.update({"linewidths": 1.2})
                ax.scatter(coords[mask, 0], coords[mask, 1], **scatter_kwargs)
        set_reference_axes(ax, font_family)
        ax.text(
            0.5,
            -0.18,
            title,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=20,
            fontweight="bold",
            fontfamily=font_family,
        )

    if annotate_count > 0:
        for pid in corresponding_pids:
            draw_split_domain_highlight(axes[0], coords_a, pid, pids, domains, color_by_pid[pid], min_size)

        for pid in corresponding_pids:
            mask = pids == pid
            draw_cluster_ellipse(
                axes[1],
                coords_b[mask],
                color_by_pid[pid],
                min_size,
                scale=2.0,
                max_size=compact_max_size,
            )

    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_domain(path, coords_a, coords_b, pids, domains, name_a, name_b, dpi):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"day": "#1f77b4", "night": "#d62728"}
    all_coords = np.concatenate([coords_a, coords_b], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4), constrained_layout=True)
    for ax, coords, title in zip(axes, [coords_a, coords_b], [name_a, name_b]):
        for domain in ("day", "night"):
            mask = domains == domain
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=24,
                c=colors[domain],
                alpha=0.72,
                label=domain,
                linewidths=0.0,
            )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        set_equal_axes(ax, all_coords)
    fig.legend(loc="lower center", ncol=2, frameon=False)
    fig.suptitle("t-SNE by day/night domain")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def write_selected_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pid", "modal", "rel_path", "full_path"])
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "pid": rec["pid"],
                    "modal": rec["modal"],
                    "rel_path": rec["rel_path"],
                    "full_path": rec["full_path"],
                }
            )


def compute_visual_rank_rows(coords_a, coords_b, pids, domains, highdim_rows, separation_weight):
    highdim_by_pid = {int(row["pid"]): row for row in highdim_rows}
    unique_pids = sorted(set(int(pid) for pid in pids))
    fsdl_centers = {pid: pid_center(coords_b, pid, pids) for pid in unique_pids}
    fsdl_radii = {pid: cluster_radius(coords_b, pid, pids) for pid in unique_pids}
    rows = []
    for pid in unique_pids:
        base_gap = centroid_gap(coords_a, pid, pids, domains)
        fsdl_gap = centroid_gap(coords_b, pid, pids, domains)
        base_radius = cluster_radius(coords_a, pid, pids)
        fsdl_radius = fsdl_radii[pid]
        gap_reduction = base_gap - fsdl_gap
        radius_reduction = base_radius - fsdl_radius
        gap_reduction_ratio = gap_reduction / max(base_gap, 1e-6)
        radius_reduction_ratio = radius_reduction / max(base_radius, 1e-6)
        visual_score = gap_reduction + 0.50 * radius_reduction
        fsdl_center = fsdl_centers[pid]
        nearest_pid = ""
        nearest_dist = float("inf")
        nearest_radius = 0.0
        for other_pid in unique_pids:
            if other_pid == pid:
                continue
            other_center = fsdl_centers[other_pid]
            dist = float(np.linalg.norm(fsdl_center - other_center))
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_pid = other_pid
                nearest_radius = fsdl_radii[other_pid]
        if not np.isfinite(nearest_dist):
            nearest_dist = 0.0
        overlap_margin = nearest_dist - fsdl_radius - nearest_radius
        overlap_ratio = (fsdl_radius + nearest_radius) / max(nearest_dist, 1e-6)
        separation_score = max(0.0, overlap_margin)
        paper_score = visual_score + float(separation_weight) * separation_score
        hrow = highdim_by_pid.get(pid, {})
        rows.append(
            {
                "pid": pid,
                "paper_score": float(paper_score),
                "visual_score": float(visual_score),
                "baseline_gap_2d": float(base_gap),
                "fsdl_gap_2d": float(fsdl_gap),
                "gap_reduction_2d": float(gap_reduction),
                "gap_reduction_ratio_2d": float(gap_reduction_ratio),
                "baseline_radius_2d": float(base_radius),
                "fsdl_radius_2d": float(fsdl_radius),
                "radius_reduction_2d": float(radius_reduction),
                "radius_reduction_ratio_2d": float(radius_reduction_ratio),
                "fsdl_center_x_2d": float(fsdl_center[0]),
                "fsdl_center_y_2d": float(fsdl_center[1]),
                "fsdl_nearest_pid_2d": nearest_pid,
                "fsdl_nearest_center_dist_2d": float(nearest_dist),
                "fsdl_overlap_margin_2d": float(overlap_margin),
                "fsdl_overlap_ratio_2d": float(overlap_ratio),
                "separation_score_2d": float(separation_score),
                "mean_top_pair_improvement": hrow.get("mean_top_pair_improvement", ""),
                "max_pair_improvement": hrow.get("max_pair_improvement", ""),
                "mean_top_baseline_pair_dist": hrow.get("mean_top_baseline_pair_dist", ""),
                "mean_top_fsdl_pair_dist": hrow.get("mean_top_fsdl_pair_dist", ""),
            }
        )
    rows.sort(key=lambda r: (r["paper_score"], r["visual_score"], r["gap_reduction_2d"]), reverse=True)
    for idx, row in enumerate(rows, start=1):
        row["visual_rank"] = idx
    return rows


def select_final_visual_rows(
    visual_rows,
    num_ids,
    min_center_dist,
    min_margin,
    max_overlap_ratio,
):
    def passes_thresholds(row, center_dist, margin, overlap_ratio):
        return (
            row["visual_score"] > 0.0
            and row["fsdl_nearest_center_dist_2d"] >= center_dist
            and row["fsdl_overlap_margin_2d"] >= margin
            and row["fsdl_overlap_ratio_2d"] <= overlap_ratio
        )

    def greedily_take(rows, selected, center_dist):
        selected_pids = {int(row["pid"]) for row in selected}
        for row in rows:
            pid = int(row["pid"])
            if pid in selected_pids:
                continue
            center = np.array([row["fsdl_center_x_2d"], row["fsdl_center_y_2d"]], dtype=np.float32)
            too_close = False
            for kept in selected:
                kept_center = np.array([kept["fsdl_center_x_2d"], kept["fsdl_center_y_2d"]], dtype=np.float32)
                if float(np.linalg.norm(center - kept_center)) < center_dist:
                    too_close = True
                    break
            if too_close:
                continue
            selected.append(row)
            selected_pids.add(pid)
            if len(selected) >= num_ids:
                break
        return selected

    strict_pool = [
        row
        for row in visual_rows
        if passes_thresholds(row, min_center_dist, min_margin, max_overlap_ratio)
    ]
    selected = greedily_take(strict_pool, [], min_center_dist)
    if len(selected) >= num_ids:
        return selected[:num_ids], "strict"

    relaxed_center = max(0.0, 0.75 * float(min_center_dist))
    relaxed_margin = min(0.0, float(min_margin))
    relaxed_overlap = 1.20 * float(max_overlap_ratio)
    relaxed_pool = [
        row
        for row in visual_rows
        if passes_thresholds(row, relaxed_center, relaxed_margin, relaxed_overlap)
    ]
    selected = greedily_take(relaxed_pool, selected, relaxed_center)
    if len(selected) >= num_ids:
        return selected[:num_ids], "relaxed"

    fallback_pool = [row for row in visual_rows if row["visual_score"] > 0.0]
    selected = greedily_take(fallback_pool, selected, max(0.0, 0.50 * float(min_center_dist)))
    if len(selected) >= num_ids:
        return selected[:num_ids], "fallback-positive"

    selected = greedily_take(visual_rows, selected, 0.0)
    return selected[:num_ids], "fallback-all"


def filter_visual_set(coords_a, coords_b, feats_a, feats_b, pids, domains, paths, selected_pids):
    selected = set(int(pid) for pid in selected_pids)
    mask = np.array([int(pid) in selected for pid in pids], dtype=bool)
    return (
        coords_a[mask],
        coords_b[mask],
        feats_a[mask],
        feats_b[mask],
        pids[mask],
        domains[mask],
        [path for path, keep in zip(paths, mask) if keep],
    )


def write_visual_rank(path, rows, selected_pids):
    selected_set = set(int(pid) for pid in selected_pids)
    color_by_pid = build_color_by_pid(selected_pids)
    fieldnames = [
        "visual_rank",
        "selected",
        "pid",
        "color_hex",
        "paper_score",
        "visual_score",
        "baseline_gap_2d",
        "fsdl_gap_2d",
        "gap_reduction_2d",
        "gap_reduction_ratio_2d",
        "baseline_radius_2d",
        "fsdl_radius_2d",
        "radius_reduction_2d",
        "radius_reduction_ratio_2d",
        "fsdl_center_x_2d",
        "fsdl_center_y_2d",
        "fsdl_nearest_pid_2d",
        "fsdl_nearest_center_dist_2d",
        "fsdl_overlap_margin_2d",
        "fsdl_overlap_ratio_2d",
        "separation_score_2d",
        "mean_top_pair_improvement",
        "max_pair_improvement",
        "mean_top_baseline_pair_dist",
        "mean_top_fsdl_pair_dist",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            pid = int(row["pid"])
            out = dict(row)
            out["selected"] = int(pid in selected_set)
            out["color_hex"] = color_to_hex(color_by_pid[pid]) if pid in color_by_pid else ""
            writer.writerow({k: out.get(k, "") for k in fieldnames})


def main():
    args = parse_args()
    if args.num_ids <= 0:
        raise ValueError("--num-ids must be positive")
    if args.samples_per_id_modal > 0:
        args.day_samples_per_id = args.samples_per_id_modal
        args.night_samples_per_id = args.samples_per_id_modal
    if args.day_samples_per_id <= 0:
        raise ValueError("--day-samples-per-id must be positive")
    if args.night_samples_per_id <= 0:
        raise ValueError("--night-samples-per-id must be positive")

    device = choose_device(args)
    print("[info] device: {}".format(device))
    data_path = resolve_data_path(args.data_path)
    print("[info] data path: {}".format(data_path))

    day_records = parse_split_list(
        data_path, os.path.join(data_path, "train_test_split", "test_list_day.txt"), "day"
    )
    night_records = parse_split_list(
        data_path, os.path.join(data_path, "train_test_split", "test_list_night.txt"), "night"
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[info] extracting full test features for automatic ID selection...")
    ori_day_feats, day_pids, day_paths, ori_night_feats, night_pids, night_paths, _ = load_model_split_features(
        args.name_original, args.original, day_records, night_records, args, device
    )
    mod_day_feats, day_pids_mod, day_paths_mod, mod_night_feats, night_pids_mod, night_paths_mod, _ = load_model_split_features(
        args.name_modified, args.modified, day_records, night_records, args, device
    )
    if not np.array_equal(day_pids, day_pids_mod) or not np.array_equal(night_pids, night_pids_mod):
        raise RuntimeError("pid order mismatch between models")
    if day_paths != day_paths_mod or night_paths != night_paths_mod:
        raise RuntimeError("path order mismatch between models")

    effective_top_pairs = max(args.top_pairs_per_id, args.day_samples_per_id * args.night_samples_per_id * 2)
    score_rows, pair_rows = compute_pair_improvement_scores(
        day_pids,
        night_pids,
        ori_day_feats,
        ori_night_feats,
        mod_day_feats,
        mod_night_feats,
        effective_top_pairs,
    )
    all_score_rows = sorted(
        score_rows,
        key=lambda r: (r.get("mean_top_pair_improvement", r["improvement"]), r.get("max_pair_improvement", r["improvement"])),
        reverse=True,
    )
    selected_pids, selected_scores = choose_typical_pids(
        score_rows,
        max(args.num_ids, args.candidate_ids),
        args.pid_list,
        args.min_mean_pair_improvement,
        args.min_max_pair_improvement,
        args.max_mean_fsdl_pair_dist,
    )
    if not selected_pids:
        raise RuntimeError(
            "no clearly improved IDs found; lower --min-mean-pair-improvement "
            "or --min-max-pair-improvement"
        )
    write_id_scores(out_dir / "all_id_scores.csv", all_score_rows)
    write_id_scores(out_dir / "candidate_id_scores.csv", selected_scores)

    day_indices, night_indices = select_indices_from_pair_rows(
        pair_rows, selected_pids, args.day_samples_per_id, args.night_samples_per_id
    )
    selected_day = [day_records[i] for i in day_indices]
    selected_night = [night_records[i] for i in night_indices]
    write_selected_csv(out_dir / "selected_tsne_samples.csv", selected_day + selected_night)
    print(
        "[info] candidate IDs={} day_samples={} night_samples={}".format(
            len(selected_pids), len(selected_day), len(selected_night)
        )
    )

    feats_ori = np.concatenate([ori_day_feats[day_indices], ori_night_feats[night_indices]], axis=0)
    feats_mod = np.concatenate([mod_day_feats[day_indices], mod_night_feats[night_indices]], axis=0)
    pids = np.concatenate([day_pids[day_indices], night_pids[night_indices]], axis=0)
    domains = np.array(["day"] * len(day_indices) + ["night"] * len(night_indices))
    paths = [day_paths[i] for i in day_indices] + [night_paths[i] for i in night_indices]

    print("[info] running shared t-SNE...")
    all_feats = np.concatenate([feats_ori, feats_mod], axis=0)
    all_coords = run_tsne(all_feats, args.perplexity, args.tsne_iter, args.seed)
    all_coords = rescale_to_reference_axes(all_coords)
    n = len(feats_ori)
    coords_ori = all_coords[:n]
    coords_mod = all_coords[n:]

    visual_rows = compute_visual_rank_rows(
        coords_ori,
        coords_mod,
        pids,
        domains,
        selected_scores,
        args.separation_weight,
    )
    final_visual_rows, selection_mode = select_final_visual_rows(
        visual_rows,
        args.num_ids,
        args.min_fsdl_center_dist_2d,
        args.min_fsdl_margin_2d,
        args.max_fsdl_overlap_ratio_2d,
    )
    if selection_mode != "strict":
        print("[warn] final visual ID selection used {} thresholds".format(selection_mode))
    final_pids = [row["pid"] for row in final_visual_rows]
    write_visual_rank(out_dir / "visual_improvement_rank.csv", visual_rows, final_pids)
    final_score_rows = [row for row in selected_scores if int(row["pid"]) in set(int(pid) for pid in final_pids)]
    final_score_rows.sort(key=lambda r: final_pids.index(int(r["pid"])))
    write_id_scores(out_dir / "selected_id_scores.csv", final_score_rows)
    write_pair_scores(out_dir / "selected_pair_scores.csv", pair_rows, final_pids)

    coords_ori, coords_mod, feats_ori, feats_mod, pids, domains, paths = filter_visual_set(
        coords_ori, coords_mod, feats_ori, feats_mod, pids, domains, paths, final_pids
    )
    selected_day = [rec for rec in selected_day if int(rec["pid"]) in set(int(pid) for pid in final_pids)]
    selected_night = [rec for rec in selected_night if int(rec["pid"]) in set(int(pid) for pid in final_pids)]
    write_selected_csv(out_dir / "selected_tsne_samples.csv", selected_day + selected_night)
    annotate_pids = [row["pid"] for row in final_visual_rows[: max(0, args.annotate_ids)]]
    print("[info] final visual IDs={} pids={}".format(len(final_pids), final_pids))
    print("[info] top visual colors:")
    color_by_pid = build_color_by_pid(final_pids)
    for row in final_visual_rows[: min(8, len(final_visual_rows))]:
        pid = int(row["pid"])
        print(
            "  rank={} pid={} color={} paper_score={:.4f} visual_score={:.4f} gap_reduction={:.4f} fsdl_margin={:.4f} highdim_pair_imp={}".format(
                row["visual_rank"],
                pid,
                color_to_hex(color_by_pid[pid]),
                float(row["paper_score"]),
                float(row["visual_score"]),
                float(row["gap_reduction_2d"]),
                float(row["fsdl_overlap_margin_2d"]),
                row["mean_top_pair_improvement"],
            )
        )

    coord_path = out_dir / "tsne_coordinates.npz"
    np.savez(
        coord_path,
        original=coords_ori,
        modified=coords_mod,
        pids=pids,
        domains=domains,
        paths=np.array(paths),
    )
    plot_identity(
        out_dir / "tsne_compare_identity.png",
        coords_ori,
        coords_mod,
        pids,
        domains,
        args.name_original,
        args.name_modified,
        annotate_pids,
        args.annotate_ids,
        args.min_visual_improvement,
        args.dpi,
    )
    plot_domain(
        out_dir / "tsne_compare_domain.png",
        coords_ori,
        coords_mod,
        pids,
        domains,
        args.name_original,
        args.name_modified,
        args.dpi,
    )
    print("[done] wrote {}".format(out_dir / "tsne_compare_identity.png"))
    print("[done] wrote {}".format(out_dir / "tsne_compare_domain.png"))
    print("[done] wrote {}".format(coord_path))


if __name__ == "__main__":
    main()
