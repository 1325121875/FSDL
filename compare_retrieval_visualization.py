from __future__ import print_function

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from cross_domain_distance_stats import (
    build_model,
    extract_features,
    load_checkpoint,
    parse_split_list,
    resolve_data_path,
)


try:
    ResizeFilter = Image.Resampling.LANCZOS
except AttributeError:
    ResizeFilter = Image.LANCZOS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize retrieval cases where baseline fails and FSDL succeeds."
    )
    parser.add_argument("--data-path", default="auto")
    parser.add_argument("--original", required=True, help="baseline/original checkpoint")
    parser.add_argument("--modified", required=True, help="FSDL/best checkpoint")
    parser.add_argument("--name-original", default="Baseline")
    parser.add_argument("--name-modified", default="FSDL")
    parser.add_argument("--output-dir", default="retrieval_compare")
    parser.add_argument("--dn-direction", default="day2night", choices=["day2night", "night2day"])
    parser.add_argument("--feature-type", default="fc", choices=["fc", "pool"])
    parser.add_argument("--arch", default="resnet50", choices=["resnet50", "resnet18"])
    parser.add_argument("--method", default="agw", choices=["agw", "base"])
    parser.add_argument("--num-cases", default=4, type=int)
    parser.add_argument("--topk", default=10, type=int)
    parser.add_argument("--require-baseline-miss-topk", action="store_true", default=False)
    parser.add_argument("--allow-baseline-hit-topk", action="store_false", dest="require_baseline_miss_topk")
    parser.add_argument("--max-baseline-wrong-topk", default=4, type=int, help="negative disables this filter")
    parser.add_argument("--max-fsdl-wrong-topk", default=3, type=int, help="negative disables this filter")
    parser.add_argument("--require-fsdl-fewer-wrong", action="store_true", default=True)
    parser.add_argument("--allow-fsdl-not-fewer-wrong", action="store_false", dest="require_fsdl_fewer_wrong")
    parser.add_argument("--modified-correct-rank", default=1, type=int)
    parser.add_argument("--unique-pid", action="store_true", default=True)
    parser.add_argument("--allow-duplicate-pid", action="store_false", dest="unique_pid")
    parser.add_argument("--img-w", default=256, type=int)
    parser.add_argument("--img-h", default=256, type=int)
    parser.add_argument("--thumb-w", default=92, type=int)
    parser.add_argument("--thumb-h", default=92, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--chunk-size", default=256, type=int)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def choose_device(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.device == "cuda":
        return torch.device("cuda")
    if args.device == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split_features(label, checkpoint_path, q_records, g_records, q_mode, g_mode, args, device):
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

    img_size = (args.img_w, args.img_h)
    print("[info] extracting {} query features...".format(label))
    q_feats, q_pids, q_paths = extract_features(
        net,
        q_records,
        modal_mode=q_mode,
        feature_type=args.feature_type,
        batch_size=args.batch_size,
        workers=args.workers,
        img_size=img_size,
        device=device,
    )
    print("[info] extracting {} gallery features...".format(label))
    g_feats, g_pids, g_paths = extract_features(
        net,
        g_records,
        modal_mode=g_mode,
        feature_type=args.feature_type,
        batch_size=args.batch_size,
        workers=args.workers,
        img_size=img_size,
        device=device,
    )
    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return q_feats, q_pids, q_paths, g_feats, g_pids, g_paths, info


def compute_topk(q_feats, g_feats, q_pids, g_pids, topk, chunk_size):
    topk = min(int(topk), len(g_pids))
    topk_indices = np.zeros((len(q_feats), topk), dtype=np.int64)
    topk_dists = np.zeros((len(q_feats), topk), dtype=np.float32)
    first_correct_rank = np.full((len(q_feats),), len(g_pids) + 1, dtype=np.int64)
    best_correct_dist = np.full((len(q_feats),), np.inf, dtype=np.float32)

    for start in range(0, len(q_feats), chunk_size):
        end = min(start + chunk_size, len(q_feats))
        dist = (1.0 - np.matmul(q_feats[start:end], g_feats.T)).astype(np.float32)
        part = np.argpartition(dist, kth=topk - 1, axis=1)[:, :topk]
        part_dist = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(part_dist, axis=1)
        sorted_idx = np.take_along_axis(part, order, axis=1)
        sorted_dist = np.take_along_axis(part_dist, order, axis=1)
        topk_indices[start:end] = sorted_idx
        topk_dists[start:end] = sorted_dist

        for local, q_pid in enumerate(q_pids[start:end]):
            same = g_pids == q_pid
            if not np.any(same):
                continue
            same_dist = dist[local, same]
            best = float(np.min(same_dist))
            best_correct_dist[start + local] = best
            first_correct_rank[start + local] = int(np.sum(dist[local] < best) + 1)

    return {
        "topk_indices": topk_indices,
        "topk_dists": topk_dists,
        "first_correct_rank": first_correct_rank,
        "best_correct_dist": best_correct_dist,
    }


def select_cases(
    base_res,
    mod_res,
    q_pids,
    g_pids,
    num_cases,
    topk,
    require_base_miss_topk,
    max_base_wrong_topk,
    max_mod_wrong_topk,
    require_mod_fewer_wrong,
    mod_correct_rank,
    unique_pid,
):
    rows = []
    base_top = base_res["topk_indices"]
    mod_top = mod_res["topk_indices"]
    for q_idx, q_pid in enumerate(q_pids):
        base_top_pids = g_pids[base_top[q_idx]]
        mod_top_pids = g_pids[mod_top[q_idx]]
        base_top1_wrong = int(base_top_pids[0]) != int(q_pid)
        base_wrong_topk = int(np.sum(base_top_pids[:topk] != q_pid))
        mod_wrong_topk = int(np.sum(mod_top_pids[:topk] != q_pid))
        mod_rank = int(mod_res["first_correct_rank"][q_idx])
        if not base_top1_wrong:
            continue
        if mod_rank > mod_correct_rank:
            continue
        if require_base_miss_topk and np.any(base_top_pids[:topk] == q_pid):
            continue
        if max_base_wrong_topk >= 0 and base_wrong_topk > max_base_wrong_topk:
            continue
        if max_mod_wrong_topk >= 0 and mod_wrong_topk > max_mod_wrong_topk:
            continue
        if require_mod_fewer_wrong and mod_wrong_topk >= base_wrong_topk:
            continue

        base_rank = int(base_res["first_correct_rank"][q_idx])
        base_rank_score = min(base_rank, len(g_pids) + 1)
        mod_top1_dist = float(mod_res["topk_dists"][q_idx, 0])
        base_top1_dist = float(base_res["topk_dists"][q_idx, 0])
        wrong_reduction = base_wrong_topk - mod_wrong_topk
        score = float(wrong_reduction * 10 + base_rank_score - mod_rank) + max(0.0, base_top1_dist - mod_top1_dist)
        rows.append(
            {
                "q_index": int(q_idx),
                "pid": int(q_pid),
                "baseline_first_correct_rank": base_rank,
                "fsdl_first_correct_rank": mod_rank,
                "baseline_wrong_topk": base_wrong_topk,
                "fsdl_wrong_topk": mod_wrong_topk,
                "wrong_reduction_topk": int(wrong_reduction),
                "baseline_top1_pid": int(base_top_pids[0]),
                "fsdl_top1_pid": int(mod_top_pids[0]),
                "baseline_top1_dist": base_top1_dist,
                "fsdl_top1_dist": mod_top1_dist,
                "score": score,
            }
        )

    rows.sort(
        key=lambda r: (
            r["wrong_reduction_topk"],
            r["baseline_wrong_topk"],
            -r["fsdl_wrong_topk"],
            r["score"],
        ),
        reverse=True,
    )

    selected = []
    used_pids = set()
    for row in rows:
        if unique_pid and row["pid"] in used_pids:
            continue
        selected.append(row)
        used_pids.add(row["pid"])
        if len(selected) >= num_cases:
            break
    return selected, rows


def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def resize_letterbox(path, size):
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail(size, ResizeFilter)
        canvas = Image.new("RGB", size, "white")
        x = (size[0] - img.width) // 2
        y = (size[1] - img.height) // 2
        canvas.paste(img, (x, y))
    return canvas


def draw_text_center(draw, box, text, font, fill):
    lines = text.split("\n")
    line_heights = []
    widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1] + 2)
    total_h = sum(line_heights)
    y = box[1] + (box[3] - box[1] - total_h) / 2.0
    for line, width, height in zip(lines, widths, line_heights):
        x = box[0] + (box[2] - box[0] - width) / 2.0
        draw.text((x, y), line, font=font, fill=fill)
        y += height


def draw_image_cell(draw, canvas, image_path, box, border_color, title, font_small, font_tiny):
    x0, y0, x1, y1 = box
    pad = 5
    img_h = y1 - y0 - 34
    img_box = (x0 + pad, y0 + pad, x1 - pad, y0 + pad + img_h)
    img = resize_letterbox(image_path, (img_box[2] - img_box[0], img_box[3] - img_box[1]))
    canvas.paste(img, (img_box[0], img_box[1]))
    draw.rectangle(img_box, outline=border_color, width=4)
    draw_text_center(draw, (x0 + 2, img_box[3] + 1, x1 - 2, y1 - 2), title, font_tiny, (20, 20, 20))


def make_case_canvas(case_row, base_res, mod_res, q_paths, q_pids, g_paths, g_pids, args, case_index):
    topk = args.topk
    label_w = 112
    cell_w = args.thumb_w + 30
    cell_h = args.thumb_h + 42
    header_h = 34
    margin = 18
    row_gap = 10
    width = margin * 2 + label_w + (topk + 1) * cell_w
    height = margin * 2 + header_h + 2 * cell_h + row_gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_title = load_font(15, bold=True)
    font_label = load_font(13, bold=True)
    font_small = load_font(11)
    font_tiny = load_font(9)

    q_idx = case_row["q_index"]
    q_pid = int(q_pids[q_idx])
    header = (
        "Case {} | Query ID {} | Baseline wrong: {}/{} | FSDL wrong: {}/{} | correct rank: {} -> {}".format(
            case_index,
            q_pid,
            case_row["baseline_wrong_topk"],
            topk,
            case_row["fsdl_wrong_topk"],
            topk,
            case_row["baseline_first_correct_rank"],
            case_row["fsdl_first_correct_rank"],
        )
    )
    draw.text((margin, margin), header, font=font_title, fill=(15, 15, 15))

    rows = [
        (args.name_original, base_res["topk_indices"][q_idx], base_res["topk_dists"][q_idx]),
        (args.name_modified, mod_res["topk_indices"][q_idx], mod_res["topk_dists"][q_idx]),
    ]
    y = margin + header_h
    for row_name, indices, dists in rows:
        draw_text_center(
            draw,
            (margin, y, margin + label_w - 8, y + cell_h),
            "{}\nTop-{}".format(row_name, topk),
            font_label,
            (20, 20, 20),
        )
        x = margin + label_w
        draw_image_cell(
            draw,
            canvas,
            q_paths[q_idx],
            (x, y, x + cell_w, y + cell_h),
            (40, 92, 210),
            "Query\nID {}".format(q_pid),
            font_small,
            font_tiny,
        )
        x += cell_w
        for rank, (g_idx, dist) in enumerate(zip(indices[:topk], dists[:topk]), start=1):
            g_pid = int(g_pids[g_idx])
            correct = g_pid == q_pid
            border = (28, 150, 74) if correct else (210, 50, 45)
            title = "#{} ID {}\nd={:.3f}".format(rank, g_pid, float(dist))
            draw_image_cell(
                draw,
                canvas,
                g_paths[g_idx],
                (x, y, x + cell_w, y + cell_h),
                border,
                title,
                font_small,
                font_tiny,
            )
            x += cell_w
        y += cell_h + row_gap
    return canvas


def make_combined_image(case_images, out_path):
    if not case_images:
        return
    gap = 22
    width = max(img.width for img in case_images)
    height = sum(img.height for img in case_images) + gap * (len(case_images) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    y = 0
    for img in case_images:
        canvas.paste(img, (0, y))
        y += img.height + gap
    canvas.save(out_path)


def write_case_csv(path, selected, q_paths):
    fieldnames = [
        "case",
        "q_index",
        "pid",
        "query_path",
        "baseline_first_correct_rank",
        "fsdl_first_correct_rank",
        "baseline_wrong_topk",
        "fsdl_wrong_topk",
        "wrong_reduction_topk",
        "baseline_top1_pid",
        "fsdl_top1_pid",
        "baseline_top1_dist",
        "fsdl_top1_dist",
        "score",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(selected, start=1):
            out = dict(row)
            out["case"] = idx
            out["query_path"] = q_paths[row["q_index"]]
            writer.writerow({k: out.get(k, "") for k in fieldnames})


def write_topk_csv(path, selected, base_res, mod_res, q_pids, q_paths, g_pids, g_paths, args):
    fieldnames = [
        "case",
        "model",
        "rank",
        "query_pid",
        "query_path",
        "gallery_pid",
        "gallery_path",
        "distance",
        "correct",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for case_idx, row in enumerate(selected, start=1):
            q_idx = row["q_index"]
            for model_name, res in ((args.name_original, base_res), (args.name_modified, mod_res)):
                indices = res["topk_indices"][q_idx]
                dists = res["topk_dists"][q_idx]
                for rank, (g_idx, dist) in enumerate(zip(indices[: args.topk], dists[: args.topk]), start=1):
                    writer.writerow(
                        {
                            "case": case_idx,
                            "model": model_name,
                            "rank": rank,
                            "query_pid": int(q_pids[q_idx]),
                            "query_path": q_paths[q_idx],
                            "gallery_pid": int(g_pids[g_idx]),
                            "gallery_path": g_paths[g_idx],
                            "distance": "{:.8f}".format(float(dist)),
                            "correct": int(int(g_pids[g_idx]) == int(q_pids[q_idx])),
                        }
                    )


def main():
    args = parse_args()
    if args.num_cases <= 0:
        raise ValueError("--num-cases must be positive")
    if args.topk <= 0:
        raise ValueError("--topk must be positive")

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
    if args.dn_direction == "day2night":
        q_records, g_records, q_mode, g_mode = day_records, night_records, 1, 2
    else:
        q_records, g_records, q_mode, g_mode = night_records, day_records, 2, 1
    print(
        "[info] direction={} query={} gallery={}".format(
            args.dn_direction, len(q_records), len(g_records)
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_q, q_pids, q_paths, base_g, g_pids, g_paths, _ = load_split_features(
        args.name_original, args.original, q_records, g_records, q_mode, g_mode, args, device
    )
    mod_q, q_pids_mod, q_paths_mod, mod_g, g_pids_mod, g_paths_mod, _ = load_split_features(
        args.name_modified, args.modified, q_records, g_records, q_mode, g_mode, args, device
    )
    if not np.array_equal(q_pids, q_pids_mod) or not np.array_equal(g_pids, g_pids_mod):
        raise RuntimeError("pid order mismatch between models")
    if q_paths != q_paths_mod or g_paths != g_paths_mod:
        raise RuntimeError("path order mismatch between models")

    print("[info] computing baseline top-{} retrieval...".format(args.topk))
    base_res = compute_topk(base_q, base_g, q_pids, g_pids, args.topk, args.chunk_size)
    print("[info] computing FSDL top-{} retrieval...".format(args.topk))
    mod_res = compute_topk(mod_q, mod_g, q_pids, g_pids, args.topk, args.chunk_size)

    selected, candidates = select_cases(
        base_res,
        mod_res,
        q_pids,
        g_pids,
        args.num_cases,
        args.topk,
        args.require_baseline_miss_topk,
        args.max_baseline_wrong_topk,
        args.max_fsdl_wrong_topk,
        args.require_fsdl_fewer_wrong,
        args.modified_correct_rank,
        args.unique_pid,
    )
    if len(selected) < args.num_cases:
        raise RuntimeError(
            "only found {} cases, need {}; try increasing --max-baseline-wrong-topk "
            "or --max-fsdl-wrong-topk".format(len(selected), args.num_cases)
        )

    write_case_csv(out_dir / "retrieval_cases.csv", selected, q_paths)
    write_topk_csv(out_dir / "retrieval_topk.csv", selected, base_res, mod_res, q_pids, q_paths, g_pids, g_paths, args)

    case_images = []
    for idx, row in enumerate(selected, start=1):
        img = make_case_canvas(row, base_res, mod_res, q_paths, q_pids, g_paths, g_pids, args, idx)
        img_path = out_dir / "case_{:02d}.png".format(idx)
        img.save(img_path)
        case_images.append(img)
    make_combined_image(case_images, out_dir / "retrieval_compare_4cases.png")

    print("[info] selected cases:")
    for idx, row in enumerate(selected, start=1):
        print(
            "  case={} q_pid={} baseline_rank={} fsdl_rank={} baseline_wrong={}/{} fsdl_wrong={}/{} baseline_top1_pid={} fsdl_top1_pid={}".format(
                idx,
                row["pid"],
                row["baseline_first_correct_rank"],
                row["fsdl_first_correct_rank"],
                row["baseline_wrong_topk"],
                args.topk,
                row["fsdl_wrong_topk"],
                args.topk,
                row["baseline_top1_pid"],
                row["fsdl_top1_pid"],
            )
        )
    print("[done] wrote {}".format(out_dir / "retrieval_compare_4cases.png"))
    print("[done] wrote {}".format(out_dir / "retrieval_cases.csv"))
    print("[done] wrote {}".format(out_dir / "retrieval_topk.csv"))


if __name__ == "__main__":
    main()
