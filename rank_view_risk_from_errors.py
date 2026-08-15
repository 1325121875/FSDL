from __future__ import print_function

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image

import model as model_lib
import resnet as resnet_lib

try:
    ResizeFilter = Image.Resampling.LANCZOS
except AttributeError:
    ResizeFilter = Image.LANCZOS


class ListImageDataset(data.Dataset):
    def __init__(self, records, img_size=(256, 256)):
        self.records = records
        self.img_size = img_size
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        with Image.open(rec["full_path"]) as img:
            img = img.convert("RGB")
            img = img.resize(self.img_size, ResizeFilter)
            raw = np.array(img, dtype=np.uint8)
        tensor = self.transform(Image.fromarray(raw))
        raw_tensor = torch.from_numpy(raw)
        return tensor, raw_tensor, idx


def parse_train_list(data_path, list_path, modal):
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"missing list: {list_path}")
    print(f"[info] using {modal} list: {list_path}")

    records = []
    with open(list_path, "rt", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for rel in lines:
        rel_norm = rel.replace("\\", "/")
        parts = rel_norm.split("/")
        if not parts:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if rel_norm.startswith("day/") or rel_norm.startswith("night/"):
            full_path = os.path.normpath(os.path.join(data_path, rel_norm))
        else:
            full_path = os.path.normpath(os.path.join(data_path, modal, rel_norm))
        if not os.path.isfile(full_path):
            continue
        records.append(
            {
                "pid": pid,
                "modal": modal,
                "rel_path": rel_norm,
                "full_path": full_path,
            }
        )
    return records


def canonicalize_path(p):
    if not p:
        return ""
    return os.path.realpath(os.path.normpath(os.path.abspath(os.path.expanduser(p))))


def infer_num_classes(state_dict, default=200):
    for key in ("classifier.weight", "module.classifier.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    return default


def strip_module_prefix(state_dict):
    has_module = any(k.startswith("module.") for k in state_dict.keys())
    if not has_module:
        return state_dict
    stripped = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            stripped[k[7:]] = v
        else:
            stripped[k] = v
    return stripped


def build_model(arch, method, state_dict):
    model_lib.resnet50 = lambda pretrained=True, **kwargs: resnet_lib.resnet50(pretrained=False, **kwargs)
    model_lib.resnet18 = lambda pretrained=True, **kwargs: resnet_lib.resnet18(pretrained=False, **kwargs)

    class_num = infer_num_classes(state_dict)
    net = model_lib.embed_net(
        class_num,
        no_local="on" if method == "agw" else "off",
        gm_pool="on" if method == "agw" else "off",
        arch=arch,
    )
    net.load_state_dict(strip_module_prefix(state_dict), strict=False)
    return net


def extract_features(net, records, feature_type, modal_mode, batch_size, workers, device):
    dataset = ListImageDataset(records)
    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    feats = np.zeros((len(records), 2048), dtype=np.float32)
    pids = np.array([r["pid"] for r in records], dtype=np.int64)
    paths = [r["full_path"] for r in records]

    net.eval()
    with torch.no_grad():
        for imgs, raws, idxs in loader:
            imgs = imgs.to(device, non_blocking=True)
            raws = raws.to(device, non_blocking=True)
            feat_pool, feat_fc = net(imgs, raws, imgs, raws, modal_mode)
            batch_feats = feat_fc if feature_type == "fc" else feat_pool
            batch_feats = batch_feats.detach().cpu().numpy().astype(np.float32)
            idxs = idxs.numpy()
            feats[idxs] = batch_feats
    return feats, pids, paths


def load_odd_severity(odd_csv):
    sev_by_full = {}
    sev_by_modal_rel = {}
    if odd_csv is None:
        print("[warn] --odd-csv not provided; severity prior disabled")
        return sev_by_full, sev_by_modal_rel
    if not os.path.isfile(odd_csv):
        print(f"[warn] odd csv not found: {odd_csv}; severity prior disabled")
        return sev_by_full, sev_by_modal_rel
    with open(odd_csv, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_path = row.get("full_path", "")
            severity = row.get("severity", "")
            if full_path:
                sev_by_full[canonicalize_path(full_path)] = severity
            modal = row.get("modal", "").strip()
            rel_path = row.get("rel_path", "").replace("\\", "/").strip()
            if modal and rel_path:
                sev_by_modal_rel[(modal, rel_path)] = severity
    print(
        f"[info] loaded severity prior: full_path_keys={len(sev_by_full)} "
        f"modal_rel_keys={len(sev_by_modal_rel)} from {odd_csv}"
    )
    return sev_by_full, sev_by_modal_rel


def update_error_stats(
    stats,
    q_feats,
    q_pids,
    q_paths,
    g_feats,
    g_pids,
    g_paths,
    topk_wrong=5,
):
    sim = q_feats @ g_feats.T
    for qi in range(sim.shape[0]):
        order = np.argsort(-sim[qi])
        pos_mask = (g_pids[order] == q_pids[qi])
        if not np.any(pos_mask):
            continue
        best_rank = int(np.where(pos_mask)[0][0]) + 1
        q_path = os.path.normpath(q_paths[qi])
        stq = stats[q_path]
        stq["query_count"] += 1
        stq["sum_best_pos_rank"] += best_rank
        if best_rank > 1:
            stq["query_top1_fail"] += 1

        wrong_taken = 0
        for gi in order:
            if g_pids[gi] == q_pids[qi]:
                continue
            g_path = os.path.normpath(g_paths[gi])
            stg = stats[g_path]
            stg["as_wrong_match"] += 1
            wrong_taken += 1
            if wrong_taken >= topk_wrong:
                break


def normalize_column(values):
    arr = np.asarray(values, dtype=np.float32)
    vmax = float(np.max(arr)) if arr.size > 0 else 0.0
    if vmax <= 1e-12:
        return np.zeros_like(arr)
    return arr / vmax


def risk_bucket(row, wrong_confuser_thr):
    fail = int(row.get("query_top1_fail", 0)) > 0
    wrong = int(row.get("as_wrong_match_topk", 0))
    if fail and wrong >= wrong_confuser_thr:
        return "fail_and_confuser"
    if fail:
        return "query_fail"
    if wrong >= wrong_confuser_thr:
        return "confuser"
    return "other"


def copy_risk_images(rows, output_dir, copy_limit, min_score, wrong_confuser_thr):
    dst_root = Path(output_dir) / "risk_images"
    dst_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in rows:
        if copied >= copy_limit:
            break
        if float(row.get("risk_score", 0.0)) < min_score:
            continue
        src = Path(row["full_path"])
        if not src.is_file():
            continue
        bucket = risk_bucket(row, wrong_confuser_thr=wrong_confuser_thr)
        pid_dir = dst_root / bucket / f"pid_{int(row.get('pid', -1)):05d}"
        pid_dir.mkdir(parents=True, exist_ok=True)
        name = f"r{int(row['risk_rank']):04d}_s{float(row['risk_score']):.4f}_{src.name}"
        dst = pid_dir / name
        try:
            dst.write_bytes(src.read_bytes())
            copied += 1
        except OSError:
            continue
    return copied


def build_odd_seed_rows(rows, pid_to_paths, path_to_feat, margin_threshold, max_rows):
    seed_rows = []
    for row in rows[: max_rows]:
        anchor = row["full_path"]
        pid = int(row["pid"])
        if anchor not in path_to_feat:
            continue
        pool = [p for p in pid_to_paths.get(pid, []) if p != anchor and p in path_to_feat]
        if len(pool) < 2:
            continue
        a_feat = path_to_feat[anchor]
        feats = np.stack([path_to_feat[p] for p in pool], axis=0)
        sims = feats @ a_feat
        # same candidates: most similar same-ID images
        top_idx = np.argsort(-sims)
        same_a = pool[int(top_idx[0])]
        same_b = pool[int(top_idx[1])]
        sim_odd_a = float(np.dot(path_to_feat[same_a], a_feat))
        sim_odd_b = float(np.dot(path_to_feat[same_b], a_feat))
        sim_same = float(np.dot(path_to_feat[same_a], path_to_feat[same_b]))
        margin = sim_same - max(sim_odd_a, sim_odd_b)
        seed_rows.append(
            {
                "pid": pid,
                "anchor_path": anchor,
                "same_a_path": same_a,
                "same_b_path": same_b,
                "sim_same_pair": sim_same,
                "sim_anchor_same_a": sim_odd_a,
                "sim_anchor_same_b": sim_odd_b,
                "margin": margin,
                "pass_margin": int(margin >= margin_threshold),
                "risk_rank": int(row["risk_rank"]),
                "risk_score": float(row["risk_score"]),
            }
        )
    seed_rows.sort(key=lambda x: (0 if x["pass_margin"] == 1 else 1, -x["risk_score"], -x["margin"]))
    return seed_rows


def main():
    parser = argparse.ArgumentParser(description="Rank likely view-change hard samples by retrieval error frequency.")
    parser.add_argument("--data-path", required=True, type=str, help="DN348 root path")
    parser.add_argument("--train-day-list", required=True, type=str, help="train_list_day.txt path")
    parser.add_argument("--train-night-list", required=True, type=str, help="train_list_night.txt path")
    parser.add_argument("--resume", required=True, type=str, help="checkpoint (.t)")
    parser.add_argument("--arch", default="resnet50", type=str)
    parser.add_argument("--method", default="agw", choices=["base", "agw"])
    parser.add_argument("--feature-type", default="fc", choices=["fc", "pool"])
    parser.add_argument("--direction", default="both", choices=["day2night", "night2day", "both"])
    parser.add_argument("--odd-csv", default=None, type=str, help="optional odd_images.csv for severity prior")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument("--topk-wrong", default=5, type=int, help="count wrong gallery exposure in top-k")
    parser.add_argument("--output-dir", default="odd_mining_train_only", type=str)
    parser.add_argument("--topn", default=500, type=int, help="save top-n risk samples")
    parser.add_argument("--copy-risk-images", action="store_true", help="copy top risky images for manual review")
    parser.add_argument("--copy-limit", default=400, type=int, help="max copied risk images")
    parser.add_argument("--copy-min-score", default=0.0, type=float, help="min risk score for copying")
    parser.add_argument("--wrong-confuser-thr", default=30, type=int, help="bucket threshold for confuser type")
    parser.add_argument("--export-odd-seed", action="store_true", help="export same-ID odd training seeds from risky anchors")
    parser.add_argument("--odd-seed-max", default=1000, type=int, help="max anchors used for odd seed export")
    parser.add_argument("--odd-seed-margin", default=0.05, type=float, help="margin threshold for odd seed confidence")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    if not os.path.isfile(args.resume):
        raise FileNotFoundError(f"checkpoint not found: {args.resume}")
    checkpoint = torch.load(args.resume, map_location="cpu")
    state_dict = checkpoint["net"] if isinstance(checkpoint, dict) and "net" in checkpoint else checkpoint
    net = build_model(args.arch, args.method, state_dict)
    net.to(device)

    day_records = parse_train_list(args.data_path, args.train_day_list, "day")
    night_records = parse_train_list(args.data_path, args.train_night_list, "night")
    print(f"[info] day records={len(day_records)} night records={len(night_records)}")

    print("[info] extracting day features...")
    day_feats, day_pids, day_paths = extract_features(
        net, day_records, args.feature_type, modal_mode=1, batch_size=args.batch_size, workers=args.workers, device=device
    )
    print("[info] extracting night features...")
    night_feats, night_pids, night_paths = extract_features(
        net, night_records, args.feature_type, modal_mode=2, batch_size=args.batch_size, workers=args.workers, device=device
    )
    all_feats = np.concatenate([day_feats, night_feats], axis=0)
    all_feats = all_feats / (np.linalg.norm(all_feats, axis=1, keepdims=True) + 1e-12)
    all_paths_order = day_paths + night_paths
    all_pids_order = np.concatenate([day_pids, night_pids], axis=0)
    path_to_feat = {os.path.normpath(p): all_feats[i] for i, p in enumerate(all_paths_order)}
    pid_to_paths = defaultdict(list)
    for p, pid in zip(all_paths_order, all_pids_order):
        pid_to_paths[int(pid)].append(os.path.normpath(p))

    stats = defaultdict(lambda: defaultdict(float))
    if args.direction in ("day2night", "both"):
        print("[info] ranking day->night for error statistics...")
        update_error_stats(stats, day_feats, day_pids, day_paths, night_feats, night_pids, night_paths, args.topk_wrong)
    if args.direction in ("night2day", "both"):
        print("[info] ranking night->day for error statistics...")
        update_error_stats(stats, night_feats, night_pids, night_paths, day_feats, day_pids, day_paths, args.topk_wrong)

    sev_by_full, sev_by_modal_rel = load_odd_severity(args.odd_csv)
    all_paths = set(day_paths) | set(night_paths)
    rows = []
    matched_by_full = 0
    matched_by_modal_rel = 0
    for p in all_paths:
        s = stats[p]
        query_count = int(s.get("query_count", 0))
        fail_count = int(s.get("query_top1_fail", 0))
        wrong_match = int(s.get("as_wrong_match", 0))
        avg_best_rank = float(s.get("sum_best_pos_rank", 0.0) / query_count) if query_count > 0 else 0.0
        p_norm = canonicalize_path(p)
        path_norm = p.replace("\\", "/")
        if "/day/" in path_norm:
            modal = "day"
            rel = path_norm.split("/day/", 1)[1]
        elif "/night/" in path_norm:
            modal = "night"
            rel = path_norm.split("/night/", 1)[1]
        else:
            modal = ""
            rel = ""
        sev = ""
        if p_norm in sev_by_full:
            sev = sev_by_full[p_norm]
            matched_by_full += 1
        elif modal and rel and (modal, rel) in sev_by_modal_rel:
            sev = sev_by_modal_rel[(modal, rel)]
            matched_by_modal_rel += 1
        sev_score = 2.0 if sev == "severe" else (1.0 if sev == "moderate" else 0.0)
        rows.append(
            {
                "full_path": p,
                "modal": modal,
                "pid": int(Path(p).parent.name) if Path(p).parent.name.isdigit() else -1,
                "query_count": query_count,
                "query_top1_fail": fail_count,
                "as_wrong_match_topk": wrong_match,
                "avg_best_pos_rank": avg_best_rank,
                "severity_prior": sev,
                "severity_score": sev_score,
            }
        )
    total_prior_hits = matched_by_full + matched_by_modal_rel
    if args.odd_csv:
        print(
            f"[info] severity prior matched rows: {total_prior_hits}/{len(rows)} "
            f"(full_path={matched_by_full}, modal_rel={matched_by_modal_rel})"
        )

    fail_norm = normalize_column([r["query_top1_fail"] for r in rows])
    wrong_norm = normalize_column([r["as_wrong_match_topk"] for r in rows])
    rank_norm = normalize_column([max(0.0, r["avg_best_pos_rank"] - 1.0) for r in rows])
    sev_norm = normalize_column([r["severity_score"] for r in rows])

    for i, r in enumerate(rows):
        risk = 0.45 * fail_norm[i] + 0.30 * wrong_norm[i] + 0.15 * rank_norm[i] + 0.10 * sev_norm[i]
        r["risk_score"] = float(risk)

    rows.sort(key=lambda x: x["risk_score"], reverse=True)
    for idx, r in enumerate(rows, start=1):
        r["risk_rank"] = idx

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "risk_ranked_images.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "risk_rank",
                "risk_score",
                "full_path",
                "modal",
                "pid",
                "query_count",
                "query_top1_fail",
                "as_wrong_match_topk",
                "avg_best_pos_rank",
                "severity_prior",
                "severity_score",
            ],
        )
        writer.writeheader()
        for r in rows[: max(1, args.topn)]:
            writer.writerow(r)

    print(f"[done] ranked rows written: {min(len(rows), max(1, args.topn))} -> {out_csv}")

    top_rows = rows[: max(1, args.topn)]
    if args.copy_risk_images:
        copied = copy_risk_images(
            top_rows,
            args.output_dir,
            copy_limit=max(1, args.copy_limit),
            min_score=args.copy_min_score,
            wrong_confuser_thr=max(1, args.wrong_confuser_thr),
        )
        print(f"[done] copied risk images: {copied} -> {Path(args.output_dir) / 'risk_images'}")

    if args.export_odd_seed:
        seed_rows = build_odd_seed_rows(
            top_rows,
            pid_to_paths=pid_to_paths,
            path_to_feat=path_to_feat,
            margin_threshold=args.odd_seed_margin,
            max_rows=max(1, args.odd_seed_max),
        )
        seed_csv = Path(args.output_dir) / "risk_anchor_odd_seed.csv"
        with open(seed_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "risk_rank",
                    "risk_score",
                    "pid",
                    "anchor_path",
                    "same_a_path",
                    "same_b_path",
                    "sim_same_pair",
                    "sim_anchor_same_a",
                    "sim_anchor_same_b",
                    "margin",
                    "pass_margin",
                ],
            )
            writer.writeheader()
            for r in seed_rows:
                writer.writerow(r)
        pass_n = sum(1 for r in seed_rows if int(r["pass_margin"]) == 1)
        print(f"[done] odd seed rows: {len(seed_rows)} (pass_margin={pass_n}) -> {seed_csv}")


if __name__ == "__main__":
    main()
