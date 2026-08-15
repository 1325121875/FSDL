from __future__ import print_function

import argparse
import csv
import itertools
import os
import shutil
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


class TrainImageDataset(data.Dataset):
    def __init__(self, records, selected_indices, img_size=(256, 256)):
        self.records = records
        self.selected_indices = selected_indices
        self.img_size = img_size
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.selected_indices)

    def __getitem__(self, idx):
        rec_idx = self.selected_indices[idx]
        rec = self.records[rec_idx]
        with Image.open(rec["full_path"]) as img:
            img = img.convert("RGB")
            img = img.resize(self.img_size, ResizeFilter)
            raw = np.array(img, dtype=np.uint8)
        tensor = self.transform(Image.fromarray(raw))
        raw_tensor = torch.from_numpy(raw)
        return tensor, raw_tensor, rec_idx


def parse_train_list(data_path, modal, list_path=None):
    if list_path is None:
        list_path = os.path.join(data_path, "train_test_split", f"train_list_{modal}.txt")
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"Missing train list: {list_path}")
    print(f"[info] using train list ({modal}): {list_path}")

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
    # Avoid downloading ImageNet weights when constructing the net for feature extraction.
    model_lib.resnet50 = lambda pretrained=True, **kwargs: resnet_lib.resnet50(pretrained=False, **kwargs)
    model_lib.resnet18 = lambda pretrained=True, **kwargs: resnet_lib.resnet18(pretrained=False, **kwargs)

    class_num = infer_num_classes(state_dict)
    net = model_lib.embed_net(
        class_num,
        no_local="on" if method == "agw" else "off",
        gm_pool="on" if method == "agw" else "off",
        arch=arch,
    )
    missing, unexpected = net.load_state_dict(strip_module_prefix(state_dict), strict=False)
    if missing:
        print(f"[warn] missing keys: {len(missing)}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)}")
    return net


def extract_features(net, records, modal, feature_type, batch_size, workers, device):
    selected_indices = [i for i, rec in enumerate(records) if rec["modal"] == modal]
    if not selected_indices:
        return {}

    dataset = TrainImageDataset(records, selected_indices)
    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    feature_dict = {}
    mode = 1 if modal == "day" else 2

    net.eval()
    with torch.no_grad():
        for imgs, raws, rec_indices in loader:
            imgs = imgs.to(device, non_blocking=True)
            raws = raws.to(device, non_blocking=True)
            feat_pool, feat_fc = net(imgs, raws, imgs, raws, mode)
            feats = feat_fc if feature_type == "fc" else feat_pool
            feats = feats.detach().cpu().numpy()
            rec_indices = rec_indices.numpy().tolist()
            for idx, feat in zip(rec_indices, feats):
                feature_dict[idx] = feat.astype(np.float32)
    return feature_dict


def l2_normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norm


def mine_candidates(
    records,
    feature_dict,
    min_samples,
    odd_per_id,
    pairs_per_id,
    high_quantile,
    low_quantile,
    margin_threshold,
    max_quadruplets_per_group,
):
    by_pid = defaultdict(list)
    for idx, rec in enumerate(records):
        if idx in feature_dict:
            # Keep day/night separated even when modal=both to avoid illumination bias.
            by_pid[(rec["pid"], rec["modal"])].append(idx)

    odd_rows = []
    pair_rows = []
    quadruplet_rows = []

    for (pid, modal), idxs in by_pid.items():
        if len(idxs) < max(min_samples, 4):
            continue
        feats = np.stack([feature_dict[i] for i in idxs], axis=0)
        feats = l2_normalize(feats)
        sim = feats @ feats.T
        triu_i, triu_j = np.triu_indices(len(idxs), k=1)
        if triu_i.size == 0:
            continue
        pair_sims = sim[triu_i, triu_j]
        high_thr = float(np.quantile(pair_sims, high_quantile))
        low_thr = float(np.quantile(pair_sims, low_quantile))

        sim_no_diag = sim.copy()
        np.fill_diagonal(sim_no_diag, np.nan)
        mean_sim = np.nanmean(sim_no_diag, axis=1)
        order_low_mean = np.argsort(mean_sim)

        # Low-sim pairs for visual inspection / error pattern mining.
        pair_order = np.argsort(pair_sims)
        take_pair = min(pairs_per_id, len(pair_order))
        for n in range(take_pair):
            p = pair_order[n]
            ia = idxs[int(triu_i[p])]
            ib = idxs[int(triu_j[p])]
            ra = records[ia]
            rb = records[ib]
            pair_rows.append(
                {
                    "pid": pid,
                    "modal_group": modal,
                    "cosine": float(pair_sims[p]),
                    "low_quantile_thr": low_thr,
                    "high_quantile_thr": high_thr,
                    "modal_a": ra["modal"],
                    "rel_path_a": ra["rel_path"],
                    "full_path_a": ra["full_path"],
                    "modal_b": rb["modal"],
                    "rel_path_b": rb["rel_path"],
                    "full_path_b": rb["full_path"],
                }
            )

        # Build high-confidence odd-one quadruplets: 3 similar + 1 dissimilar.
        # local index: odd candidate k; same triple: (i, j, m)
        best_margin_by_odd = {}
        quadruplet_candidates = []
        n_local = len(idxs)
        for odd_k in range(n_local):
            others = [x for x in range(n_local) if x != odd_k]
            for i, j, m in itertools.combinations(others, 3):
                sim_ij = float(sim[i, j])
                sim_im = float(sim[i, m])
                sim_jm = float(sim[j, m])
                sim_same_min = min(sim_ij, sim_im, sim_jm)
                sim_ki = float(sim[odd_k, i])
                sim_kj = float(sim[odd_k, j])
                sim_km = float(sim[odd_k, m])
                sim_odd_max = max(sim_ki, sim_kj, sim_km)
                if sim_same_min < high_thr:
                    continue
                if sim_odd_max > low_thr:
                    continue
                margin = sim_same_min - sim_odd_max
                if margin < margin_threshold:
                    continue
                quadruplet_candidates.append(
                    (
                        margin,
                        odd_k,
                        i,
                        j,
                        m,
                        sim_ij,
                        sim_im,
                        sim_jm,
                        sim_ki,
                        sim_kj,
                        sim_km,
                        sim_same_min,
                        sim_odd_max,
                    )
                )
                prev = best_margin_by_odd.get(odd_k, -1e9)
                if margin > prev:
                    best_margin_by_odd[odd_k] = margin

        quadruplet_candidates.sort(key=lambda x: x[0], reverse=True)
        keep_quadruplet = min(max_quadruplets_per_group, len(quadruplet_candidates))
        for rank, tup in enumerate(quadruplet_candidates[:keep_quadruplet], start=1):
            margin, odd_k, i, j, m, sim_ij, sim_im, sim_jm, sim_ki, sim_kj, sim_km, sim_same_min, sim_odd_max = tup
            rec_odd = records[idxs[odd_k]]
            rec_a = records[idxs[i]]
            rec_b = records[idxs[j]]
            rec_c = records[idxs[m]]
            quadruplet_rows.append(
                {
                    "pid": pid,
                    "modal_group": modal,
                    "rank_in_group": rank,
                    "margin": float(margin),
                    "low_quantile_thr": low_thr,
                    "high_quantile_thr": high_thr,
                    "sim_same_ab": float(sim_ij),
                    "sim_same_ac": float(sim_im),
                    "sim_same_bc": float(sim_jm),
                    "sim_same_min": float(sim_same_min),
                    "sim_odd_max": float(sim_odd_max),
                    "sim_odd_a": float(sim_ki),
                    "sim_odd_b": float(sim_kj),
                    "sim_odd_c": float(sim_km),
                    "odd_path": rec_odd["rel_path"],
                    "odd_full_path": rec_odd["full_path"],
                    "same_a_path": rec_a["rel_path"],
                    "same_a_full_path": rec_a["full_path"],
                    "same_b_path": rec_b["rel_path"],
                    "same_b_full_path": rec_b["full_path"],
                    "same_c_path": rec_c["rel_path"],
                    "same_c_full_path": rec_c["full_path"],
                }
            )

        # Select suspicious images per ID/group with confidence preference.
        odd_candidates = []
        for local_idx in order_low_mean:
            rec_idx = idxs[local_idx]
            rec = records[rec_idx]
            best_margin = best_margin_by_odd.get(local_idx, float("nan"))
            has_conf = bool(np.isfinite(best_margin) and best_margin >= margin_threshold)
            odd_candidates.append(
                {
                    "pid": pid,
                    "modal_group": modal,
                    "num_samples_pid": len(idxs),
                    "mean_cosine_to_same_id": float(mean_sim[local_idx]),
                    "best_tuple_margin": float(best_margin) if np.isfinite(best_margin) else "",
                    "passed_confidence": int(has_conf),
                    "low_quantile_thr": low_thr,
                    "high_quantile_thr": high_thr,
                    "modal": rec["modal"],
                    "rel_path": rec["rel_path"],
                    "full_path": rec["full_path"],
                }
            )
        odd_candidates.sort(key=lambda x: (0 if x["passed_confidence"] == 1 else 1, x["mean_cosine_to_same_id"]))
        take_odd = min(odd_per_id, len(odd_candidates))
        for rank, row in enumerate(odd_candidates[:take_odd], start=1):
            row["rank_in_pid"] = rank
            odd_rows.append(row)

    odd_rows.sort(key=lambda x: (0 if x["passed_confidence"] == 1 else 1, x["mean_cosine_to_same_id"]))
    pair_rows.sort(key=lambda x: x["cosine"])
    quadruplet_rows.sort(key=lambda x: x["margin"], reverse=True)
    return odd_rows, pair_rows, quadruplet_rows


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def copy_odd_images(odd_rows, output_dir, copy_limit):
    dst_root = Path(output_dir) / "odd_images"
    dst_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in odd_rows:
        if copied >= copy_limit:
            break
        pid_dir = dst_root / f"pid_{row['pid']:05d}"
        pid_dir.mkdir(parents=True, exist_ok=True)
        src = Path(row["full_path"])
        dst_name = f"rank{row['rank_in_pid']:02d}_{row['modal']}_{src.name}"
        dst = pid_dir / dst_name
        try:
            shutil.copy2(src, dst)
            copied += 1
        except OSError:
            continue
    return copied


def main():
    parser = argparse.ArgumentParser(description="Mine suspicious same-ID low-cosine images for odd-one orientation.")
    parser.add_argument("--data-path", required=True, type=str, help="DN348 root path")
    parser.add_argument(
        "--train-day-list",
        default=None,
        type=str,
        help="optional absolute path to train_list_day.txt",
    )
    parser.add_argument(
        "--train-night-list",
        default=None,
        type=str,
        help="optional absolute path to train_list_night.txt",
    )
    parser.add_argument("--resume", required=True, type=str, help="checkpoint path (.t)")
    parser.add_argument("--arch", default="resnet50", type=str, help="resnet18 or resnet50")
    parser.add_argument("--method", default="agw", choices=["base", "agw"], help="model method")
    parser.add_argument("--feature-type", default="fc", choices=["fc", "pool"], help="feature for cosine mining")
    parser.add_argument("--modal", default="both", choices=["day", "night", "both"], help="which train modal(s) to mine")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--gpu", default="0", type=str, help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--min-samples-per-id", default=4, type=int)
    parser.add_argument("--odd-per-id", default=2, type=int, help="low-sim image count to keep per ID")     #odd候选两个参数
    parser.add_argument("--pairs-per-id", default=3, type=int, help="low-sim pair count to keep per ID")
    parser.add_argument("--high-quantile", default=0.8, type=float, help="same-view candidate quantile")    #余弦相似度前20%的图像对被视为同ID的高相似度候选对
    parser.add_argument("--low-quantile", default=0.2, type=float, help="odd-view candidate quantile")      #余弦相似度后20%的图像对被视为异View的低相似度候选对
    parser.add_argument("--margin-threshold", default=0.05, type=float, help="confidence margin for odd-one quadruplets")
    parser.add_argument("--max-quadruplets-per-group", default=16, type=int, help="max confident quadruplets per pid/modal")
    parser.add_argument("--output-dir", default="odd_mining", type=str) 
    parser.add_argument("--copy-odd-images", action="store_true")
    parser.add_argument("--copy-limit", default=9999, type=int)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    ckpt_path = args.resume
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["net"] if isinstance(checkpoint, dict) and "net" in checkpoint else checkpoint
    net = build_model(args.arch, args.method, state_dict)
    net.to(device)

    records = []
    if args.modal in ("day", "both"):
        records.extend(parse_train_list(args.data_path, "day", list_path=args.train_day_list))
    if args.modal in ("night", "both"):
        records.extend(parse_train_list(args.data_path, "night", list_path=args.train_night_list))
    if not records:
        raise RuntimeError("no valid training records found")
    print(f"[info] records: {len(records)} (modal={args.modal})")

    feature_dict = {}
    if args.modal in ("day", "both"):
        print("[info] extracting day features...")
        feature_dict.update(
            extract_features(
                net, records, "day", args.feature_type, args.batch_size, args.workers, device
            )
        )
    if args.modal in ("night", "both"):
        print("[info] extracting night features...")
        feature_dict.update(
            extract_features(
                net, records, "night", args.feature_type, args.batch_size, args.workers, device
            )
        )
    print(f"[info] extracted features: {len(feature_dict)}")

    if not (0.0 < args.low_quantile < args.high_quantile < 1.0):
        raise ValueError("require 0 < low-quantile < high-quantile < 1")

    odd_rows, pair_rows, quadruplet_rows = mine_candidates(
        records,
        feature_dict,
        min_samples=args.min_samples_per_id,
        odd_per_id=args.odd_per_id,
        pairs_per_id=args.pairs_per_id,
        high_quantile=args.high_quantile,
        low_quantile=args.low_quantile,
        margin_threshold=args.margin_threshold,
        max_quadruplets_per_group=args.max_quadruplets_per_group,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    odd_csv = out_dir / "odd_images.csv"
    pair_csv = out_dir / "low_sim_pairs.csv"
    quadruplet_csv = out_dir / "confident_quadruplets.csv"
    write_csv(
        odd_csv,
        odd_rows,
        [
            "pid",
            "modal_group",
            "rank_in_pid",
            "num_samples_pid",
            "mean_cosine_to_same_id",
            "best_tuple_margin",
            "passed_confidence",
            "low_quantile_thr",
            "high_quantile_thr",
            "modal",
            "rel_path",
            "full_path",
        ],
    )
    write_csv(
        pair_csv,
        pair_rows,
        [
            "pid",
            "modal_group",
            "cosine",
            "low_quantile_thr",
            "high_quantile_thr",
            "modal_a",
            "rel_path_a",
            "full_path_a",
            "modal_b",
            "rel_path_b",
            "full_path_b",
        ],
    )
    write_csv(
        quadruplet_csv,
        quadruplet_rows,
        [
            "pid",
            "modal_group",
            "rank_in_group",
            "margin",
            "low_quantile_thr",
            "high_quantile_thr",
            "sim_same_ab",
            "sim_same_ac",
            "sim_same_bc",
            "sim_same_min",
            "sim_odd_max",
            "sim_odd_a",
            "sim_odd_b",
            "sim_odd_c",
            "odd_path",
            "odd_full_path",
            "same_a_path",
            "same_a_full_path",
            "same_b_path",
            "same_b_full_path",
            "same_c_path",
            "same_c_full_path",
        ],
    )

    copied = 0
    if args.copy_odd_images and odd_rows:
        copied = copy_odd_images(odd_rows, out_dir, args.copy_limit)

    print(f"[done] odd rows: {len(odd_rows)} -> {odd_csv}")
    print(f"[done] low-sim pairs: {len(pair_rows)} -> {pair_csv}")
    print(f"[done] confident quadruplets: {len(quadruplet_rows)} -> {quadruplet_csv}")
    if args.copy_odd_images:
        print(f"[done] copied odd images: {copied}")


if __name__ == "__main__":
    main()
