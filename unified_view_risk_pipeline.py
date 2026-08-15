from __future__ import print_function

import argparse
import csv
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


def norm_path(p):
    return os.path.realpath(os.path.normpath(os.path.abspath(os.path.expanduser(p))))


def to_int(v, d=0):
    try:
        return int(v)
    except Exception:
        return d


class TrainListDataset(data.Dataset):
    def __init__(self, records, img_size=(256, 256)):
        self.records = records
        self.img_size = img_size
        self.tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        with Image.open(r["full_path"]) as img:
            img = img.convert("RGB")
            img = img.resize(self.img_size, ResizeFilter)
            raw = np.array(img, dtype=np.uint8)
        x = self.tf(Image.fromarray(raw))
        raw_t = torch.from_numpy(raw)
        return x, raw_t, idx


def parse_train_list(data_path, list_path, modal):
    list_path = norm_path(list_path)
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"train list not found: {list_path}")
    print(f"[info] using {modal} list: {list_path}")

    rows = []
    with open(list_path, "rt", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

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
            full = os.path.join(data_path, rel_norm)
        else:
            full = os.path.join(data_path, modal, rel_norm)
        full = norm_path(full)
        if not os.path.isfile(full):
            continue

        rows.append(
            {
                "pid": pid,
                "modal": modal,
                "rel_path": rel_norm,
                "full_path": full,
            }
        )
    return rows


def infer_num_classes(state_dict, default=200):
    for k in ("classifier.weight", "module.classifier.weight"):
        if k in state_dict:
            return int(state_dict[k].shape[0])
    return default


def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    out = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            out[k[7:]] = v
        else:
            out[k] = v
    return out


def build_model(arch, method, state_dict):
    # Prevent downloading imagenet weights when running analysis pipeline.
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
    ds = TrainListDataset(records)
    dl = data.DataLoader(
        ds,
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
        for imgs, raws, idxs in dl:
            imgs = imgs.to(device, non_blocking=True)
            raws = raws.to(device, non_blocking=True)
            feat_pool, feat_fc = net(imgs, raws, imgs, raws, modal_mode)
            batch = feat_fc if feature_type == "fc" else feat_pool
            batch = batch.detach().cpu().numpy().astype(np.float32)
            idxs = idxs.numpy()
            feats[idxs] = batch

    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    return feats, pids, paths


def update_retrieval_stats(stats, q_feats, q_pids, q_paths, g_feats, g_pids, g_paths, topk_wrong):
    sim = q_feats @ g_feats.T
    for qi in range(sim.shape[0]):
        order = np.argsort(-sim[qi])
        pos_mask = (g_pids[order] == q_pids[qi])
        if not np.any(pos_mask):
            continue
        best_rank = int(np.where(pos_mask)[0][0]) + 1
        qpath = q_paths[qi]
        st = stats[qpath]
        st["query_count"] += 1
        st["query_top1_fail"] += int(best_rank > 1)
        st["sum_best_pos_rank"] += best_rank

        wrong = 0
        for gi in order:
            if g_pids[gi] == q_pids[qi]:
                continue
            gpath = g_paths[gi]
            stats[gpath]["as_wrong_match_topk"] += 1
            wrong += 1
            if wrong >= topk_wrong:
                break


def compute_view_evidence(records, feats):
    by_group = defaultdict(list)
    for i, r in enumerate(records):
        by_group[(r["pid"], r["modal"])].append(i)

    out = {}
    for (pid, modal), idxs in by_group.items():
        group_size = len(idxs)
        if group_size < 3:
            for i in idxs:
                out[records[i]["full_path"]] = {
                    "group_size": group_size,
                    "mean_sim_same_id": 0.0,
                    "odd_margin": 0.0,
                    "same_a_path": "",
                    "same_b_path": "",
                }
            continue

        gfeats = feats[idxs]
        sim = gfeats @ gfeats.T
        np.fill_diagonal(sim, np.nan)

        for local_i, global_i in enumerate(idxs):
            others = [j for j in range(group_size) if j != local_i]
            # choose the pair among "others" with highest mutual similarity
            best_pair = None
            best_same = -1e9
            for a in range(len(others)):
                for b in range(a + 1, len(others)):
                    ja = others[a]
                    jb = others[b]
                    s = float(sim[ja, jb])
                    if s > best_same:
                        best_same = s
                        best_pair = (ja, jb)

            if best_pair is None:
                margin = 0.0
                same_a_path, same_b_path = "", ""
            else:
                ja, jb = best_pair
                s_ia = float(sim[local_i, ja])
                s_ib = float(sim[local_i, jb])
                margin = best_same - max(s_ia, s_ib)
                same_a_path = records[idxs[ja]]["full_path"]
                same_b_path = records[idxs[jb]]["full_path"]

            mean_sim = float(np.nanmean(sim[local_i]))
            out[records[global_i]["full_path"]] = {
                "group_size": group_size,
                "mean_sim_same_id": mean_sim,
                "odd_margin": max(0.0, margin),
                "same_a_path": same_a_path,
                "same_b_path": same_b_path,
            }
    return out


def norm01(vals):
    arr = np.asarray(vals, dtype=np.float32)
    vmax = float(arr.max()) if arr.size else 0.0
    if vmax <= 1e-12:
        return np.zeros_like(arr)
    return arr / vmax


def copy_top_images(rows, output_dir, copy_limit):
    if copy_limit <= 0:
        return 0
    dst_root = Path(output_dir) / "view_risk_images"
    dst_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for r in rows:
        if copied >= copy_limit:
            break
        src = Path(r["full_path"])
        if not src.is_file():
            continue
        level = r["risk_level"]
        pid_dir = dst_root / level / f"pid_{to_int(r['pid']):05d}"
        pid_dir.mkdir(parents=True, exist_ok=True)
        dst = pid_dir / f"rank{to_int(r['final_rank']):04d}_{src.name}"
        try:
            shutil.copy2(src, dst)
            copied += 1
        except OSError:
            continue
    return copied


def main():
    parser = argparse.ArgumentParser(
        description="Unified pipeline: retrieval risk + view-change evidence in one run."
    )
    parser.add_argument("--data-path", required=True, type=str, help="DN348 root path")
    parser.add_argument("--train-day-list", required=True, type=str, help="train_list_day.txt")
    parser.add_argument("--train-night-list", required=True, type=str, help="train_list_night.txt")
    parser.add_argument("--resume", required=True, type=str, help="checkpoint (.t)")
    parser.add_argument("--arch", default="resnet50", type=str)
    parser.add_argument("--method", default="agw", choices=["base", "agw"])
    parser.add_argument("--feature-type", default="fc", choices=["fc", "pool"])
    parser.add_argument("--direction", default="both", choices=["day2night", "night2day", "both"])
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--gpu", default="0", type=str)
    parser.add_argument("--topk-wrong", default=5, type=int, help="negative exposure top-k")
    parser.add_argument("--alpha-risk", default=0.6, type=float, help="weight for retrieval risk in final score")
    parser.add_argument("--odd-margin-min", default=0.05, type=float, help="confidence threshold for odd seed export")
    parser.add_argument("--topn", default=1000, type=int, help="max rows written")
    parser.add_argument("--output-dir", default="view_risk_unified", type=str)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument("--copy-limit", default=300, type=int)
    args = parser.parse_args()

    if not (0.0 <= args.alpha_risk <= 1.0):
        raise ValueError("alpha-risk must be in [0, 1]")

    data_path = norm_path(args.data_path)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    ckpt_path = norm_path(args.resume)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    net = build_model(args.arch, args.method, state_dict).to(device)

    day_records = parse_train_list(data_path, args.train_day_list, "day")
    night_records = parse_train_list(data_path, args.train_night_list, "night")
    print(f"[info] records: day={len(day_records)} night={len(night_records)}")

    print("[info] extracting day features...")
    day_feats, day_pids, day_paths = extract_features(
        net, day_records, args.feature_type, modal_mode=1, batch_size=args.batch_size, workers=args.workers, device=device
    )
    print("[info] extracting night features...")
    night_feats, night_pids, night_paths = extract_features(
        net, night_records, args.feature_type, modal_mode=2, batch_size=args.batch_size, workers=args.workers, device=device
    )

    stats = defaultdict(lambda: defaultdict(float))
    if args.direction in ("day2night", "both"):
        print("[info] retrieval stats: day -> night")
        update_retrieval_stats(stats, day_feats, day_pids, day_paths, night_feats, night_pids, night_paths, args.topk_wrong)
    if args.direction in ("night2day", "both"):
        print("[info] retrieval stats: night -> day")
        update_retrieval_stats(stats, night_feats, night_pids, night_paths, day_feats, day_pids, day_paths, args.topk_wrong)

    print("[info] computing view evidence in same-ID groups...")
    view_day = compute_view_evidence(day_records, day_feats)
    view_night = compute_view_evidence(night_records, night_feats)
    view_ev = {}
    view_ev.update(view_day)
    view_ev.update(view_night)

    all_records = day_records + night_records
    rows = []
    for r in all_records:
        p = r["full_path"]
        st = stats[p]
        qn = int(st.get("query_count", 0))
        qf = int(st.get("query_top1_fail", 0))
        wrong = int(st.get("as_wrong_match_topk", 0))
        avg_rank = float(st.get("sum_best_pos_rank", 0.0) / qn) if qn > 0 else 0.0
        ve = view_ev.get(
            p,
            {
                "group_size": 0,
                "mean_sim_same_id": 0.0,
                "odd_margin": 0.0,
                "same_a_path": "",
                "same_b_path": "",
            },
        )
        rows.append(
            {
                "full_path": p,
                "rel_path": r["rel_path"],
                "modal": r["modal"],
                "pid": r["pid"],
                "query_count": qn,
                "query_top1_fail": qf,
                "as_wrong_match_topk": wrong,
                "avg_best_pos_rank": avg_rank,
                "group_size": int(ve["group_size"]),
                "mean_sim_same_id": float(ve["mean_sim_same_id"]),
                "odd_margin": float(ve["odd_margin"]),
                "same_a_path": ve["same_a_path"],
                "same_b_path": ve["same_b_path"],
            }
        )

    fail_rate = [float(r["query_top1_fail"]) / max(1, int(r["query_count"])) for r in rows]
    wrong_cnt = [float(r["as_wrong_match_topk"]) for r in rows]
    rank_penalty = [max(0.0, float(r["avg_best_pos_rank"]) - 1.0) for r in rows]
    odd_margin = [max(0.0, float(r["odd_margin"])) for r in rows]
    mean_inv = [max(0.0, 1.0 - float(r["mean_sim_same_id"])) for r in rows]

    fail_n = norm01(fail_rate)
    wrong_n = norm01(wrong_cnt)
    rank_n = norm01(rank_penalty)
    margin_n = norm01(odd_margin)
    mean_inv_n = norm01(mean_inv)

    risk_w = args.alpha_risk
    view_w = 1.0 - risk_w
    for i, r in enumerate(rows):
        retrieval_risk = 0.50 * fail_n[i] + 0.30 * wrong_n[i] + 0.20 * rank_n[i]
        view_risk = 0.70 * margin_n[i] + 0.30 * mean_inv_n[i]
        final_score = risk_w * retrieval_risk + view_w * view_risk
        r["retrieval_risk"] = float(retrieval_risk)
        r["view_risk"] = float(view_risk)
        r["final_score"] = float(final_score)
        r["pass_view_conf"] = int(float(r["odd_margin"]) >= args.odd_margin_min and int(r["group_size"]) >= 3)

    rows.sort(key=lambda x: x["final_score"], reverse=True)
    for i, r in enumerate(rows, start=1):
        r["final_rank"] = i

    scores = np.array([r["final_score"] for r in rows], dtype=np.float32)
    thr_high = float(np.quantile(scores, 0.80)) if len(scores) > 0 else 0.0
    thr_mid = float(np.quantile(scores, 0.50)) if len(scores) > 0 else 0.0
    for r in rows:
        s = float(r["final_score"])
        if s >= thr_high:
            r["risk_level"] = "high"
        elif s >= thr_mid:
            r["risk_level"] = "medium"
        else:
            r["risk_level"] = "low"

    out_dir = Path(norm_path(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    ranked_csv = out_dir / "view_risk_ranked.csv"
    seed_csv = out_dir / "view_odd_seed.csv"

    keep = rows[: max(1, args.topn)]
    with open(ranked_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "final_rank",
                "final_score",
                "risk_level",
                "retrieval_risk",
                "view_risk",
                "pid",
                "modal",
                "full_path",
                "rel_path",
                "query_count",
                "query_top1_fail",
                "as_wrong_match_topk",
                "avg_best_pos_rank",
                "group_size",
                "mean_sim_same_id",
                "odd_margin",
                "pass_view_conf",
                "same_a_path",
                "same_b_path",
            ],
        )
        writer.writeheader()
        for r in keep:
            writer.writerow(r)

    seed_rows = [r for r in keep if int(r["pass_view_conf"]) == 1]
    with open(seed_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "final_rank",
                "final_score",
                "pid",
                "modal",
                "anchor_path",
                "same_a_path",
                "same_b_path",
                "odd_margin",
                "mean_sim_same_id",
            ],
        )
        writer.writeheader()
        for r in seed_rows:
            writer.writerow(
                {
                    "final_rank": r["final_rank"],
                    "final_score": r["final_score"],
                    "pid": r["pid"],
                    "modal": r["modal"],
                    "anchor_path": r["full_path"],
                    "same_a_path": r["same_a_path"],
                    "same_b_path": r["same_b_path"],
                    "odd_margin": r["odd_margin"],
                    "mean_sim_same_id": r["mean_sim_same_id"],
                }
            )

    print(f"[done] ranked rows: {len(keep)} -> {ranked_csv}")
    print(f"[done] odd seed rows: {len(seed_rows)} -> {seed_csv}")

    if args.copy_images:
        copied = copy_top_images(keep, out_dir, copy_limit=max(1, args.copy_limit))
        print(f"[done] copied images: {copied} -> {out_dir / 'view_risk_images'}")


if __name__ == "__main__":
    main()
