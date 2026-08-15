from __future__ import print_function

import argparse
import csv
import os
import shutil
from pathlib import Path


def to_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def to_int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def normalize_path(p):
    return os.path.normpath(os.path.abspath(os.path.expanduser(p)))


def load_risk_rows(risk_csv):
    rows = {}
    with open(risk_csv, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            p = normalize_path(r.get("full_path", ""))
            if not p:
                continue
            r["_norm_full_path"] = p
            rows[p] = r
    return rows


def load_best_seed_per_anchor(seed_csv, margin_min):
    best = {}
    with open(seed_csv, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for s in reader:
            anchor = normalize_path(s.get("anchor_path", ""))
            if not anchor:
                continue
            pass_margin = to_int(s.get("pass_margin", "0"), 0)
            margin = to_float(s.get("margin", "0"), 0.0)
            if pass_margin != 1:
                continue
            if margin < margin_min:
                continue
            prev = best.get(anchor)
            if prev is None or margin > to_float(prev.get("margin", "0"), 0.0):
                s["_norm_anchor_path"] = anchor
                best[anchor] = s
    return best


def should_keep(risk_row, seed_row, risk_min, require_fail_or_confuser, confuser_thr):
    risk_score = to_float(risk_row.get("risk_score", "0"), 0.0)
    if risk_score < risk_min:
        return False
    if not require_fail_or_confuser:
        return True
    qfail = to_int(risk_row.get("query_top1_fail", "0"), 0)
    wrong = to_int(risk_row.get("as_wrong_match_topk", "0"), 0)
    return qfail > 0 or wrong >= confuser_thr


def maybe_copy_images(filtered_rows, output_dir, copy_limit):
    if copy_limit <= 0:
        return 0
    dst_root = Path(output_dir) / "view_risk_only_images"
    dst_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in filtered_rows:
        if copied >= copy_limit:
            break
        src = Path(row["full_path"])
        if not src.is_file():
            continue
        pid = to_int(row.get("pid", "-1"), -1)
        pid_dir = dst_root / f"pid_{pid:05d}"
        pid_dir.mkdir(parents=True, exist_ok=True)
        name = f"r{to_int(row.get('risk_rank','0')):04d}_m{to_float(row.get('margin','0')):.3f}_{src.name}"
        dst = pid_dir / name
        try:
            shutil.copy2(src, dst)
            copied += 1
        except OSError:
            continue
    return copied


def main():
    parser = argparse.ArgumentParser(
        description="Filter high-risk images likely caused by view change using risk + odd-seed margin."
    )
    parser.add_argument("--risk-csv", required=True, type=str, help="path to risk_ranked_images.csv")
    parser.add_argument("--seed-csv", required=True, type=str, help="path to risk_anchor_odd_seed.csv")
    parser.add_argument("--output-csv", required=True, type=str, help="path to output view_risk_only.csv")
    parser.add_argument("--risk-min", default=0.20, type=float, help="minimum risk_score")
    parser.add_argument("--margin-min", default=0.08, type=float, help="minimum odd margin")
    parser.add_argument(
        "--require-fail-or-confuser",
        action="store_true",
        help="keep only rows with query_top1_fail=1 or as_wrong_match_topk>=confuser-thr",
    )
    parser.add_argument("--confuser-thr", default=30, type=int, help="threshold for as_wrong_match_topk")
    parser.add_argument("--topn", default=500, type=int, help="max rows to keep")
    parser.add_argument("--copy-images", action="store_true", help="copy filtered images for manual check")
    parser.add_argument("--copy-limit", default=300, type=int, help="max copied images")
    args = parser.parse_args()

    risk_csv = normalize_path(args.risk_csv)
    seed_csv = normalize_path(args.seed_csv)
    output_csv = normalize_path(args.output_csv)

    if not os.path.isfile(risk_csv):
        raise FileNotFoundError(f"risk csv not found: {risk_csv}")
    if not os.path.isfile(seed_csv):
        raise FileNotFoundError(f"seed csv not found: {seed_csv}")

    risk_rows = load_risk_rows(risk_csv)
    seed_rows = load_best_seed_per_anchor(seed_csv, margin_min=args.margin_min)

    filtered = []
    for anchor, seed_row in seed_rows.items():
        risk_row = risk_rows.get(anchor)
        if risk_row is None:
            continue
        if not should_keep(
            risk_row,
            seed_row,
            risk_min=args.risk_min,
            require_fail_or_confuser=args.require_fail_or_confuser,
            confuser_thr=args.confuser_thr,
        ):
            continue
        out = {
            "risk_rank": risk_row.get("risk_rank", ""),
            "risk_score": risk_row.get("risk_score", ""),
            "pid": risk_row.get("pid", ""),
            "modal": risk_row.get("modal", ""),
            "full_path": risk_row.get("full_path", ""),
            "query_top1_fail": risk_row.get("query_top1_fail", ""),
            "as_wrong_match_topk": risk_row.get("as_wrong_match_topk", ""),
            "avg_best_pos_rank": risk_row.get("avg_best_pos_rank", ""),
            "margin": seed_row.get("margin", ""),
            "sim_same_pair": seed_row.get("sim_same_pair", ""),
            "sim_anchor_same_a": seed_row.get("sim_anchor_same_a", ""),
            "sim_anchor_same_b": seed_row.get("sim_anchor_same_b", ""),
            "same_a_path": seed_row.get("same_a_path", ""),
            "same_b_path": seed_row.get("same_b_path", ""),
        }
        filtered.append(out)

    filtered.sort(
        key=lambda x: (
            -to_float(x.get("risk_score", "0"), 0.0),
            -to_float(x.get("margin", "0"), 0.0),
        )
    )
    if args.topn > 0:
        filtered = filtered[: args.topn]

    out_dir = Path(output_csv).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "risk_rank",
                "risk_score",
                "pid",
                "modal",
                "full_path",
                "query_top1_fail",
                "as_wrong_match_topk",
                "avg_best_pos_rank",
                "margin",
                "sim_same_pair",
                "sim_anchor_same_a",
                "sim_anchor_same_b",
                "same_a_path",
                "same_b_path",
            ],
        )
        writer.writeheader()
        for r in filtered:
            writer.writerow(r)

    print(f"[done] filtered rows: {len(filtered)} -> {output_csv}")

    if args.copy_images:
        copied = maybe_copy_images(filtered, out_dir, copy_limit=max(1, args.copy_limit))
        print(f"[done] copied images: {copied} -> {out_dir / 'view_risk_only_images'}")


if __name__ == "__main__":
    main()
