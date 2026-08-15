from __future__ import print_function

import argparse
import csv
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image

import model as model_lib
import resnet as resnet_lib


try:
    ResizeFilter = Image.Resampling.LANCZOS
except AttributeError:
    ResizeFilter = Image.LANCZOS


def norm_path(path):
    return os.path.realpath(os.path.normpath(os.path.abspath(os.path.expanduser(path))))


def safe_name(text):
    text = text.strip()
    text = re.sub(r"[^0-9A-Za-z._+-]+", "_", text)
    return text.strip("_") or "method"


def parse_checkpoint_spec(spec):
    if "=" in spec:
        name, path = spec.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name:
            raise ValueError("empty method name in checkpoint spec: {}".format(spec))
        if not path:
            raise ValueError("empty checkpoint path in checkpoint spec: {}".format(spec))
        return name, path

    path = spec.strip()
    return Path(path).stem, path


def get_checkpoint_state_dict(checkpoint):
    if checkpoint is None:
        return None
    if isinstance(checkpoint, dict) and "net" in checkpoint:
        return checkpoint["net"]
    return checkpoint


def strip_module_prefix(state_dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    out = {}
    for k, v in state_dict.items():
        out[k[7:] if k.startswith("module.") else k] = v
    return out


def remap_odd_state_dict_keys(state_dict):
    if state_dict is None:
        return None
    state_dict = strip_module_prefix(state_dict)
    has_new_keys = any(k.startswith("odd_module.") for k in state_dict.keys())
    has_old_keys = any(
        k.startswith(prefix)
        for prefix in ("odd_proj.", "odd_up.", "odd_discriminator.")
        for k in state_dict.keys()
    )
    if has_new_keys or not has_old_keys:
        return state_dict

    remapped = {}
    for key, value in state_dict.items():
        if key.startswith("odd_proj."):
            remapped["odd_module.proj." + key[len("odd_proj.") :]] = value
        elif key.startswith("odd_up."):
            remapped["odd_module.up." + key[len("odd_up.") :]] = value
        elif key.startswith("odd_discriminator."):
            remapped["odd_module.discriminator." + key[len("odd_discriminator.") :]] = value
        else:
            remapped[key] = value
    return remapped


def get_checkpoint_config(checkpoint):
    if isinstance(checkpoint, dict):
        config = checkpoint.get("config", {})
        if isinstance(config, dict):
            return config
    return {}


def infer_flag(checkpoint, state_dict, config_key, prefixes, default_value):
    config = get_checkpoint_config(checkpoint)
    if config_key in config:
        return bool(config[config_key])
    if prefixes:
        return any(k.startswith(prefix) for prefix in prefixes for k in state_dict.keys())
    return default_value


def infer_config(checkpoint, key, default_value):
    return get_checkpoint_config(checkpoint).get(key, default_value)


def infer_num_classes(state_dict, default=1574):
    for key in ("classifier.weight", "module.classifier.weight"):
        if key in state_dict:
            return int(state_dict[key].shape[0])
    return default


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def patch_backbone_pretrain():
    model_lib.resnet50 = lambda pretrained=True, **kwargs: resnet_lib.resnet50(
        pretrained=False, **kwargs
    )
    model_lib.resnet18 = lambda pretrained=True, **kwargs: resnet_lib.resnet18(
        pretrained=False, **kwargs
    )


def build_model(checkpoint, arch, method, overrides):
    raw_state_dict = get_checkpoint_state_dict(checkpoint)
    if raw_state_dict is None:
        raise ValueError("checkpoint does not contain a state dict")
    state_dict = remap_odd_state_dict_keys(raw_state_dict)
    patch_backbone_pretrain()

    use_lfaa = overrides["use_lfaa"]
    if use_lfaa is None:
        use_lfaa = infer_flag(checkpoint, state_dict, "use_lfaa", ("lfaa.",), False)

    use_odd = overrides["use_odd_branch"]
    if use_odd is None:
        use_odd = infer_flag(
            checkpoint,
            state_dict,
            "use_odd_branch",
            ("odd_module.", "odd_proj.", "odd_up.", "odd_discriminator."),
            False,
        )

    odd_use_attention = overrides["odd_use_attention"]
    if odd_use_attention is None:
        odd_use_attention = infer_flag(checkpoint, state_dict, "odd_use_attention", (), False)

    odd_use_skip = overrides["odd_use_skip"]
    if odd_use_skip is None:
        odd_use_skip = infer_flag(checkpoint, state_dict, "odd_use_skip", (), True)

    odd_dim = overrides["odd_dim"]
    if odd_dim is None:
        odd_dim = int(infer_config(checkpoint, "odd_dim", 256))

    odd_alpha = overrides["odd_alpha"]
    if odd_alpha is None:
        odd_alpha = float(infer_config(checkpoint, "odd_alpha", 0.3))

    odd_fusion_type = overrides["odd_fusion_type"]
    if odd_fusion_type is None:
        odd_fusion_type = infer_config(checkpoint, "odd_fusion_type", "add")

    odd_conf_position = overrides["odd_conf_position"]
    if odd_conf_position is None:
        odd_conf_position = infer_config(checkpoint, "odd_conf_position", "none")

    net = model_lib.embed_net(
        infer_num_classes(state_dict),
        no_local="on" if method == "agw" else "off",
        gm_pool="on" if method == "agw" else "off",
        arch=arch,
        use_lfaa=use_lfaa,
        use_odd_branch=use_odd,
        odd_dim=odd_dim,
        odd_alpha=odd_alpha,
        odd_fusion_type=odd_fusion_type,
        odd_conf_position=odd_conf_position,
        odd_use_attention=odd_use_attention,
        odd_use_skip=odd_use_skip,
    )
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    info = {
        "use_lfaa": use_lfaa,
        "use_odd_branch": use_odd,
        "odd_dim": odd_dim,
        "odd_alpha": odd_alpha,
        "odd_fusion_type": odd_fusion_type,
        "odd_conf_position": odd_conf_position,
        "odd_use_attention": odd_use_attention,
        "odd_use_skip": odd_use_skip,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "epoch": checkpoint.get("epoch", "") if isinstance(checkpoint, dict) else "",
    }
    return net, info


class SplitImageDataset(data.Dataset):
    def __init__(self, records, img_size):
        self.records = records
        self.img_size = img_size
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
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


def parse_split_list(data_path, list_path, modal):
    list_path = norm_path(list_path)
    if not os.path.isfile(list_path):
        raise FileNotFoundError("split list not found: {}".format(list_path))

    records = []
    missing = 0
    with open(list_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path = line.split()[0].replace("\\", "/")
            parts = rel_path.split("/")
            if len(parts) == 0:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue

            if rel_path.startswith("day/") or rel_path.startswith("night/"):
                full_path = os.path.join(data_path, rel_path)
            else:
                full_path = os.path.join(data_path, modal, rel_path)
            full_path = norm_path(full_path)
            if not os.path.isfile(full_path):
                missing += 1
                continue
            records.append(
                {
                    "pid": pid,
                    "modal": modal,
                    "rel_path": rel_path,
                    "full_path": full_path,
                }
            )

    if len(records) == 0:
        raise RuntimeError("no valid records loaded from {}".format(list_path))
    if missing > 0:
        print("[warn] {} missing images skipped from {}".format(missing, list_path))
    return records


def extract_features(net, records, modal_mode, feature_type, batch_size, workers, img_size, device):
    dataset = SplitImageDataset(records, img_size=img_size)
    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    feats = None
    pids = np.array([r["pid"] for r in records], dtype=np.int64)
    paths = [r["full_path"] for r in records]
    ptr = 0
    start = time.time()

    net.eval()
    with torch.no_grad():
        for imgs, raws, idxs in loader:
            imgs = imgs.to(device, non_blocking=True)
            raws = raws.to(device, non_blocking=True)
            feat_pool, feat_fc = net(imgs, raws, imgs, raws, modal_mode)
            batch = feat_fc if feature_type == "fc" else feat_pool
            batch = batch.detach().cpu().numpy().astype(np.float32)
            if feats is None:
                feats = np.zeros((len(records), batch.shape[1]), dtype=np.float32)
            idxs = idxs.numpy()
            feats[idxs] = batch
            ptr += batch.shape[0]

    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
    print(
        "[info] extracted {} {} features: {}x{} in {:.1f}s".format(
            len(records), feature_type, feats.shape[0], feats.shape[1], time.time() - start
        )
    )
    return feats, pids, paths


def pair_counts(day_pids, night_pids):
    day_counts = {}
    night_counts = {}
    for pid in day_pids:
        day_counts[int(pid)] = day_counts.get(int(pid), 0) + 1
    for pid in night_pids:
        night_counts[int(pid)] = night_counts.get(int(pid), 0) + 1
    same = 0
    for pid, dcnt in day_counts.items():
        same += dcnt * night_counts.get(pid, 0)
    total = int(len(day_pids) * len(night_pids))
    return int(same), int(total - same)


class RunningStats(object):
    def __init__(self):
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.min = np.inf
        self.max = -np.inf

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            return
        self.count += int(values.size)
        self.sum += float(values.sum())
        self.sumsq += float(np.square(values).sum())
        self.min = min(self.min, float(values.min()))
        self.max = max(self.max, float(values.max()))

    def mean(self):
        return self.sum / self.count if self.count else float("nan")

    def std(self):
        if self.count <= 1:
            return float("nan")
        mean = self.mean()
        var = max(0.0, self.sumsq / self.count - mean * mean)
        return float(np.sqrt(var))


def sample_values(values, sample_prob, rng):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    if sample_prob >= 1.0:
        return values
    sample_n = rng.binomial(values.size, sample_prob)
    if sample_n <= 0:
        return np.empty((0,), dtype=np.float32)
    idx = rng.choice(values.size, size=sample_n, replace=False)
    return values[idx]


def compute_distance_matrix(q_feats, g_feats, distance):
    sim = np.matmul(q_feats, g_feats.T)
    if distance == "cosine":
        return (1.0 - sim).astype(np.float32)
    if distance == "euclidean":
        return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sim)).astype(np.float32)
    raise ValueError("unsupported distance: {}".format(distance))


def quantile_dict(values, prefix):
    if len(values) == 0:
        return {
            prefix + "_q25": float("nan"),
            prefix + "_q50": float("nan"),
            prefix + "_q75": float("nan"),
        }
    arr = np.asarray(values, dtype=np.float32)
    qs = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        prefix + "_q25": float(qs[0]),
        prefix + "_q50": float(qs[1]),
        prefix + "_q75": float(qs[2]),
    }


def compute_pair_stats(
    day_feats,
    day_pids,
    night_feats,
    night_pids,
    distance,
    chunk_size,
    max_same_pairs,
    max_diff_pairs,
    seed,
):
    total_same, total_diff = pair_counts(day_pids, night_pids)
    if total_same == 0:
        raise RuntimeError("no cross-domain same-ID pairs found")
    if total_diff == 0:
        raise RuntimeError("no cross-domain different-ID pairs found")

    same_sample_prob = 1.0 if max_same_pairs <= 0 else min(1.0, max_same_pairs / total_same)
    diff_sample_prob = 1.0 if max_diff_pairs <= 0 else min(1.0, max_diff_pairs / total_diff)
    rng = np.random.default_rng(seed)
    same_stats = RunningStats()
    diff_stats = RunningStats()
    same_samples = []
    diff_samples = []

    for start in range(0, len(day_feats), chunk_size):
        end = min(start + chunk_size, len(day_feats))
        dist = compute_distance_matrix(day_feats[start:end], night_feats, distance)
        same_mask = day_pids[start:end, None] == night_pids[None, :]

        same_values = dist[same_mask]
        diff_values = dist[~same_mask]
        same_stats.update(same_values)
        diff_stats.update(diff_values)

        same_sample = sample_values(same_values, same_sample_prob, rng)
        diff_sample = sample_values(diff_values, diff_sample_prob, rng)
        if same_sample.size > 0:
            same_samples.append(same_sample)
        if diff_sample.size > 0:
            diff_samples.append(diff_sample)

    same_samples = (
        np.concatenate(same_samples).astype(np.float32)
        if same_samples
        else np.empty((0,), dtype=np.float32)
    )
    diff_samples = (
        np.concatenate(diff_samples).astype(np.float32)
        if diff_samples
        else np.empty((0,), dtype=np.float32)
    )

    row = {
        "mu_same": same_stats.mean(),
        "mu_diff": diff_stats.mean(),
        "delta": diff_stats.mean() - same_stats.mean(),
        "std_same": same_stats.std(),
        "std_diff": diff_stats.std(),
        "count_same": same_stats.count,
        "count_diff": diff_stats.count,
        "min_same": same_stats.min,
        "max_same": same_stats.max,
        "min_diff": diff_stats.min,
        "max_diff": diff_stats.max,
        "sample_same": int(same_samples.size),
        "sample_diff": int(diff_samples.size),
    }
    row.update(quantile_dict(same_samples, "same"))
    row.update(quantile_dict(diff_samples, "diff"))
    return row, same_samples, diff_samples


def save_samples(path, same_samples, diff_samples):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_type", "distance"])
        for value in same_samples:
            writer.writerow(["same", "{:.8f}".format(float(value))])
        for value in diff_samples:
            writer.writerow(["diff", "{:.8f}".format(float(value))])


def maybe_plot(path, title, same_samples, diff_samples):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("[warn] matplotlib unavailable; skip plot {} ({})".format(path, exc))
        return

    plt.figure(figsize=(6.0, 4.0))
    bins = 80
    plt.hist(diff_samples, bins=bins, density=True, alpha=0.55, label="Different ID")
    plt.hist(same_samples, bins=bins, density=True, alpha=0.65, label="Same ID")
    plt.xlabel("Cross-domain distance")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def write_csv(path, rows):
    fieldnames = [
        "method",
        "checkpoint",
        "epoch",
        "direction",
        "feature_type",
        "distance",
        "mu_same",
        "mu_diff",
        "delta",
        "std_same",
        "std_diff",
        "same_q25",
        "same_q50",
        "same_q75",
        "diff_q25",
        "diff_q50",
        "diff_q75",
        "count_same",
        "count_diff",
        "sample_same",
        "sample_diff",
        "use_lfaa",
        "use_odd_branch",
        "odd_fusion_type",
        "odd_conf_position",
        "odd_use_attention",
        "odd_use_skip",
        "missing_keys",
        "unexpected_keys",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def fmt_float(value):
    try:
        return "{:.4f}".format(float(value))
    except Exception:
        return ""


def write_markdown(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("| Method | Direction | mu_same (lower) | mu_diff (higher) | delta (higher) | std_same | std_diff | same pairs | diff pairs |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                "| {method} | {direction} | {mu_same} | {mu_diff} | {delta} | {std_same} | {std_diff} | {count_same} | {count_diff} |\n".format(
                    method=row["method"],
                    direction=row["direction"],
                    mu_same=fmt_float(row["mu_same"]),
                    mu_diff=fmt_float(row["mu_diff"]),
                    delta=fmt_float(row["delta"]),
                    std_same=fmt_float(row["std_same"]),
                    std_diff=fmt_float(row["std_diff"]),
                    count_same=row["count_same"],
                    count_diff=row["count_diff"],
                )
            )


def tristate(value):
    if value is None:
        return None
    return bool(value)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cross day-night same/different identity distance statistics for DN348."
    )
    parser.add_argument("--data-path", default="auto", help="DN348 dataset root, or auto")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="checkpoint spec, either METHOD=PATH or PATH; default uses the latest dn348*_best.t",
    )
    parser.add_argument("--model-path", default="save_model", help="fallback directory for checkpoint names")
    parser.add_argument("--output-dir", default="distance_stats", help="output directory")
    parser.add_argument("--arch", default="resnet50", choices=["resnet50", "resnet18"])
    parser.add_argument("--method", default="agw", choices=["agw", "base"])
    parser.add_argument("--feature-type", default="fc", choices=["fc", "pool"])
    parser.add_argument("--distance", default="cosine", choices=["cosine", "euclidean"])
    parser.add_argument("--direction", default="day2night", choices=["day2night", "night2day", "both"])
    parser.add_argument("--img-w", default=256, type=int)
    parser.add_argument("--img-h", default=256, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument("--chunk-size", default=256, type=int, help="day/night pair distance chunk size")
    parser.add_argument("--max-same-pairs", default=0, type=int, help="0 means sample all same-ID pairs")
    parser.add_argument(
        "--max-diff-pairs",
        default=1000000,
        type=int,
        help="sample size for diff-ID quantiles/plots; 0 means sample all",
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--save-samples", action="store_true", help="save sampled same/diff distances")
    parser.add_argument("--plot", action="store_true", help="save histogram plots from sampled distances")

    override = parser.add_argument_group("model override")
    override.add_argument("--use-lfaa", dest="use_lfaa", action="store_true")
    override.add_argument("--no-lfaa", dest="use_lfaa", action="store_false")
    override.set_defaults(use_lfaa=None)
    override.add_argument("--use-odd-branch", dest="use_odd_branch", action="store_true")
    override.add_argument("--no-odd-branch", dest="use_odd_branch", action="store_false")
    override.set_defaults(use_odd_branch=None)
    override.add_argument("--odd-attention", dest="odd_use_attention", action="store_true")
    override.add_argument("--no-odd-attention", dest="odd_use_attention", action="store_false")
    override.set_defaults(odd_use_attention=None)
    override.add_argument("--odd-skip", dest="odd_use_skip", action="store_true")
    override.add_argument("--no-odd-skip", dest="odd_use_skip", action="store_false")
    override.set_defaults(odd_use_skip=None)
    override.add_argument("--odd-dim", default=None, type=int)
    override.add_argument("--odd-alpha", default=None, type=float)
    override.add_argument("--odd-fusion-type", default=None, choices=["add", "concat", "gated_add"])
    override.add_argument(
        "--odd-conf-position",
        default=None,
        choices=["none", "before_proj", "after_proj", "before_fusion"],
    )
    return parser.parse_args()


def resolve_checkpoint(path, model_path):
    if os.path.isfile(path):
        return norm_path(path)
    candidate = os.path.join(model_path, path)
    if os.path.isfile(candidate):
        return norm_path(candidate)
    raise FileNotFoundError("checkpoint not found: {}".format(path))


def default_checkpoint_specs():
    roots = [Path("save_model"), Path("DNDM1") / "save_model"]
    for root in roots:
        if not root.is_dir():
            continue
        candidates = sorted(root.glob("dn348*_best.t"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            path = candidates[0]
            return ["Best={}".format(str(path))]
    return []


def has_dn348_split(data_path):
    return os.path.isfile(os.path.join(data_path, "train_test_split", "test_list_day.txt")) and os.path.isfile(
        os.path.join(data_path, "train_test_split", "test_list_night.txt")
    )


def resolve_data_path(path_arg):
    candidates = []
    script_dir = Path(__file__).resolve().parent

    if path_arg and path_arg != "auto":
        raw = Path(os.path.expanduser(path_arg))
        candidates.append(raw)
        if raw.name == "train_test_split":
            candidates.append(raw.parent)

    candidates.extend(
        [
            Path("dn348"),
            Path("bigpoint") / "dn348",
            script_dir / "dn348",
            script_dir / "bigpoint" / "dn348",
        ]
    )

    seen = set()
    for candidate in candidates:
        resolved = norm_path(str(candidate))
        if resolved in seen:
            continue
        seen.add(resolved)
        if has_dn348_split(resolved):
            return resolved

    tried = "\n  ".join(sorted(seen))
    raise FileNotFoundError("DN348 split files not found. Tried:\n  {}".format(tried))


def main():
    args = parse_args()
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cudnn.benchmark = True

    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[info] device: {}".format(device))

    data_path = resolve_data_path(args.data_path)
    print("[info] data path: {}".format(data_path))
    out_dir = Path(norm_path(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    day_list = os.path.join(data_path, "train_test_split", "test_list_day.txt")
    night_list = os.path.join(data_path, "train_test_split", "test_list_night.txt")
    day_records = parse_split_list(data_path, day_list, "day")
    night_records = parse_split_list(data_path, night_list, "night")
    print("[info] test records: day={} night={}".format(len(day_records), len(night_records)))

    specs = args.checkpoint if args.checkpoint else default_checkpoint_specs()
    if not specs:
        raise RuntimeError("no checkpoints provided and no dn348*_best.t found under save_model/")

    overrides = {
        "use_lfaa": tristate(args.use_lfaa),
        "use_odd_branch": tristate(args.use_odd_branch),
        "odd_use_attention": tristate(args.odd_use_attention),
        "odd_use_skip": tristate(args.odd_use_skip),
        "odd_dim": args.odd_dim,
        "odd_alpha": args.odd_alpha,
        "odd_fusion_type": args.odd_fusion_type,
        "odd_conf_position": args.odd_conf_position,
    }

    rows = []
    img_size = (args.img_w, args.img_h)
    directions = []
    if args.direction in ("day2night", "both"):
        directions.append(("day2night", day_records, night_records, 1, 2))
    if args.direction in ("night2day", "both"):
        directions.append(("night2day", night_records, day_records, 2, 1))

    for spec in specs:
        method_name, ckpt_spec = parse_checkpoint_spec(spec)
        ckpt_path = resolve_checkpoint(ckpt_spec, args.model_path)
        print("\n[info] method={} checkpoint={}".format(method_name, ckpt_path))
        checkpoint = load_checkpoint(ckpt_path)
        net, model_info = build_model(checkpoint, args.arch, args.method, overrides)
        net = net.to(device)
        print(
            "[info] model flags: lfaa={} odd={} fusion={} conf={} epoch={} missing={} unexpected={}".format(
                model_info["use_lfaa"],
                model_info["use_odd_branch"],
                model_info["odd_fusion_type"],
                model_info["odd_conf_position"],
                model_info["epoch"],
                model_info["missing_keys"],
                model_info["unexpected_keys"],
            )
        )

        feature_cache = {}
        for direction, q_records, g_records, q_mode, g_mode in directions:
            q_key = q_mode
            g_key = g_mode
            if q_key not in feature_cache:
                print("[info] extracting query side for {}...".format(direction))
                feature_cache[q_key] = extract_features(
                    net,
                    q_records,
                    q_mode,
                    args.feature_type,
                    args.batch_size,
                    args.workers,
                    img_size,
                    device,
                )
            if g_key not in feature_cache:
                print("[info] extracting gallery side for {}...".format(direction))
                feature_cache[g_key] = extract_features(
                    net,
                    g_records,
                    g_mode,
                    args.feature_type,
                    args.batch_size,
                    args.workers,
                    img_size,
                    device,
                )

            q_feats, q_pids, _ = feature_cache[q_key]
            g_feats, g_pids, _ = feature_cache[g_key]
            print("[info] computing pair distances for {}...".format(direction))
            stats, same_samples, diff_samples = compute_pair_stats(
                q_feats,
                q_pids,
                g_feats,
                g_pids,
                args.distance,
                args.chunk_size,
                args.max_same_pairs,
                args.max_diff_pairs,
                args.seed,
            )

            row = {
                "method": method_name,
                "checkpoint": ckpt_path,
                "direction": direction,
                "feature_type": args.feature_type,
                "distance": args.distance,
            }
            row.update(stats)
            row.update(model_info)
            rows.append(row)
            print(
                "[result] {} {}: mu_same={:.4f} mu_diff={:.4f} delta={:.4f}".format(
                    method_name, direction, row["mu_same"], row["mu_diff"], row["delta"]
                )
            )

            tag = "{}_{}".format(safe_name(method_name), direction)
            if args.save_samples:
                save_samples(out_dir / "{}_distance_samples.csv".format(tag), same_samples, diff_samples)
            if args.plot:
                maybe_plot(
                    out_dir / "{}_distance_hist.png".format(tag),
                    "{} ({})".format(method_name, direction),
                    same_samples,
                    diff_samples,
                )

        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = out_dir / "distance_metrics.csv"
    md_path = out_dir / "distance_metrics.md"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)
    print("\n[done] wrote {}".format(csv_path))
    print("[done] wrote {}".format(md_path))


if __name__ == "__main__":
    main()
