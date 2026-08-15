from __future__ import print_function
import argparse
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.autograd import Variable
import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
from data_loader import DN348Data, TestDataOld1
from data_manager import GenIdx, process_test_dn348 
from eval_metrics import eval_sysu, eval_regdb, eval_llcm
from model import embed_net
from utils import *
from loss import OriTripletLoss, AttentionLoss
from tensorboardX import SummaryWriter
from random_erasing import RandomErasing
try:
    from transforms_wavelet import WaveletMix
except ImportError:
    WaveletMix = None
import os
import numpy as np
import csv
import json
from PIL import Image
try:
    ResizeFilter = Image.Resampling.LANCZOS
except AttributeError:
    ResizeFilter = Image.LANCZOS

class OddSeedTripletDataset(data.Dataset):
    """Load odd-one triplets from csv. Supports both view_odd_seed.csv and confident_triplets.csv formats."""
    def __init__(self, csv_path, img_size=(256, 256), normalize=None, margin_min=0.0, max_rows=0, modal_filter=''):
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f'odd seed csv not found: {csv_path}')
        self.img_size = img_size
        self.transform = transforms.Compose([transforms.ToTensor(), normalize]) if normalize is not None \
            else transforms.ToTensor()
        rows = []
        with open(csv_path, 'rt', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                modal = row.get('modal', row.get('modal_group', '')).strip()
                if modal not in ('day', 'night'):
                    continue
                if modal_filter in ('day', 'night') and modal != modal_filter:
                    continue
                margin = float(row.get('odd_margin', row.get('margin', 0.0)) or 0.0)
                if margin < margin_min:
                    continue
                odd_path = self._pick_existing_path(
                    row,
                    keys=('anchor_path', 'odd_full_path', 'full_path', 'odd_path'),
                )
                same_a = self._pick_existing_path(
                    row,
                    keys=('same_a_path', 'same_a_full_path'),
                )
                same_b = self._pick_existing_path(
                    row,
                    keys=('same_b_path', 'same_b_full_path'),
                )
                if not odd_path or not same_a or not same_b:
                    continue
                rows.append(
                    {
                        'modal': modal,
                        'margin': margin,
                        'odd_path': odd_path,
                        'same_a_path': same_a,
                        'same_b_path': same_b,
                    }
                )
        rows.sort(key=lambda x: x['margin'], reverse=True)
        if max_rows > 0:
            rows = rows[:max_rows]
        self.rows = rows

    @staticmethod
    def _pick_existing_path(row, keys):
        for key in keys:
            p = row.get(key, '')
            if not p:
                continue
            p = os.path.normpath(p.strip())
            if os.path.isfile(p):
                return p
        return ''

    def __len__(self):
        return len(self.rows)

    def _load_img(self, path):
        with Image.open(path) as img:
            img = img.convert('RGB')
            img = img.resize(self.img_size, ResizeFilter)
            raw = np.array(img, dtype=np.uint8)
        ten = self.transform(Image.fromarray(raw))
        raw_t = torch.from_numpy(raw)
        return ten, raw_t

    def __getitem__(self, index):
        row = self.rows[index]
        same_a, same_a_raw = self._load_img(row['same_a_path'])
        same_b, same_b_raw = self._load_img(row['same_b_path'])
        odd, odd_raw = self._load_img(row['odd_path'])
        modal_id = 1 if row['modal'] == 'day' else 2
        return same_a, same_a_raw, same_b, same_b_raw, odd, odd_raw, modal_id, row['margin']


def odd_uniform_loss(logits):
    log_probs = torch.log_softmax(logits, dim=1)
    return -log_probs.mean(dim=1).mean()


def fetch_next_batch(loader, iterator):
    if loader is None:
        return None, iterator
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)
    return batch, iterator


ODD_PERMUTATIONS = [
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
]


def add_tristate_bool_arg(parser, flag_name, dest, help_enable, help_disable):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f'--{flag_name}', dest=dest, action='store_true', help=help_enable)
    group.add_argument(f'--no-{flag_name}', dest=dest, action='store_false', help=help_disable)
    parser.set_defaults(**{dest: None})


def get_checkpoint_state_dict(checkpoint):
    if checkpoint is None:
        return None
    if isinstance(checkpoint, dict) and 'net' in checkpoint:
        return checkpoint['net']
    return checkpoint


def infer_module_flag(cli_value, checkpoint, config_key, state_prefixes, default_value):
    if cli_value is not None:
        return cli_value

    if checkpoint is None:
        return default_value

    if isinstance(checkpoint, dict):
        config = checkpoint.get('config', {})
        if isinstance(config, dict) and config_key in config:
            return bool(config[config_key])

    state_dict = get_checkpoint_state_dict(checkpoint)
    if state_dict is None:
        return default_value

    prefixes = state_prefixes if isinstance(state_prefixes, (list, tuple)) else (state_prefixes,)
    if len(prefixes) == 0:
        return default_value
    return any(k.startswith(prefix) for k in state_dict.keys() for prefix in prefixes)


def remap_odd_state_dict_keys(state_dict):
    if state_dict is None:
        return None
    has_new_keys = any(k.startswith('odd_module.') for k in state_dict.keys())
    has_old_keys = any(
        k.startswith(prefix) for prefix in ('odd_proj.', 'odd_up.', 'odd_discriminator.')
        for k in state_dict.keys()
    )
    if has_new_keys or not has_old_keys:
        return state_dict

    remapped = {}
    for key, value in state_dict.items():
        if key.startswith('odd_proj.'):
            remapped['odd_module.proj.' + key[len('odd_proj.'):]] = value
        elif key.startswith('odd_up.'):
            remapped['odd_module.up.' + key[len('odd_up.'):]] = value
        elif key.startswith('odd_discriminator.'):
            remapped['odd_module.discriminator.' + key[len('odd_discriminator.'):]] = value
        else:
            remapped[key] = value
    return remapped


def get_checkpoint_config(checkpoint):
    if isinstance(checkpoint, dict):
        config = checkpoint.get('config', {})
        if isinstance(config, dict):
            return config
    return {}


def infer_config_value(cli_value, checkpoint, config_key, default_value):
    if cli_value is not None:
        return cli_value
    config = get_checkpoint_config(checkpoint)
    return config.get(config_key, default_value)


def build_search_payload(args, best_result):
    return {
        'fitness': best_result['fitness'],
        'best_rank1': best_result['best_rank1'],
        'best_map': best_result['best_map'],
        'best_minp': best_result['best_minp'],
        'best_metric': best_result['best_metric'],
        'best_epoch': best_result['best_epoch'],
        'config': {
            'lr': args.lr,
            'margin': args.margin,
            'use_wavelet': args.use_wavelet,
            'use_lfaa': args.use_lfaa,
            'use_odd_branch': args.use_odd_branch,
            'odd_dim': args.odd_dim,
            'odd_alpha': args.odd_alpha,
            'odd_fusion_type': args.odd_fusion_type,
            'odd_conf_position': args.odd_conf_position,
            'odd_use_attention': args.odd_use_attention,
            'odd_use_skip': args.odd_use_skip,
        },
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch Cross-Modality Training')
    parser.add_argument('--dataset', default='dn348', help='dataset name: regdb or dn348]')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate, 0.00035 for adam')
    parser.add_argument('--optim', default='sgd', type=str, help='optimizer')
    parser.add_argument('--arch', default='resnet50', type=str, help='network baseline:resnet18 or resnet50')
    parser.add_argument('--resume', '-r', default='', type=str, help='resume from checkpoint')
    parser.add_argument('--test-only', action='store_true', help='test only')
    parser.add_argument('--model_path', default='save_model/', type=str, help='model save path')
    parser.add_argument('--save_epoch', default=20, type=int, metavar='s', help='save model every 10 epochs')
    parser.add_argument('--max-epoch', default=80, type=int, help='maximum training epochs')
    parser.add_argument('--eval-interval', default=10, type=int, help='run evaluation every N epochs')
    parser.add_argument('--log_path', default='log/', type=str, help='log save path')
    parser.add_argument('--vis_log_path', default='log/vis_log/', type=str, help='log save path')
    parser.add_argument('--search-output', default='', type=str, help='optional JSON path for search results')
    parser.add_argument('--search-mode', action='store_true', help='disable checkpoint saving for outer-loop search')
    parser.add_argument('--workers', default=0, type=int, metavar='N', help='number of data loading workers (default: 4)')
    parser.add_argument('--img_w', default=256, type=int, metavar='imgw', help='img width')
    parser.add_argument('--img_h', default=256, type=int, metavar='imgh', help='img height')
    parser.add_argument('--batch-size', default=2, type=int, metavar='B', help='training batch size')
    parser.add_argument('--test-batch', default=64, type=int, metavar='tb', help='testing batch size')
    parser.add_argument('--method', default='agw', type=str, metavar='m', help='method type: base or agw')
    parser.add_argument('--margin', default=0.3, type=float, metavar='margin', help='triplet loss margin')
    parser.add_argument('--erasing_p', default=0.5, type=float, help='Random Erasing probability, in [0,1]')
    parser.add_argument('--num_pos', default=4, type=int, help='num of pos per identity in each modality')
    parser.add_argument('--trial', default=1, type=int, metavar='t', help='trial (only for RegDB dataset)')
    parser.add_argument('--seed', default=0, type=int, metavar='t', help='random seed')
    parser.add_argument('--gpu', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--mode', default='all', type=str, help='all or indoor')
    parser.add_argument('--accum-iter', default=1, type=int, help='accumulate gradient iter')
    parser.add_argument('--odd-seed-csv', default='', type=str, help='path to view_odd_seed.csv / confident_triplets.csv')
    parser.add_argument('--odd-batch', default=32, type=int, help='odd triplet batch size')
    parser.add_argument('--odd-margin-min', default=0.08, type=float, help='min margin for odd seed filtering')
    parser.add_argument('--odd-max-rows', default=0, type=int, help='max odd rows to load, 0 for all')
    parser.add_argument('--odd-lambda', default=0.05, type=float, help='uniform loss weight for odd branch')
    parser.add_argument('--odd-warmup-epochs', default=10, type=int, help='odd loss warmup epochs')
    parser.add_argument('--odd-disc-lr', default=0.01, type=float, help='discriminator learning rate')
    parser.add_argument('--odd-dim', default=256, type=int, help='odd embedding dimension')
    parser.add_argument('--odd-alpha', default=0.3, type=float, help='fusion weight for odd feature')
    parser.add_argument('--odd-update-interval', default=2, type=int, help='run odd branch every N iters')
    parser.add_argument('--odd-fusion-type', default=None, choices=['add', 'concat', 'gated_add'], help='odd feature fusion operator')
    parser.add_argument('--odd-conf-position', default=None, choices=['none', 'before_proj', 'after_proj', 'before_fusion'], help='where confidence weighting is applied in odd branch')

    add_tristate_bool_arg(
        parser, 'wavelet', 'use_wavelet',
        'enable WaveletMix augmentation during training',
        'disable WaveletMix augmentation during training',
    )
    add_tristate_bool_arg(
        parser, 'lfaa', 'use_lfaa',
        'enable LFAA module in the backbone',
        'disable LFAA module in the backbone',
    )
    odd_group = parser.add_mutually_exclusive_group()
    odd_group.add_argument(
        '--use-odd-branch', '--odd-branch',
        dest='use_odd_branch', action='store_true',
        help='enable odd-one branch and adversarial learning',
    )
    odd_group.add_argument(
        '--no-use-odd-branch', '--no-odd-branch',
        dest='use_odd_branch', action='store_false',
        help='disable odd-one branch and adversarial learning',
    )
    parser.set_defaults(use_odd_branch=None)
    add_tristate_bool_arg(
        parser, 'odd-attention', 'odd_use_attention',
        'enable channel attention before odd projection',
        'disable channel attention before odd projection',
    )
    add_tristate_bool_arg(
        parser, 'odd-skip', 'odd_use_skip',
        'keep residual skip during odd fusion',
        'remove residual skip during odd fusion',
    )
    parser.add_argument('--wavelet-film', action='store_true')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    set_seed(args.seed)

    dataset = args.dataset
    if dataset == 'dn348':
        data_path = 'C:\\Users\\13251\\Desktop\\DN-ReID-main\\DNDM1-Gate\\exp_dn348_ablation\\dn348'
        log_path = args.log_path + 'dn348_log/'
        test_mode = [2, 1] 
    else:
        # 其他数据集暂略
        data_path = './Datasets/'
        log_path = args.log_path + 'log/'
        test_mode = [1, 2]

    checkpoint_path = args.model_path

    resume_checkpoint = None
    resume_model_path = ''
    if len(args.resume) > 0:
        candidate_path = args.resume if os.path.isfile(args.resume) else os.path.join(checkpoint_path, args.resume)
        if os.path.isfile(candidate_path):
            resume_model_path = candidate_path
            resume_checkpoint = torch.load(candidate_path, map_location='cpu')
        else:
            print('==> no checkpoint found at {}'.format(candidate_path))

    args.use_wavelet = infer_module_flag(
        args.use_wavelet, resume_checkpoint, 'use_wavelet', (), True
    )
    args.use_lfaa = infer_module_flag(
        args.use_lfaa, resume_checkpoint, 'use_lfaa', 'lfaa.', True
    )
    args.use_odd_branch = infer_module_flag(
        args.use_odd_branch, resume_checkpoint, 'use_odd_branch', ('odd_',), False
    )
    args.odd_use_attention = infer_module_flag(
        args.odd_use_attention, resume_checkpoint, 'odd_use_attention', (), False
    )
    args.odd_use_skip = infer_module_flag(
        args.odd_use_skip, resume_checkpoint, 'odd_use_skip', (), True
    )
    args.odd_fusion_type = infer_config_value(args.odd_fusion_type, resume_checkpoint, 'odd_fusion_type', 'add')
    args.odd_conf_position = infer_config_value(args.odd_conf_position, resume_checkpoint, 'odd_conf_position', 'none')

    if not os.path.isdir(log_path): os.makedirs(log_path)
    if not os.path.isdir(checkpoint_path): os.makedirs(checkpoint_path)
    if not os.path.isdir(args.vis_log_path): os.makedirs(args.vis_log_path)

    suffix = dataset
    if args.method=='agw':
        suffix = suffix + '_agw_p{}_n{}_lr_{}_seed_{}'.format(args.num_pos, args.batch_size, args.lr, args.seed)
    else:
        suffix = suffix + '_base_p{}_n{}_lr_{}_seed_{}'.format(args.num_pos, args.batch_size, args.lr, args.seed)
    suffix = suffix + '_wav{}_lfaa{}_odd{}'.format(
        int(bool(args.use_wavelet)),
        int(bool(args.use_lfaa)),
        int(bool(args.use_odd_branch)),
    )
    if args.use_odd_branch:
        suffix = suffix + '_of{}_oc{}_att{}_skip{}_dim{}_alpha{:.2f}'.format(
            args.odd_fusion_type,
            args.odd_conf_position,
            int(bool(args.odd_use_attention)),
            int(bool(args.odd_use_skip)),
            args.odd_dim,
            args.odd_alpha,
        )

    sys.stdout = Logger(log_path + suffix + '_os.txt')
    vis_log_dir = args.vis_log_path + suffix + '/'
    if not os.path.isdir(vis_log_dir): os.makedirs(vis_log_dir)
    writer = SummaryWriter(vis_log_dir)
    
    print("==========\nArgs:{}\n==========".format(args))
    print('[Ablation] wavelet={} | lfaa={} | odd={} | odd_fusion={} | odd_conf={} | odd_att={} | odd_skip={}'.format(
        args.use_wavelet, args.use_lfaa, args.use_odd_branch,
        args.odd_fusion_type, args.odd_conf_position, args.odd_use_attention, args.odd_use_skip
    ))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    start_epoch = 0
    best_acc = 0
    best_epoch = start_epoch
    best_metric = 'POOL'

    print('==> Loading data..')
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    aug_list = [
        transforms.ToPILImage(),
        transforms.Pad(10),
        transforms.RandomCrop((args.img_h, args.img_w)),
        transforms.RandomHorizontalFlip(),
    ]
    if args.use_wavelet and WaveletMix is not None:
        print("WaveletMix augmentation enabled (p=0.4)")
        aug_list.append(WaveletMix(p=0.4))
    elif args.use_wavelet and WaveletMix is None:
        print("Warning: WaveletMix requested but transforms_wavelet.py is unavailable, skip wavelet augmentation.")
    else:
        print("WaveletMix augmentation disabled.")
    
    aug_list.extend([
        transforms.ToTensor(),
        normalize,
       # RandomErasing(probability = args.erasing_p, mean=[0.0, 0.0, 0.0]),
    ])
    transform_train = transforms.Compose(aug_list)

    transform_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((args.img_h, args.img_w)),
        transforms.ToTensor(),
        normalize,
    ])

    end = time.time()

    if dataset == 'dn348':
        trainset = DN348Data(data_path, args.trial, transform=transform_train)
        color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)
        
        query_img, query_label = process_test_dn348(data_path, modal='day')
        gall_img, gall_label = process_test_dn348(data_path, modal='night')
        
        gallset = TestDataOld1(os.path.join(data_path, 'night'), gall_img, gall_label, transform=transform_test, img_size=(args.img_w, args.img_h))
        queryset = TestDataOld1(os.path.join(data_path, 'day'), query_img, query_label, transform=transform_test, img_size=(args.img_w, args.img_h))

    gall_loader = data.DataLoader(gallset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)
    query_loader = data.DataLoader(queryset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)

    n_class = len(np.unique(trainset.train_color_label))
    nquery = len(query_label)
    ngall = len(gall_label)
    odd_loader_day = None
    odd_loader_night = None
    odd_rows_day = 0
    odd_rows_night = 0
    if args.use_odd_branch:
        if len(args.odd_seed_csv) == 0:
            print('[Odd] enabled but --odd-seed-csv is empty, odd adversarial loss will be skipped.')
        else:
            try:
                max_rows_day = 0
                max_rows_night = 0
                if args.odd_max_rows > 0:
                    max_rows_day = args.odd_max_rows // 2
                    max_rows_night = args.odd_max_rows - max_rows_day

                odd_dataset_day = OddSeedTripletDataset(
                    csv_path=args.odd_seed_csv,
                    img_size=(args.img_w, args.img_h),
                    normalize=normalize,
                    margin_min=args.odd_margin_min,
                    max_rows=max_rows_day,
                    modal_filter='day',
                )
                odd_dataset_night = OddSeedTripletDataset(
                    csv_path=args.odd_seed_csv,
                    img_size=(args.img_w, args.img_h),
                    normalize=normalize,
                    margin_min=args.odd_margin_min,
                    max_rows=max_rows_night,
                    modal_filter='night',
                )

                odd_rows_day = len(odd_dataset_day)
                odd_rows_night = len(odd_dataset_night)

                if odd_rows_day >= args.odd_batch:
                    odd_loader_day = data.DataLoader(
                        odd_dataset_day,
                        batch_size=args.odd_batch,
                        shuffle=True,
                        num_workers=args.workers,
                        drop_last=True,
                    )
                elif odd_rows_day > 0:
                    print(f'[Odd] day rows={odd_rows_day} < odd-batch={args.odd_batch}, day odd loader disabled.')

                if odd_rows_night >= args.odd_batch:
                    odd_loader_night = data.DataLoader(
                        odd_dataset_night,
                        batch_size=args.odd_batch,
                        shuffle=True,
                        num_workers=args.workers,
                        drop_last=True,
                    )
                elif odd_rows_night > 0:
                    print(f'[Odd] night rows={odd_rows_night} < odd-batch={args.odd_batch}, night odd loader disabled.')

                if odd_loader_day is not None or odd_loader_night is not None:
                    print(f'[Odd] loaded odd triplets: day={odd_rows_day}, night={odd_rows_night} (batch={args.odd_batch})')
                else:
                    print('[Odd] no valid odd triplets (or insufficient rows for odd-batch); odd adversarial loss disabled.')
            except Exception as e:
                print(f'[Odd] failed to load odd seed csv: {e}')
                odd_loader_day = None
                odd_loader_night = None

    print('Dataset {} statistics:'.format(dataset))
    print('  ------------------------------')
    print('  subset   | # ids | # images')
    print('  ------------------------------')
    print('  visible  | {:5d} | {:8d}'.format(n_class, len(trainset.train_color_label)))
    print('  thermal  | {:5d} | {:8d}'.format(n_class, len(trainset.train_thermal_label)))
    print('  ------------------------------')
    print('  query    | {:5d} | {:8d}'.format(len(np.unique(query_label)), nquery))
    print('  gallery  | {:5d} | {:8d}'.format(len(np.unique(gall_label)), ngall))
    print('  ------------------------------')
    print('Data Loading Time:\t {:.3f}'.format(time.time() - end))

    print('==> Building model..')
    # 使用 IBN 模型 (纯净初始化)
    net = embed_net(
        n_class,
        no_local='on' if args.method == 'agw' else 'off',
        gm_pool='on' if args.method == 'agw' else 'off',
        arch=args.arch,
        use_lfaa=args.use_lfaa,
        use_odd_branch=args.use_odd_branch,
        odd_dim=args.odd_dim,
        odd_alpha=args.odd_alpha,
        odd_fusion_type=args.odd_fusion_type,
        odd_conf_position=args.odd_conf_position,
        odd_use_attention=args.odd_use_attention,
        odd_use_skip=args.odd_use_skip,
    )
    net.to(device)
    cudnn.benchmark = True

    # 权重检查
    print("-" * 30)
    print(">>> 正在检查 IBN-Net 权重 <<<")
    try:
        conv1_w = net.base_resnet.base.conv1.weight.data
        print(f"Conv1 Std: {conv1_w.std().item():.6f}")
    except: pass
    print("-" * 30)

    if resume_checkpoint is not None:
        print('==> loading checkpoint {}'.format(resume_model_path))
        checkpoint = resume_checkpoint
        start_epoch = checkpoint.get('epoch', 0) if isinstance(checkpoint, dict) else 0
        state_dict = remap_odd_state_dict_keys(get_checkpoint_state_dict(checkpoint))
        missing, unexpected = net.load_state_dict(state_dict, strict=False)
        if len(missing) > 0:
            print(f'==> warning: missing keys: {len(missing)}')
        if len(unexpected) > 0:
            print(f'==> warning: unexpected keys: {len(unexpected)}')
        print('==> loaded checkpoint {} (epoch {})'.format(
            resume_model_path,
            checkpoint.get('epoch', 'unknown') if isinstance(checkpoint, dict) else 'unknown'
        ))

    criterion_id = nn.CrossEntropyLoss()
    criterion_atten = AttentionLoss()
    criterion_odd = nn.CrossEntropyLoss()
    loader_batch = args.batch_size * args.num_pos
    criterion_tri = OriTripletLoss(batch_size=loader_batch, margin=args.margin)

    criterion_id.to(device)
    criterion_tri.to(device)
    criterion_atten.to(device)
    criterion_odd.to(device)

    optimizer_odd_d = None
    if args.optim == 'sgd':
        ignored_params = list(map(id, net.bottleneck.parameters())) \
                         + list(map(id, net.classifier.parameters()))
        if args.use_odd_branch and hasattr(net, 'odd_module'):
            ignored_params = ignored_params + list(map(id, net.odd_module.discriminator.parameters()))
        base_params = filter(lambda p: id(p) not in ignored_params, net.parameters())
        optimizer = optim.SGD([
            {'params': base_params, 'lr': 0.1 * args.lr},
            {'params': net.bottleneck.parameters(), 'lr': args.lr},
            {'params': net.classifier.parameters(), 'lr': args.lr}],
            weight_decay=5e-4, momentum=0.9, nesterov=True)
        if args.use_odd_branch and hasattr(net, 'odd_module'):
            optimizer_odd_d = optim.SGD(
                net.odd_module.discriminator.parameters(),
                lr=args.odd_disc_lr,
                weight_decay=5e-4,
                momentum=0.9,
                nesterov=True,
            )

    def adjust_learning_rate(optimizer, epoch):
        if epoch < 10:
            lr = args.lr * (epoch + 1) / 10
        elif epoch >= 10 and epoch < 20:
            lr = args.lr
        elif epoch >= 20 and epoch < 50:
            lr = args.lr * 0.1
        elif epoch >= 50:
            lr = args.lr * 0.01
        optimizer.param_groups[0]['lr'] = 0.1 * lr
        for i in range(len(optimizer.param_groups) - 1):
            optimizer.param_groups[i + 1]['lr'] = lr
        return lr

    def train(epoch):
        current_lr = adjust_learning_rate(optimizer, epoch)
        train_loss = AverageMeter()
        id_loss = AverageMeter()
        tri_loss = AverageMeter()
        atten_loss = AverageMeter()
        part_loss = AverageMeter()
        odd_u_loss = AverageMeter()
        odd_d_loss = AverageMeter()
        data_time = AverageMeter()
        batch_time = AverageMeter()
        correct = 0
        total = 0

        net.train()
        end = time.time()
        accum_iter = max(1, args.accum_iter)
        odd_iter_day = iter(odd_loader_day) if odd_loader_day is not None else None
        odd_iter_night = iter(odd_loader_night) if odd_loader_night is not None else None

        def forward_pool_single(inp, inp_raw, modal_id):
            out = net(inp, inp_raw, inp, inp_raw, modal_id)
            if isinstance(out, (list, tuple)):
                return out[0]
            return out
        
        for batch_idx, batch in enumerate(trainloader):
            # --- 通用解包 (关键修正) ---
            if isinstance(batch, (list, tuple)):
                # 取前6个，防止 data_loader 返回多余参数
                input1, input2, input01, input02, label1, label2 = batch[:6]
            else: 
                continue
            
            labels = torch.cat((label1, label2), 0)
            input1 = Variable(input1.cuda())
            input2 = Variable(input2.cuda())
            input01 = Variable(input01.cuda())
            input02 = Variable(input02.cuda())
            labels = Variable(labels.cuda())
            data_time.update(time.time() - end)

            loss_odd_d = torch.tensor(0.0, device=labels.device)
            loss_odd_u = torch.tensor(0.0, device=labels.device)
            odd_batch = None
            odd_modal_id = None
            odd_has_any_loader = (odd_loader_day is not None) or (odd_loader_night is not None)
            run_odd = (
                args.use_odd_branch
                and odd_has_any_loader
                and hasattr(net, 'odd_embed')
                and (batch_idx % max(1, args.odd_update_interval) == 0)
            )
            if run_odd:
                prefer_day = ((batch_idx // max(1, args.odd_update_interval)) % 2 == 0)
                fetch_order = [('day', 1), ('night', 2)] if prefer_day else [('night', 2), ('day', 1)]
                for modal_name, modal_id in fetch_order:
                    if modal_name == 'day' and odd_loader_day is not None:
                        odd_batch, odd_iter_day = fetch_next_batch(odd_loader_day, odd_iter_day)
                        odd_modal_id = modal_id
                        break
                    if modal_name == 'night' and odd_loader_night is not None:
                        odd_batch, odd_iter_night = fetch_next_batch(odd_loader_night, odd_iter_night)
                        odd_modal_id = modal_id
                        break

            if run_odd and odd_batch is not None and odd_modal_id is not None:
                same_a, same_a_raw, same_b, same_b_raw, odd_i, odd_raw, _, odd_margin = odd_batch
                same_a = same_a.cuda(non_blocking=True)
                same_a_raw = same_a_raw.cuda(non_blocking=True)
                same_b = same_b.cuda(non_blocking=True)
                same_b_raw = same_b_raw.cuda(non_blocking=True)
                odd_i = odd_i.cuda(non_blocking=True)
                odd_raw = odd_raw.cuda(non_blocking=True)

                if same_a.size(0) < 2:
                    raise RuntimeError(
                        f'Odd batch size must be >=2 for BN stability, got {same_a.size(0)}. '
                        f'Please decrease --odd-batch or provide more odd rows.'
                    )

                if optimizer_odd_d is not None:
                    for p in net.odd_module.discriminator.parameters():
                        p.requires_grad_(True)
                    optimizer_odd_d.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        pool_a = forward_pool_single(same_a, same_a_raw, odd_modal_id)
                        pool_b = forward_pool_single(same_b, same_b_raw, odd_modal_id)
                        pool_o = forward_pool_single(odd_i, odd_raw, odd_modal_id)
                        z_a = net.odd_embed(pool_a).detach()
                        z_b = net.odd_embed(pool_b).detach()
                        z_o = net.odd_embed(pool_o).detach()
                    z_list = [z_a, z_b, z_o]
                    perm = ODD_PERMUTATIONS[np.random.randint(len(ODD_PERMUTATIONS))]
                    target_cls = perm.index(2)
                    logits_d = net.odd_discriminate(z_list[perm[0]], z_list[perm[1]], z_list[perm[2]])
                    targets = torch.full((logits_d.size(0),), target_cls, dtype=torch.long, device=logits_d.device)
                    loss_odd_d = criterion_odd(logits_d, targets)
                    loss_odd_d.backward()
                    optimizer_odd_d.step()
                    for p in net.odd_module.discriminator.parameters():
                        p.requires_grad_(False)

                pool_a = forward_pool_single(same_a, same_a_raw, odd_modal_id)
                pool_b = forward_pool_single(same_b, same_b_raw, odd_modal_id)
                pool_o = forward_pool_single(odd_i, odd_raw, odd_modal_id)
                z_a = net.odd_embed(pool_a)
                z_b = net.odd_embed(pool_b)
                z_o = net.odd_embed(pool_o)
                z_list = [z_a, z_b, z_o]
                perm = ODD_PERMUTATIONS[np.random.randint(len(ODD_PERMUTATIONS))]
                logits_u = net.odd_discriminate(z_list[perm[0]], z_list[perm[1]], z_list[perm[2]])
                loss_odd_u = odd_uniform_loss(logits_u)
                if optimizer_odd_d is None and hasattr(net, 'odd_module'):
                    for p in net.odd_module.discriminator.parameters():
                        p.requires_grad_(True)

            outputs = net(input1, input01, input2, input02)
            if isinstance(outputs, (list, tuple)) and len(outputs) == 4:
                feat, out0, x_fc, part_logits = outputs
            else:
                feat, out0, x_fc = outputs
                part_logits = None
            loss_id = criterion_id(out0, labels.long())
            tri_out = criterion_tri(feat, labels)
            if isinstance(tri_out, (list, tuple)):
                loss_tri, batch_acc = tri_out
            else:
                loss_tri = tri_out
                batch_acc = 0
            loss_atten = criterion_atten(x_fc)
            loss_part = torch.tensor(0.0, device=labels.device)
            if part_logits is not None:
                for logit in part_logits:
                    loss_part = loss_part + criterion_id(logit, labels)
                loss_part = loss_part / len(part_logits)

            correct += (batch_acc / 2)
            _, predicted = out0.max(1)
            correct += (predicted.eq(labels).sum().item() / 2)

            odd_weight = 0.0
            if args.use_odd_branch and odd_has_any_loader:
                odd_weight = args.odd_lambda * min(1.0, float(epoch + 1) / max(1, args.odd_warmup_epochs))

            loss = loss_id + loss_tri + loss_atten + 0.5 * loss_part + odd_weight * loss_odd_u
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss.update(loss.item(), 2 * input1.size(0))
            id_loss.update(loss_id.item(), 2 * input1.size(0))
            tri_loss.update(loss_tri.item(), 2 * input1.size(0))
            atten_loss.update(loss_atten.item(), 2 * input1.size(0))
            part_loss.update(loss_part.item(), 2 * input1.size(0))
            odd_u_loss.update(loss_odd_u.item(), 2 * input1.size(0))
            odd_d_loss.update(loss_odd_d.item(), 2 * input1.size(0))
            total += labels.size(0)

            batch_time.update(time.time() - end)
            end = time.time()

            if batch_idx % 50 == 0:
                print('Epoch: [{}][{}/{}] '
                      'Time: {batch_time.val:.3f} ({batch_time.avg:.3f}) '
                      'lr:{:.3f} '
                      'Loss: {train_loss.val:.4f} ({train_loss.avg:.4f}) '
                      'iLoss: {id_loss.val:.4f} ({id_loss.avg:.4f}) '
                      'TLoss: {tri_loss.val:.4f} ({tri_loss.avg:.4f}) '
                      'Aloss: {atten_loss.val:.4f} ({atten_loss.avg:.4f}) '
                      'PLoss: {part_loss.val:.4f} ({part_loss.avg:.4f}) '
                      'OU: {odd_u_loss.val:.4f} ({odd_u_loss.avg:.4f}) '
                      'OD: {odd_d_loss.val:.4f} ({odd_d_loss.avg:.4f}) '
                      'Accu: {:.2f}'.format(
                    epoch, batch_idx, len(trainloader), current_lr,
                    100. * correct / total, batch_time=batch_time,
                    train_loss=train_loss, id_loss=id_loss, tri_loss=tri_loss, atten_loss=atten_loss, part_loss=part_loss,
                    odd_u_loss=odd_u_loss, odd_d_loss=odd_d_loss))
                model_ref = net.module if hasattr(net, 'module') else net
                att_stats = getattr(model_ref, 'last_part_att_stats', None)
                if att_stats is not None:
                    print('[Att] min={:.6f} max={:.6f} mean={:.6f} std={:.6f} '
                          'sum_h=[{:.6f},{:.6f}] h={}'.format(
                        att_stats['min'], att_stats['max'], att_stats['mean'], att_stats['std'],
                        att_stats['sum_h_min'], att_stats['sum_h_max'], att_stats['h']), flush=True)

        writer.add_scalar('total_loss', train_loss.avg, epoch)
        writer.add_scalar('id_loss', id_loss.avg, epoch)
        writer.add_scalar('tri_loss', tri_loss.avg, epoch)
        writer.add_scalar('part_loss', part_loss.avg, epoch)
        writer.add_scalar('odd_uniform_loss', odd_u_loss.avg, epoch)
        writer.add_scalar('odd_discriminator_loss', odd_d_loss.avg, epoch)
        writer.add_scalar('lr', current_lr, epoch)

    def test(epoch):
        net.eval()
        print('Extracting Gallery Feature...')
        start = time.time()
        ptr = 0
        gall_feat = np.zeros((ngall, 2048))
        gall_feat_att = np.zeros((ngall, 2048))
        with torch.no_grad():
            for batch_idx, (input, input1, label) in enumerate(gall_loader):
                batch_num = input.size(0)
                input = Variable(input.cuda())
                input1 = Variable(input1.cuda())
                feat, feat_att = net(input, input1, input, input1, test_mode[0])
                gall_feat[ptr:ptr + batch_num, :] = feat.detach().cpu().numpy()
                gall_feat_att[ptr:ptr + batch_num, :] = feat_att.detach().cpu().numpy()
                ptr = ptr + batch_num
        print('Extracting Time:\t {:.3f}'.format(time.time() - start))

        net.eval()
        print('Extracting Query Feature...')
        start = time.time()
        ptr = 0
        query_feat = np.zeros((nquery, 2048))
        query_feat_att = np.zeros((nquery, 2048))
        with torch.no_grad():
            for batch_idx, (input, input1, label) in enumerate(query_loader):
                batch_num = input.size(0)
                input = Variable(input.cuda())
                input1 = Variable(input1.cuda())
                feat, feat_att = net(input, input1, input, input1, test_mode[1])
                query_feat[ptr:ptr + batch_num, :] = feat.detach().cpu().numpy()
                query_feat_att[ptr:ptr + batch_num, :] = feat_att.detach().cpu().numpy()
                ptr = ptr + batch_num
        print('Extracting Time:\t {:.3f}'.format(time.time() - start))

        start = time.time()
        distmat = np.matmul(query_feat, np.transpose(gall_feat))
        distmat_att = np.matmul(query_feat_att, np.transpose(gall_feat_att))

        if dataset == 'dn348':
            cmc, mAP, mINP = eval_regdb(-distmat, query_label, gall_label)
            cmc_att, mAP_att, mINP_att = eval_regdb(-distmat_att, query_label, gall_label)
        
        print('Evaluation Time:\t {:.3f}'.format(time.time() - start))
        writer.add_scalar('rank1', cmc[0], epoch)
        writer.add_scalar('mAP', mAP, epoch)
        writer.add_scalar('mINP', mINP, epoch)
        return cmc, mAP, mINP, cmc_att, mAP_att, mINP_att

    print('==> Start Training...')
    best_result = {
        'best_rank1': 0.0,
        'best_map': 0.0,
        'best_minp': 0.0,
        'best_metric': best_metric,
        'best_epoch': best_epoch,
        'fitness': 0.0,
    }
    for epoch in range(start_epoch, args.max_epoch + 1):
        print('==> Preparing Data Loader...')
        sampler = IdentitySampler(trainset.train_color_label, \
                                  trainset.train_thermal_label, color_pos, thermal_pos, args.num_pos, args.batch_size,
                                  epoch)
        trainset.cIndex = sampler.index1
        trainset.tIndex = sampler.index2
        
        loader_batch = args.batch_size * args.num_pos
        trainloader = data.DataLoader(trainset, batch_size=loader_batch, \
                                      sampler=sampler, num_workers=args.workers, drop_last=True)

        train(epoch)

        should_eval = (
            epoch > 0
            and (
                epoch % max(1, args.eval_interval) == 0
                or epoch == args.max_epoch
            )
        )
        if should_eval:
            print('Test Epoch: {}'.format(epoch))
            cmc, mAP, mINP, cmc_att, mAP_att, mINP_att = test(epoch)
            
            # 以 POOL/FC 两者中更高的 Rank-1 作为 best 判据
            current_best_acc = max(cmc[0], cmc_att[0])
            current_best_metric = 'POOL' if cmc[0] >= cmc_att[0] else 'FC'
            current_best_map = mAP if current_best_metric == 'POOL' else mAP_att
            current_best_minp = mINP if current_best_metric == 'POOL' else mINP_att
            current_fitness = 0.7 * current_best_acc + 0.3 * current_best_map
            if current_best_acc > best_acc:
                best_acc = current_best_acc
                best_metric = current_best_metric
                best_epoch = epoch
                best_result = {
                    'best_rank1': float(current_best_acc),
                    'best_map': float(current_best_map),
                    'best_minp': float(current_best_minp),
                    'best_metric': best_metric,
                    'best_epoch': int(best_epoch),
                    'fitness': float(current_fitness),
                }
                state = {
                    'net': net.state_dict(),
                    'cmc': cmc,
                    'cmc_att': cmc_att,
                    'mAP': mAP,
                    'mAP_att': mAP_att,
                    'epoch': epoch,
                    'best_metric': best_metric,
                    'best_acc': best_acc,
                    'config': {
                        'use_wavelet': args.use_wavelet,
                        'use_lfaa': args.use_lfaa,
                        'use_odd_branch': args.use_odd_branch,
                        'odd_dim': args.odd_dim,
                        'odd_alpha': args.odd_alpha,
                        'odd_fusion_type': args.odd_fusion_type,
                        'odd_conf_position': args.odd_conf_position,
                        'odd_use_attention': args.odd_use_attention,
                        'odd_use_skip': args.odd_use_skip,
                    },
                }
                if not args.search_mode:
                    torch.save(state, checkpoint_path + suffix + '_best.t')

            if epoch > 10 and epoch % args.save_epoch == 0:
                state = {
                    'net': net.state_dict(),
                    'cmc': cmc,
                    'mAP': mAP,
                    'epoch': epoch,
                    'config': {
                        'use_wavelet': args.use_wavelet,
                        'use_lfaa': args.use_lfaa,
                        'use_odd_branch': args.use_odd_branch,
                        'odd_dim': args.odd_dim,
                        'odd_alpha': args.odd_alpha,
                        'odd_fusion_type': args.odd_fusion_type,
                        'odd_conf_position': args.odd_conf_position,
                        'odd_use_attention': args.odd_use_attention,
                        'odd_use_skip': args.odd_use_skip,
                    },
                }
                if not args.search_mode:
                    torch.save(state, checkpoint_path + suffix + '_epoch_{}.t'.format(epoch))

            print('POOL:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
                cmc[0], cmc[4], cmc[9], cmc[19], mAP, mINP))
            print('FC:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%}| Rank-20: {:.2%}| mAP: {:.2%}| mINP: {:.2%}'.format(
                cmc_att[0], cmc_att[4], cmc_att[9], cmc_att[19], mAP_att, mINP_att))
            print('Best Epoch [{}] | Best Metric: {} Rank-1 {:.2%}'.format(best_epoch, best_metric, best_acc))

    if args.search_output:
        search_dir = os.path.dirname(args.search_output)
        if search_dir and not os.path.isdir(search_dir):
            os.makedirs(search_dir)
        payload = build_search_payload(args, best_result)
        with open(args.search_output, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        print(
            'SEARCH_RESULT fitness={fitness:.6f} rank1={best_rank1:.6f} map={best_map:.6f} metric={best_metric} epoch={best_epoch}'.format(
                **payload
            )
        )
