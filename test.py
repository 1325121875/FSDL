from __future__ import print_function
import argparse
import os
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.autograd import Variable
import torch.utils.data as data
import torchvision.transforms as transforms
import shutil
import numpy as np

# 兼容性导入
from data_loader import DN348Data, TestDataOld1
from data_manager import GenIdx, process_test_dn348
from eval_metrics import eval_regdb
from model import embed_net
from utils import *

# 尝试导入 Re-Ranking
try:
    from re_ranking import re_ranking
except ImportError:
    re_ranking = None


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

parser = argparse.ArgumentParser(description='PyTorch DN348 Testing')
parser.add_argument('--dataset', default='dn348', help='dataset name (fixed to dn348)')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate, 0.00035 for adam')
parser.add_argument('--optim', default='sgd', type=str, help='optimizer')
parser.add_argument('--arch', default='resnet50', type=str, help='network baseline:resnet18 or resnet50')
parser.add_argument('--resume', '-r', default='', type=str, help='resume from checkpoint')
parser.add_argument('--test-only', action='store_true', help='test only')
parser.add_argument('--model_path', default='save_model/', type=str, help='model save path')
parser.add_argument('--save_epoch', default=20, type=int, metavar='s', help='save model every 10 epochs')
parser.add_argument('--log_path', default='log/', type=str, help='log save path')
parser.add_argument('--vis_log_path', default='log/vis_log/', type=str, help='log save path')
parser.add_argument('--workers', default=4, type=int, metavar='N', help='number of data loading workers')
parser.add_argument('--img_w', default=256, type=int, metavar='imgw', help='img width')
parser.add_argument('--img_h', default=256, type=int, metavar='imgh', help='img height')
parser.add_argument('--batch-size', default=8, type=int, metavar='B', help='training batch size')
parser.add_argument('--test-batch', default=64, type=int, metavar='tb', help='testing batch size')
parser.add_argument('--method', default='agw', type=str, metavar='m', help='method type: base or agw')
parser.add_argument('--margin', default=0.3, type=float, metavar='margin', help='triplet loss margin')
parser.add_argument('--num_pos', default=4, type=int, help='num of pos per identity in each modality')
parser.add_argument('--trial', default=1, type=int, metavar='t', help='trial (only for RegDB dataset)')
parser.add_argument('--seed', default=0, type=int, metavar='t', help='random seed')
parser.add_argument('--gpu', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
parser.add_argument('--mode', default='all', type=str, help='all or indoor for sysu')
parser.add_argument('--tvsearch', action='store_true', help='whether thermal to visible search on RegDB')
parser.add_argument('--dn-direction', default='day2night', choices=['day2night', 'night2day'], help='DN348 evaluation direction')
parser.add_argument('--odd-dim', default=256, type=int, help='odd embedding dimension')
parser.add_argument('--odd-alpha', default=0.3, type=float, help='fusion weight for odd feature')
parser.add_argument('--odd-fusion-type', default='add', choices=['add', 'concat', 'gated_add'], help='odd fusion operator')
parser.add_argument('--odd-conf-position', default='none', choices=['none', 'before_proj', 'after_proj', 'before_fusion'], help='odd confidence placement')

add_tristate_bool_arg(
    parser, 'wavelet', 'use_wavelet',
    'record WaveletMix status from CLI for compatibility (train-only switch)',
    'record disabled WaveletMix status from CLI for compatibility (train-only switch)',
)
add_tristate_bool_arg(
    parser, 'lfaa', 'use_lfaa',
    'enable LFAA module when building test model',
    'disable LFAA module when building test model',
)
odd_group = parser.add_mutually_exclusive_group()
odd_group.add_argument(
    '--use-odd-branch', '--odd-branch',
    dest='use_odd_branch', action='store_true',
    help='enable odd branch when building test model',
)
odd_group.add_argument(
    '--no-use-odd-branch', '--no-odd-branch',
    dest='use_odd_branch', action='store_false',
    help='disable odd branch when building test model',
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

dataset = args.dataset
if dataset != 'dn348':
    raise ValueError("当前脚本仅支持 dn348 数据集")

data_path = '/root/DNDM1-门控/bigpoint/dn348'
n_class = 1574  
test_mode = [2, 1]  # [2, 1]: day to night; [1, 2]: night to day
device = 'cuda' if torch.cuda.is_available() else 'cpu'

checkpoint = None
model_path = ''
if len(args.resume) > 0:
    if os.path.isfile(args.resume):
        model_path = args.resume
    else:
        model_path = os.path.join(args.model_path, args.resume)
    if os.path.isfile(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
    else:
        print('==> no checkpoint found at {}'.format(model_path))

args.use_wavelet = infer_module_flag(
    args.use_wavelet, checkpoint, 'use_wavelet', (), True
)
args.use_lfaa = infer_module_flag(
    args.use_lfaa, checkpoint, 'use_lfaa', 'lfaa.', True
)
args.use_odd_branch = infer_module_flag(
    args.use_odd_branch, checkpoint, 'use_odd_branch', ('odd_',), False
)
args.odd_use_attention = infer_module_flag(
    args.odd_use_attention, checkpoint, 'odd_use_attention', (), False
)
args.odd_use_skip = infer_module_flag(
    args.odd_use_skip, checkpoint, 'odd_use_skip', (), True
)
if checkpoint is not None and isinstance(checkpoint, dict):
    config = checkpoint.get('config', {})
    if isinstance(config, dict):
        if 'odd_fusion_type' in config and args.odd_fusion_type == 'add':
            args.odd_fusion_type = config['odd_fusion_type']
        if 'odd_conf_position' in config and args.odd_conf_position == 'none':
            args.odd_conf_position = config['odd_conf_position']
print('[Ablation] wavelet(train-only)={} | lfaa={} | odd={}'.format(
    args.use_wavelet, args.use_lfaa, args.use_odd_branch
))

print('==> Building model..')
# 注意：这里需要保持和训练一致的参数
if args.method == 'base':
    net = embed_net(
        n_class, no_local='off', gm_pool='off', arch=args.arch, wavelet=False,
        use_lfaa=args.use_lfaa,
        use_odd_branch=args.use_odd_branch, odd_dim=args.odd_dim, odd_alpha=args.odd_alpha,
        odd_fusion_type=args.odd_fusion_type, odd_conf_position=args.odd_conf_position,
        odd_use_attention=args.odd_use_attention, odd_use_skip=args.odd_use_skip,
    )
else:
    net = embed_net(
        n_class, no_local='on', gm_pool='on', arch=args.arch, wavelet=False,
        use_lfaa=args.use_lfaa,
        use_odd_branch=args.use_odd_branch, odd_dim=args.odd_dim, odd_alpha=args.odd_alpha,
        odd_fusion_type=args.odd_fusion_type, odd_conf_position=args.odd_conf_position,
        odd_use_attention=args.odd_use_attention, odd_use_skip=args.odd_use_skip,
    )
net.to(device)
cudnn.benchmark = True

print('==> Resuming from checkpoint..')
if checkpoint is not None:
    print('==> loading checkpoint {}'.format(model_path))
    state_dict = remap_odd_state_dict_keys(get_checkpoint_state_dict(checkpoint))
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    if len(missing) > 0:
        print(f'==> warning: missing keys: {len(missing)}')
    if len(unexpected) > 0:
        print(f'==> warning: unexpected keys: {len(unexpected)}')
    print('==> loaded checkpoint {} (epoch {})'.format(args.resume, checkpoint.get('epoch', 'unknown') if isinstance(checkpoint, dict) else 'unknown'))

print('==> Loading data..')
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform_test = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((args.img_h, args.img_w)),
    transforms.ToTensor(),
    normalize,
])

if args.dn_direction == 'day2night':
    query_modal = 'day'
    gall_modal = 'night'
else:
    query_modal = 'night'
    gall_modal = 'day'

query_img, query_label = process_test_dn348(data_path, modal=query_modal)
gall_img, gall_label = process_test_dn348(data_path, modal=gall_modal)

query_dir = os.path.join(data_path, query_modal)
gall_dir = os.path.join(data_path, gall_modal)

gallset = TestDataOld1(gall_dir, gall_img, gall_label, transform=transform_test, img_size=(args.img_w, args.img_h))
queryset = TestDataOld1(query_dir, query_img, query_label, transform=transform_test, img_size=(args.img_w, args.img_h))

gall_loader = data.DataLoader(gallset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)
query_loader = data.DataLoader(queryset, batch_size=args.test_batch, shuffle=False, num_workers=args.workers)

nquery = len(query_label)
ngall = len(gall_label)
print(f"Query: {nquery}, Gallery: {ngall}")

def extract_feat(loader, mode):
    net.eval()
    print(f'Extracting Feature...')
    start = time.time()
    ptr = 0
    feats_pool = None
    feats_fc = None
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if isinstance(batch, (list, tuple)):
                if len(batch) >= 3:
                    input, input1, label = batch[:3]
                else:
                    input, input1, label = batch
            else:
                input, input1, label = batch
            
            batch_num = input.size(0)
            input = Variable(input.cuda())
            input1 = Variable(input1.cuda())
            
            feat_pool, feat_fc = net(input, input1, input, input1, mode)
            
            # 初始化
            if feats_pool is None:
                dim_pool = feat_pool.size(1)
                dim_fc = feat_fc.size(1)
                total_num = len(loader.dataset)
                feats_pool = np.zeros((total_num, dim_pool))
                feats_fc = np.zeros((total_num, dim_fc))
            
            feats_pool[ptr:ptr + batch_num, :] = feat_pool.detach().cpu().numpy()
            feats_fc[ptr:ptr + batch_num, :] = feat_fc.detach().cpu().numpy()
            ptr += batch_num
            
    print('Time: {:.3f}s'.format(time.time() - start))
    return feats_pool, feats_fc

gall_feat_pool, gall_feat_fc = extract_feat(gall_loader, test_mode[0])
query_feat_pool, query_feat_fc = extract_feat(query_loader, test_mode[1])

# --- 关键修正：距离计算 ---
def compute_dist(q_feat, g_feat, use_rr=False):
    # 1. 计算相似度 (Cosine Similarity)
    # 假设特征未归一化，先做matmul
    # 如果模型里已经 l2norm 了，这里就是余弦相似度 [-1, 1]
    q_g_dist = np.matmul(q_feat, np.transpose(g_feat))
    q_q_dist = np.matmul(q_feat, np.transpose(q_feat))
    g_g_dist = np.matmul(g_feat, np.transpose(g_feat))
    
    if use_rr and re_ranking is not None:
        print(">> Applying Re-Ranking...")
        # 转换逻辑：将相似度 [-1, 1] 转为正数距离
        # Jaccard 距离通常需要正数输入
        # 公式：dist = 1 - sim
        # 这样：sim=1 -> dist=0 (完美)
        #       sim=-1 -> dist=2 (最差)
        # 这完全符合 re_ranking 的要求（越小越好，且非负）
        final_dist = re_ranking(1 - q_g_dist, 1 - q_q_dist, 1 - g_g_dist)
        return final_dist, "Re-Ranking"
    else:
        # 标准评测：输入负相似度 (-sim) 作为距离
        # eval_regdb 会按从小到大排序
        # -1 (最大相似) -> -(-1) = 1 ?? 不对
        # eval_regdb 代码通常直接接受 dist 矩阵，越小越好。
        # 如果原始代码传的是 -distmat (即 -sim)，那意味着它把 -1 (大相似) 当作 -1 (小距离)。这是对的。
        return -q_g_dist, "Standard"

# --- 评估 POOL ---
print("-" * 30)
print("Evaluating POOL Feature...")
# 1. 标准
dist_pool, name = compute_dist(query_feat_pool, gall_feat_pool, use_rr=False)
cmc, mAP, mINP = eval_regdb(dist_pool, query_label, gall_label)
print(f'[{name}] Rank-1: {cmc[0]:.2%} | mAP: {mAP:.2%}')

# 2. Re-Ranking
dist_pool_rr, name_rr = compute_dist(query_feat_pool, gall_feat_pool, use_rr=True)
cmc_rr, mAP_rr, mINP_rr = eval_regdb(dist_pool_rr, query_label, gall_label)
print(f'[{name_rr}] Rank-1: {cmc_rr[0]:.2%} | mAP: {mAP_rr:.2%}')

# --- 评估 FC ---
print("-" * 30)
print("Evaluating FC Feature...")
# 1. 标准
dist_fc, name = compute_dist(query_feat_fc, gall_feat_fc, use_rr=False)
cmc, mAP, mINP = eval_regdb(dist_fc, query_label, gall_label)
print(f'[{name}] Rank-1: {cmc[0]:.2%} | mAP: {mAP:.2%}')

# 2. Re-Ranking
dist_fc_rr, name_rr = compute_dist(query_feat_fc, gall_feat_fc, use_rr=True)
cmc_rr, mAP_rr, mINP_rr = eval_regdb(dist_fc_rr, query_label, gall_label)
print(f'[{name_rr}] Rank-1: {cmc_rr[0]:.2%} | mAP: {mAP_rr:.2%}')
