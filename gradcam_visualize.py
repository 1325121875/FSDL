import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

from model import embed_net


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


def infer_class_num(state_dict, default_value):
    if state_dict is None or 'classifier.weight' not in state_dict:
        return default_value
    return int(state_dict['classifier.weight'].shape[0])


def infer_modal(modal, image_path):
    if modal:
        return modal
    lower_path = image_path.lower()
    if f"{os.sep}night{os.sep}" in lower_path or "/night/" in lower_path or "\\night\\" in lower_path:
        return 'night'
    return 'day'


def load_image(image_path, img_h, img_w):
    image = Image.open(image_path).convert('RGB')
    image = image.resize((img_w, img_h), Image.LANCZOS)
    image_np = np.asarray(image, dtype=np.uint8)
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    input_tensor = transforms.ToTensor()(image_np)
    input_tensor = normalize(input_tensor).unsqueeze(0)
    raw_tensor = torch.from_numpy(image_np).unsqueeze(0).float()
    rgb_float = image_np.astype(np.float32) / 255.0
    return image_np, rgb_float, input_tensor, raw_tensor


def run_backbone_for_cam(net, input_tensor, raw_tensor, modal_id):
    if modal_id == 1:
        x1, x01 = net.visible_module(input_tensor, raw_tensor)
        x, _ = net.LSM(x1, x01)
    elif modal_id == 2:
        x2, x02 = net.thermal_module(input_tensor, raw_tensor)
        x, _ = net.LSM(x2, x02)
    else:
        raise ValueError(f'Unsupported modal id: {modal_id}')

    if net.non_local == 'on':
        for idx, layer in enumerate(net.base_resnet.base.layer1):
            x = layer(x)
            if net.NL_1_idx and idx in net.NL_1_idx:
                nl_idx = net.NL_1_idx.index(idx)
                x = net.NL_1[nl_idx](x)
        x = net.SEM4(x)
        fc_1 = net.classifier1(x.permute(0, 2, 3, 1))
        fc_1 = net.classifier(fc_1)
        x = net.genA2B(x, fc_1, net.training)

        for idx, layer in enumerate(net.base_resnet.base.layer2):
            x = layer(x)
            if net.NL_2_idx and idx in net.NL_2_idx:
                nl_idx = net.NL_2_idx.index(idx)
                x = net.NL_2[nl_idx](x)
        x = net.SEM4(x)
        fc_2 = net.classifier2(x.permute(0, 2, 3, 1))
        fc_2 = net.classifier(fc_2)
        x = net.genA2B(x, fc_2, net.training)

        for idx, layer in enumerate(net.base_resnet.base.layer3):
            x = layer(x)
            if net.NL_3_idx and idx in net.NL_3_idx:
                nl_idx = net.NL_3_idx.index(idx)
                x = net.NL_3[nl_idx](x)
        x = net.SEM4(x)
        fc_3 = net.classifier3(x.permute(0, 2, 3, 1))
        fc_3 = net.classifier(fc_3)
        x = net.genA2B(x, fc_3, net.training)

        for idx, layer in enumerate(net.base_resnet.base.layer4):
            x = layer(x)
            if net.NL_4_idx and idx in net.NL_4_idx:
                nl_idx = net.NL_4_idx.index(idx)
                x = net.NL_4[nl_idx](x)
        x = net.SEM4(x)
        fc_4 = net.classifier4(x.permute(0, 2, 3, 1))
        fc_4 = net.classifier(fc_4)
        x = net.genA2B(x, fc_4, net.training)
    else:
        x = net.base_resnet(x)

    if net.lfaa is not None:
        x = net.lfaa(x)

    activations = x
    activations.retain_grad()

    if net.gm_pool == 'on':
        b, c, h, w = x.shape
        x = x.view(b, c, -1)
        p = 3.0
        x_pool = (torch.mean(x ** p, dim=-1) + 1e-12) ** (1 / p)
    else:
        x_pool = net.avgpool(x).view(x.size(0), x.size(1))

    if net.use_odd_branch:
        odd_z = net.odd_embed(x_pool)
        x_pool = x_pool + net.odd_alpha * net.odd_up(odd_z)

    feat = net.bottleneck(x_pool)
    logits = net.classifier(feat)
    return logits, activations


def build_cam(activations):
    gradients = activations.grad
    if gradients is None:
        raise RuntimeError('Gradients were not captured for the target activations.')

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
    cam_min = cam.amin(dim=(2, 3), keepdim=True)
    cam_max = cam.amax(dim=(2, 3), keepdim=True)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
    return cam


def apply_jet_colormap(gray_map):
    x = np.clip(gray_map, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def save_visualizations(output_dir, stem, image_np, rgb_float, cam_map, alpha):
    heatmap = apply_jet_colormap(cam_map)
    overlay = np.clip((1.0 - alpha) * rgb_float + alpha * heatmap, 0.0, 1.0)
    panel = np.concatenate([rgb_float, heatmap, overlay], axis=1)

    Image.fromarray(image_np).save(os.path.join(output_dir, f'{stem}_input.jpg'))
    Image.fromarray((heatmap * 255).astype(np.uint8)).save(os.path.join(output_dir, f'{stem}_heatmap.jpg'))
    Image.fromarray((overlay * 255).astype(np.uint8)).save(os.path.join(output_dir, f'{stem}_overlay.jpg'))
    Image.fromarray((panel * 255).astype(np.uint8)).save(os.path.join(output_dir, f'{stem}_panel.jpg'))


def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM heatmaps for DN348 ReID model.')
    parser.add_argument('--image', required=True, help='path to the input image')
    parser.add_argument('--resume', required=True, help='checkpoint path')
    parser.add_argument('--output-dir', default='cam_output', help='directory to save generated images')
    parser.add_argument('--modal', choices=['day', 'night'], default=None, help='input image modality')
    parser.add_argument('--arch', default='resnet50', choices=['resnet18', 'resnet50'], help='backbone architecture')
    parser.add_argument('--method', default='agw', choices=['base', 'agw'], help='testing configuration')
    parser.add_argument('--img-w', default=256, type=int, help='image width')
    parser.add_argument('--img-h', default=256, type=int, help='image height')
    parser.add_argument('--class-num', default=1574, type=int, help='fallback number of identities')
    parser.add_argument('--target-class', default=None, type=int, help='classifier target id, default uses prediction')
    parser.add_argument('--alpha', default=0.55, type=float, help='overlay transparency')
    parser.add_argument('--device', default=None, help='device to run on, e.g. cpu or cuda:0')
    parser.add_argument('--odd-dim', default=256, type=int, help='odd embedding dimension')
    parser.add_argument('--odd-alpha', default=0.3, type=float, help='fusion weight for odd feature')
    parser.add_argument('--odd-fusion-type', default='add', choices=['add', 'concat', 'gated_add'], help='odd fusion operator')
    parser.add_argument('--odd-conf-position', default='none', choices=['none', 'before_proj', 'after_proj', 'before_fusion'], help='odd confidence placement')
    parser.add_argument('--use-lfaa', dest='use_lfaa', action='store_true', help='force enable LFAA')
    parser.add_argument('--no-use-lfaa', dest='use_lfaa', action='store_false', help='force disable LFAA')
    parser.add_argument('--use-odd-branch', dest='use_odd_branch', action='store_true', help='force enable odd branch')
    parser.add_argument('--no-use-odd-branch', dest='use_odd_branch', action='store_false', help='force disable odd branch')
    parser.add_argument('--odd-attention', dest='odd_use_attention', action='store_true', help='enable channel attention before odd projection')
    parser.add_argument('--no-odd-attention', dest='odd_use_attention', action='store_false', help='disable channel attention before odd projection')
    parser.add_argument('--odd-skip', dest='odd_use_skip', action='store_true', help='keep residual skip during odd fusion')
    parser.add_argument('--no-odd-skip', dest='odd_use_skip', action='store_false', help='remove residual skip during odd fusion')
    parser.set_defaults(use_lfaa=None, use_odd_branch=None, odd_use_attention=None, odd_use_skip=None)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.resume, map_location='cpu')
    state_dict = get_checkpoint_state_dict(checkpoint)
    class_num = infer_class_num(state_dict, args.class_num)

    args.use_lfaa = infer_module_flag(args.use_lfaa, checkpoint, 'use_lfaa', 'lfaa.', True)
    args.use_odd_branch = infer_module_flag(args.use_odd_branch, checkpoint, 'use_odd_branch', ('odd_',), False)
    args.odd_use_attention = infer_module_flag(args.odd_use_attention, checkpoint, 'odd_use_attention', (), False)
    args.odd_use_skip = infer_module_flag(args.odd_use_skip, checkpoint, 'odd_use_skip', (), True)
    if isinstance(checkpoint, dict):
        config = checkpoint.get('config', {})
        if isinstance(config, dict):
            if 'odd_fusion_type' in config and args.odd_fusion_type == 'add':
                args.odd_fusion_type = config['odd_fusion_type']
            if 'odd_conf_position' in config and args.odd_conf_position == 'none':
                args.odd_conf_position = config['odd_conf_position']

    if args.method == 'base':
        net = embed_net(
            class_num, no_local='off', gm_pool='off', arch=args.arch, wavelet=False,
            use_lfaa=args.use_lfaa,
            use_odd_branch=args.use_odd_branch, odd_dim=args.odd_dim,
            odd_alpha=args.odd_alpha, pretrained_backbone=False,
            odd_fusion_type=args.odd_fusion_type, odd_conf_position=args.odd_conf_position,
            odd_use_attention=args.odd_use_attention, odd_use_skip=args.odd_use_skip,
        )
    else:
        net = embed_net(
            class_num, no_local='on', gm_pool='on', arch=args.arch, wavelet=False,
            use_lfaa=args.use_lfaa,
            use_odd_branch=args.use_odd_branch, odd_dim=args.odd_dim,
            odd_alpha=args.odd_alpha, pretrained_backbone=False,
            odd_fusion_type=args.odd_fusion_type, odd_conf_position=args.odd_conf_position,
            odd_use_attention=args.odd_use_attention, odd_use_skip=args.odd_use_skip,
        )

    state_dict = remap_odd_state_dict_keys(state_dict)
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'Warning: missing keys: {len(missing)}')
    if unexpected:
        print(f'Warning: unexpected keys: {len(unexpected)}')

    net.to(device)
    net.eval()

    modal = infer_modal(args.modal, args.image)
    modal_id = 1 if modal == 'day' else 2
    image_np, rgb_float, input_tensor, raw_tensor = load_image(args.image, args.img_h, args.img_w)
    input_tensor = input_tensor.to(device)
    raw_tensor = raw_tensor.to(device)

    net.zero_grad(set_to_none=True)
    logits, activations = run_backbone_for_cam(net, input_tensor, raw_tensor, modal_id)
    target_class = args.target_class if args.target_class is not None else int(logits.argmax(dim=1).item())
    score = logits[:, target_class].sum()
    score.backward()

    cam = build_cam(activations)
    cam = F.interpolate(cam, size=(args.img_h, args.img_w), mode='bilinear', align_corners=False)
    cam_map = cam[0, 0].detach().cpu().numpy()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    save_visualizations(str(output_dir), stem, image_np, rgb_float, cam_map, args.alpha)

    probs = torch.softmax(logits.detach(), dim=1)
    print(f'image: {args.image}')
    print(f'modal: {modal}')
    print(f'target_class: {target_class}')
    print(f'confidence: {probs[0, target_class].item():.6f}')
    print(f'saved: {output_dir / (stem + "_panel.jpg")}')


if __name__ == '__main__':
    main()
