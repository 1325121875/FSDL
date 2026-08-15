import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from resnet import resnet50, resnet18 # 使用本地 resnet
from gen2 import Generator
from SEM import GradientComputation4
from LSM import *
from Net import *
import pdb

class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power
    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)
        out = x.div(norm)
        return out

class Non_local(nn.Module):
    def __init__(self, in_channels, reduc_ratio=2):
        super(Non_local, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = reduc_ratio//reduc_ratio
        self.g = nn.Sequential(
            nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0),
        )
        self.W = nn.Sequential(
            nn.Conv2d(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(self.in_channels),
        )
        nn.init.constant_(self.W[1].weight, 0.0)
        nn.init.constant_(self.W[1].bias, 0.0)
        self.theta = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.phi = nn.Conv2d(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        batch_size = x.size(0)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        f = torch.matmul(theta_x, phi_x)
        N = f.size(-1)
        f_div_C = f / N
        y = torch.matmul(f_div_C, g_x)
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])
        W_y = self.W(y)
        z = W_y + x
        return z

class LocalFrequencyAwareAggregation(nn.Module):
    def __init__(self, channels, parts=4, reduction=4, kernel_size=3):
        super(LocalFrequencyAwareAggregation, self).__init__()
        if parts < 1:
            raise ValueError("parts must be >= 1")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to keep size")
        hidden = max(channels // reduction, 8)
        self.parts = parts
        self.lowpass = nn.AvgPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        self.gate = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        low = self.lowpass(x)
        high = x - low
        x_parts = torch.chunk(x, self.parts, dim=2)
        low_parts = torch.chunk(low, self.parts, dim=2)
        high_parts = torch.chunk(high, self.parts, dim=2)
        out_parts = []
        for xp, lp, hp in zip(x_parts, low_parts, high_parts):
            e_low = lp.abs().mean(dim=(2, 3))
            e_high = hp.abs().mean(dim=(2, 3))
            g = self.gate(torch.cat([e_low, e_high], dim=1)).unsqueeze(-1).unsqueeze(-1)
            out_parts.append(xp * (1.0 + g))
        return torch.cat(out_parts, dim=2)


class ConfigurableOddModule(nn.Module):
    def __init__(
        self,
        pool_dim,
        odd_dim,
        odd_alpha=0.3,
        fusion_type='add',
        conf_position='none',
        use_attention=False,
        use_skip=True,
    ):
        super(ConfigurableOddModule, self).__init__()
        self.pool_dim = pool_dim
        self.odd_dim = odd_dim
        self.odd_alpha = odd_alpha
        self.fusion_type = fusion_type
        self.conf_position = conf_position
        self.use_attention = use_attention
        self.use_skip = use_skip

        self.proj = nn.Sequential(
            nn.Linear(pool_dim, pool_dim),
            nn.ReLU(inplace=True),
            nn.Linear(pool_dim, odd_dim),
        )
        self.discriminator = nn.Sequential(
            nn.Linear(odd_dim * 3, odd_dim),
            nn.ReLU(inplace=True),
            nn.Linear(odd_dim, 3),
        )
        self.up = nn.Linear(odd_dim, pool_dim, bias=False)
        nn.init.zeros_(self.up.weight)

        self.attention = None
        if self.use_attention:
            self.attention = nn.Sequential(
                nn.Linear(pool_dim, pool_dim),
                nn.ReLU(inplace=True),
                nn.Linear(pool_dim, pool_dim),
                nn.Sigmoid(),
            )

        self.conf_head_pre = None
        self.conf_head_post = None
        self.conf_head_fuse = None
        if self.conf_position == 'before_proj':
            self.conf_head_pre = nn.Sequential(
                nn.Linear(pool_dim, max(pool_dim // 4, 32)),
                nn.ReLU(inplace=True),
                nn.Linear(max(pool_dim // 4, 32), 1),
                nn.Sigmoid(),
            )
        elif self.conf_position == 'after_proj':
            self.conf_head_post = nn.Sequential(
                nn.Linear(odd_dim, max(odd_dim // 2, 16)),
                nn.ReLU(inplace=True),
                nn.Linear(max(odd_dim // 2, 16), 1),
                nn.Sigmoid(),
            )
        elif self.conf_position == 'before_fusion':
            self.conf_head_fuse = nn.Sequential(
                nn.Linear(odd_dim, max(odd_dim // 2, 16)),
                nn.ReLU(inplace=True),
                nn.Linear(max(odd_dim // 2, 16), 1),
                nn.Sigmoid(),
            )

        self.concat_fuse = None
        self.gate = None
        if self.fusion_type == 'concat':
            self.concat_fuse = nn.Linear(pool_dim + odd_dim, pool_dim)
        elif self.fusion_type == 'gated_add':
            self.gate = nn.Sequential(
                nn.Linear(pool_dim + odd_dim, pool_dim),
                nn.Sigmoid(),
            )

    def preprocess_pool(self, pool_feat):
        feat = pool_feat
        if self.attention is not None:
            att = self.attention(feat)
            feat = feat * (1.0 + att)
        if self.conf_head_pre is not None:
            conf = self.conf_head_pre(feat)
            feat = feat * conf
        return feat

    def embed(self, pool_feat):
        feat = self.preprocess_pool(pool_feat)
        odd_z = self.proj(feat)
        odd_z = F.normalize(odd_z, p=2, dim=1)
        if self.conf_head_post is not None:
            odd_z = odd_z * self.conf_head_post(odd_z)
        return odd_z

    def discriminate(self, z_same_a, z_same_b, z_odd):
        z = torch.cat([z_same_a, z_same_b, z_odd], dim=1)
        return self.discriminator(z)

    def fuse(self, pool_feat, odd_z):
        weighted_odd = odd_z
        if self.conf_head_fuse is not None:
            weighted_odd = weighted_odd * self.conf_head_fuse(weighted_odd)

        if self.fusion_type == 'add':
            odd_feat = self.up(weighted_odd)
            return pool_feat + self.odd_alpha * odd_feat if self.use_skip else self.odd_alpha * odd_feat

        if self.fusion_type == 'concat':
            fused = self.concat_fuse(torch.cat([pool_feat, self.odd_alpha * weighted_odd], dim=1))
            return pool_feat + fused if self.use_skip else fused

        if self.fusion_type == 'gated_add':
            odd_feat = self.up(weighted_odd)
            gate = self.gate(torch.cat([pool_feat, weighted_odd], dim=1))
            fused = self.odd_alpha * gate * odd_feat
            return pool_feat + fused if self.use_skip else fused

        raise ValueError(f'Unsupported odd fusion type: {self.fusion_type}')

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.zeros_(m.bias.data)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.01)
        init.zeros_(m.bias.data)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0, 0.001)
        if m.bias:
            init.zeros_(m.bias.data)

class visible_module(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(visible_module, self).__init__()
        if arch == 'resnet18':
            model_v = resnet18(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        else:
            model_v = resnet50(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        self.visible = model_v
    def forward(self, x, x01):
        x = self.visible.conv1(x)
        x = self.visible.bn1(x)
        x = self.visible.relu(x)
        x = self.visible.maxpool(x)
        b, c, h, w = x.shape
        mask1 = torch.zeros(b, 1, h, w).to(x.device)
        x1 = torch.cat([x, mask1], dim=1)
        return x, x1

class thermal_module(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(thermal_module, self).__init__()
        if arch == 'resnet18':
            model_t = resnet18(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        else:
            model_t = resnet50(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        self.thermal = model_t
        self.kernel = torch.nn.Parameter(torch.ones(1, 1, 3, 3), requires_grad=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    def forward(self, x, x01):
        x = self.thermal.conv1(x)
        x = self.thermal.bn1(x)
        x = self.thermal.relu(x)
        x = self.thermal.maxpool(x)
        x01 = 0.114*x01[:,:,:,0:1] + 0.587*x01[:,:,:,1:2] + 0.299*x01[:,:,:,2:3]
        x01 = x01.permute(0, 3, 1, 2)
        mask = (x01 > 220).float()
        filled = F.conv2d(mask, self.kernel, padding=1) > 8.0
        filled = F.conv2d(filled.float(), self.kernel, padding=1) < 1.0
        mask = (filled.squeeze(1) == 0).float().unsqueeze(1)
        mask = self.maxpool(self.maxpool(mask))
        x1 = torch.cat([x, mask], dim=1)
        return x, x1

class base_resnet(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(base_resnet, self).__init__()
        if arch == 'resnet18':
            model_base = resnet18(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        else:
            model_base = resnet50(pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1)
        model_base.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.base = model_base
    def forward(self, x):
        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.base.layer3(x)
        x = self.base.layer4(x)
        return x

class embed_net(nn.Module):
    # --- 关键修改：增加 **kwargs 以兼容 train.py ---
    def __init__(self,  class_num, no_local= 'on', gm_pool = 'on', arch='resnet50', **kwargs):
        super(embed_net, self).__init__()
        pretrained_backbone = kwargs.get('pretrained_backbone', True)
        self.thermal_module = thermal_module(arch=arch, pretrained=pretrained_backbone)
        self.visible_module = visible_module(arch=arch, pretrained=pretrained_backbone)
        self.base_resnet = base_resnet(arch=arch, pretrained=pretrained_backbone)
        self.non_local = no_local
        self.demo = Net(input_nc=3, output_nc=3)
        self.genA2B = Generator(input_nc=200)
        self.SEM4 = GradientComputation4()
        self.LSM = LSM()

        if self.non_local =='on':
            layers=[3, 4, 6, 3]
            non_layers=[0,2,3,0]
            self.NL_1 = nn.ModuleList([Non_local(256) for i in range(non_layers[0])])
            self.NL_1_idx = sorted([layers[0] - (i + 1) for i in range(non_layers[0])])
            self.NL_2 = nn.ModuleList([Non_local(512) for i in range(non_layers[1])])
            self.NL_2_idx = sorted([layers[1] - (i + 1) for i in range(non_layers[1])])
            self.NL_3 = nn.ModuleList([Non_local(1024) for i in range(non_layers[2])])
            self.NL_3_idx = sorted([layers[2] - (i + 1) for i in range(non_layers[2])])
            self.NL_4 = nn.ModuleList([Non_local(2048) for i in range(non_layers[3])])
            self.NL_4_idx = sorted([layers[3] - (i + 1) for i in range(non_layers[3])])

        pool_dim = 2048
        self.l2norm = Normalize(2)
        self.bottleneck = nn.BatchNorm1d(pool_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(pool_dim, class_num, bias=False)
        self.classifier1 = nn.Linear(256, pool_dim, bias=False)
        self.classifier2 = nn.Linear(512, pool_dim, bias=False)
        self.classifier3 = nn.Linear(1024, pool_dim, bias=False)
        self.classifier4 = nn.Linear(2048, pool_dim, bias=False)
        self.part_num = 4
        self.use_odd_branch = kwargs.get('use_odd_branch', False)
        self.odd_dim = kwargs.get('odd_dim', 256)
        self.odd_alpha = kwargs.get('odd_alpha', 0.3)
        self.odd_fusion_type = kwargs.get('odd_fusion_type', 'add')
        self.odd_conf_position = kwargs.get('odd_conf_position', 'none')
        self.odd_use_attention = kwargs.get('odd_use_attention', False)
        self.odd_use_skip = kwargs.get('odd_use_skip', True)
        self.use_lfaa = kwargs.get('use_lfaa', True)
        lfaa_parts = kwargs.get('lfaa_parts', self.part_num)
        lfaa_reduction = kwargs.get('lfaa_reduction', 4)
        lfaa_kernel_size = kwargs.get('lfaa_kernel_size', 3)
        self.lfaa = None
        if self.use_lfaa:
            self.lfaa = LocalFrequencyAwareAggregation(
                channels=pool_dim,
                parts=lfaa_parts,
                reduction=lfaa_reduction,
                kernel_size=lfaa_kernel_size,
            )
        self.part_bns = nn.ModuleList([nn.BatchNorm1d(pool_dim) for _ in range(self.part_num)])
        self.part_classifiers = nn.ModuleList(
            [nn.Linear(pool_dim, class_num, bias=False) for _ in range(self.part_num)]
        )
        self.bottleneck.apply(weights_init_kaiming)
        self.classifier.apply(weights_init_classifier)
        self.classifier1.apply(weights_init_classifier)
        self.classifier2.apply(weights_init_classifier)
        self.classifier3.apply(weights_init_classifier)
        self.classifier4.apply(weights_init_classifier)
        for bn in self.part_bns:
            bn.bias.requires_grad_(False)
            bn.apply(weights_init_kaiming)
        for cls in self.part_classifiers:
            cls.apply(weights_init_classifier)
        if self.use_odd_branch:
            self.odd_module = ConfigurableOddModule(
                pool_dim=pool_dim,
                odd_dim=self.odd_dim,
                odd_alpha=self.odd_alpha,
                fusion_type=self.odd_fusion_type,
                conf_position=self.odd_conf_position,
                use_attention=self.odd_use_attention,
                use_skip=self.odd_use_skip,
            )
            self.odd_module.proj.apply(weights_init_kaiming)
            self.odd_module.discriminator.apply(weights_init_kaiming)
            if self.odd_module.attention is not None:
                self.odd_module.attention.apply(weights_init_kaiming)
            if self.odd_module.conf_head_pre is not None:
                self.odd_module.conf_head_pre.apply(weights_init_kaiming)
            if self.odd_module.conf_head_post is not None:
                self.odd_module.conf_head_post.apply(weights_init_kaiming)
            if self.odd_module.conf_head_fuse is not None:
                self.odd_module.conf_head_fuse.apply(weights_init_kaiming)
            if self.odd_module.concat_fuse is not None:
                self.odd_module.concat_fuse.apply(weights_init_kaiming)
            if self.odd_module.gate is not None:
                self.odd_module.gate.apply(weights_init_kaiming)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.gm_pool = gm_pool

    def odd_embed(self, pool_feat):
        if not self.use_odd_branch:
            raise RuntimeError('odd branch is disabled')
        return self.odd_module.embed(pool_feat)

    def odd_discriminate(self, z_same_a, z_same_b, z_odd):
        if not self.use_odd_branch:
            raise RuntimeError('odd branch is disabled')
        return self.odd_module.discriminate(z_same_a, z_same_b, z_odd)

    def odd_fuse(self, pool_feat, odd_z):
        if not self.use_odd_branch:
            raise RuntimeError('odd branch is disabled')
        return self.odd_module.fuse(pool_feat, odd_z)

    def forward(self, x1, x01, x2, x02, modal=0):
        if modal == 0:
            x1, x01 = self.visible_module(x1, x01)
            x2, x02 = self.thermal_module(x2, x02)
            x = torch.cat((x1, x2), 0)
            x0 = torch.cat((x01, x02), 0)
            x, x_fc = self.LSM(x, x0)
        elif modal == 1:
            x1, x01  = self.visible_module(x1, x01)
            x, x_fc = self.LSM(x1, x01)
        elif modal == 2:
            x2, x02 = self.thermal_module(x2, x02)
            x, x_fc = self.LSM(x2, x02)

        if self.non_local == 'on':
            # Layer 1
            for idx, layer in enumerate(self.base_resnet.base.layer1):
                x = layer(x)
                if self.NL_1_idx and idx in self.NL_1_idx:
                    nl_idx = self.NL_1_idx.index(idx)
                    x = self.NL_1[nl_idx](x)
            x = self.SEM4(x)
            fc_1 = self.classifier1(x.permute(0,2,3,1))
            fc_1 = self.classifier(fc_1)
            x = self.genA2B(x,fc_1,self.training)

            # Layer 2
            for idx, layer in enumerate(self.base_resnet.base.layer2):
                x = layer(x)
                if self.NL_2_idx and idx in self.NL_2_idx:
                    nl_idx = self.NL_2_idx.index(idx)
                    x = self.NL_2[nl_idx](x)
            x = self.SEM4(x)
            fc_2 = self.classifier2(x.permute(0,2,3,1))
            fc_2 = self.classifier(fc_2)
            x = self.genA2B(x,fc_2,self.training)

            # Layer 3
            for idx, layer in enumerate(self.base_resnet.base.layer3):
                x = layer(x)
                if self.NL_3_idx and idx in self.NL_3_idx:
                    nl_idx = self.NL_3_idx.index(idx)
                    x = self.NL_3[nl_idx](x)
            x = self.SEM4(x)
            fc_3 = self.classifier3(x.permute(0,2,3,1))
            fc_3 = self.classifier(fc_3)
            x = self.genA2B(x,fc_3,self.training)

            # Layer 4
            for idx, layer in enumerate(self.base_resnet.base.layer4):
                x = layer(x)
                if self.NL_4_idx and idx in self.NL_4_idx:
                    nl_idx = self.NL_4_idx.index(idx)
                    x = self.NL_4[nl_idx](x)
            x = self.SEM4(x)
            fc_4 = self.classifier4(x.permute(0,2,3,1))
            fc_4 = self.classifier(fc_4)
            x = self.genA2B(x,fc_4,self.training)
        else:
            x = self.base_resnet(x)

        if self.lfaa is not None:
            x = self.lfaa(x)

        part_logits = None
        if self.training:
            part_logits = []
            parts = torch.chunk(x, self.part_num, dim=2)
            for i, p in enumerate(parts):
                p_pool = self.avgpool(p).view(p.size(0), -1)
                p_feat = self.part_bns[i](p_pool)
                part_logits.append(self.part_classifiers[i](p_feat))

        if self.gm_pool == 'on':
            b, c, h, w = x.shape
            x = x.view(b, c, -1)
            p = 3.0
            x_pool = (torch.mean(x**p, dim=-1) + 1e-12)**(1/p)
        else:
            x_pool = self.avgpool(x)
            x_pool = x_pool.view(x_pool.size(0), x_pool.size(1))

        if self.use_odd_branch:
            odd_z = self.odd_embed(x_pool)
            x_pool = self.odd_fuse(x_pool, odd_z)

        feat = self.bottleneck(x_pool)

        if self.training:
            return x_pool, self.classifier(feat), x_fc, part_logits
        else:
            return self.l2norm(x_pool), self.l2norm(feat)
