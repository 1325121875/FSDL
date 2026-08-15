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
import torchvision.transforms as transforms
import os
import numpy as np
import torch.multiprocessing as mp

# 解决Windows多进程问题
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

from data_loader import DN348Data, TestDataOld1
from data_manager import GenIdx, process_test_dn348
from eval_metrics import eval_regdb
from model import embed_net
from utils import AverageMeter, Logger, set_seed
from loss import OriTripletLoss, AttentionLoss
from tensorboardX import SummaryWriter
from random_erasing import RandomErasing


class IdentitySampler(data.sampler.Sampler):
    def __init__(self, train_color_label, train_thermal_label, color_pos, thermal_pos, num_pos, batch_size, epoch):
        np.random.seed(epoch)
        self.num_pos = num_pos
        self.batch_size = batch_size  # 每批次类别数
        self.color_pos = color_pos    # 白天模态样本索引（按类别分组）
        self.thermal_pos = thermal_pos# 晚上模态样本索引（按类别分组）
        self.color_label = train_color_label
        self.thermal_label = train_thermal_label
        self.unique_label = np.unique(self.color_label)
        self.n_classes = len(self.unique_label)
        
        self.index1 = []  # 白天模态采样索引
        self.index2 = []  # 晚上模态采样索引
        self._generate_indices()

    def _generate_indices(self):
        samples_per_batch = self.batch_size * self.num_pos  # 单模态每批次样本数
        for i in range(0, self.n_classes, self.batch_size):
            batch_labels = self.unique_label[i:i + self.batch_size]
            if len(batch_labels) == 0:
                break
            # 为每个类别采样指定数量的白天/晚上样本
            for label in batch_labels:
                # 白天模态采样
                if len(self.color_pos[label]) >= self.num_pos:
                    pos_idx = np.random.choice(self.color_pos[label], self.num_pos, replace=False)
                else:
                    pos_idx = np.random.choice(self.color_pos[label], self.num_pos, replace=True)
                self.index1.extend(pos_idx)
                # 晚上模态采样
                if len(self.thermal_pos[label]) >= self.num_pos:
                    pos_idx = np.random.choice(self.thermal_pos[label], self.num_pos, replace=False)
                else:
                    pos_idx = np.random.choice(self.thermal_pos[label], self.num_pos, replace=True)
                self.index2.extend(pos_idx)
        # 截断到完整批次（确保跨模态样本数匹配）
        total_samples = len(self.index1)
        valid_samples = (total_samples // samples_per_batch) * samples_per_batch
        if valid_samples < total_samples:
            self.index1 = self.index1[:valid_samples]
            self.index2 = self.index2[:valid_samples]
            print(f"调整索引长度为 {valid_samples} 以匹配批次大小")

    def __iter__(self):
        return iter(np.arange(len(self.index1)))

    def __len__(self):
        return len(self.index1)


if __name__ == '__main__':
    # 1. 参数配置（完全对齐原代码逻辑）
    parser = argparse.ArgumentParser(description='PyTorch DN348 Cross-Modal Training')
    parser.add_argument('--dataset', default='dn348', help='固定为dn348数据集')
    parser.add_argument('--lr', default=0.1, type=float, help='初始学习率（SGD优化器适配值）')
    parser.add_argument('--optim', default='sgd', type=str, help='优化器（默认SGD，原代码逻辑）')
    parser.add_argument('--arch', default='resnet50', type=str, help='网络结构（默认resnet50）')
    parser.add_argument('--resume', '-r', default='', type=str, help='从checkpoint恢复训练')
    parser.add_argument('--test-only', action='store_true', help='仅测试模式')
    parser.add_argument('--model_path', default='save_model/dn348/', type=str, help='模型保存路径')
    parser.add_argument('--save_epoch', default=20, type=int, help='模型保存间隔（每20轮）')
    parser.add_argument('--log_path', default='log/dn348/', type=str, help='训练日志保存路径')
    parser.add_argument('--vis_log_path', default='log/vis_log/dn348/', type=str, help='TensorBoard可视化日志路径')
    parser.add_argument('--workers', default=0, type=int, help='数据加载进程数（Windows下禁用多进程）')
    parser.add_argument('--img_w', default=256, type=int, help='图像宽度')
    parser.add_argument('--img_h', default=256, type=int, help='图像高度')
    parser.add_argument('--batch_size', default=2, type=int, help='每批次类别数（原代码核心参数）')
    parser.add_argument('--test-batch', default=32, type=int, help='测试批次大小')
    parser.add_argument('--method', default='agw', type=str, help='方法类型（agw/base，默认agw）')
    parser.add_argument('--margin', default=0.3, type=float, help='三元组损失margin（原代码默认0.3）')
    parser.add_argument('--erasing_p', default=0.5, type=float, help='随机擦除概率（原代码默认0.5）')
    parser.add_argument('--num_pos', default=4, type=int, help='每个类别采样样本数（单模态）')
    parser.add_argument('--trial', default=1, type=int, help='试验编号（DN348数据集适配）')
    parser.add_argument('--seed', default=0, type=int, help='随机种子（确保实验可复现）')
    parser.add_argument('--gpu', default='0', type=str, help='GPU设备号（如"0"表示单卡）')
    parser.add_argument('--mode', default='all', type=str, help='测试模式（默认all，全量测试）')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu  # 设置使用的GPU
    set_seed(args.seed)  # 固定随机种子


    # 2. 路径初始化
    dataset = 'dn348'
    data_path = r'C:\Users\13251\Desktop\DN-ReID-main\dataany\data_path\dn348'  # 你的DN348数据路径
    log_path = args.log_path
    test_mode = [2, 1]  # DN348：day（模态1）→ night（模态2），故测试模式为[2,1]
    checkpoint_path = args.model_path

    # 创建必要文件夹
    for path in [log_path, checkpoint_path, args.vis_log_path]:
        if not os.path.isdir(path):
            os.makedirs(path)

    # 日志文件命名（对齐原代码格式）
    suffix = f'dn348_{args.method}_p{args.num_pos}_n{args.batch_size}_lr{args.lr}_seed{args.seed}'
    if args.optim != 'sgd':
        suffix += f'_{args.optim}'
    sys.stdout = Logger(log_path + suffix + '_os.txt')  # 重定向stdout到日志文件
    vis_log_dir = args.vis_log_path + suffix + '/'
    os.makedirs(vis_log_dir, exist_ok=True)
    writer = SummaryWriter(vis_log_dir)  # TensorBoard可视化
    print("==========\nArgs:{}\n==========".format(args))  # 打印参数配置


    # 3. 设备初始化
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    best_acc = 0  # 最佳测试Rank-1准确率
    start_epoch = 0  # 起始轮次（默认从0开始，resume时更新）


    # 4. 数据加载（完全适配DN348数据集）
    print('==> 加载DN348数据集..')
    # 图像归一化（ImageNet均值方差）
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # 训练集数据增强（对齐原代码）
    transform_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Pad(10),  # 边缘填充
        transforms.RandomCrop((args.img_h, args.img_w)),  # 随机裁剪
        transforms.RandomHorizontalFlip(),  # 随机水平翻转
        transforms.ToTensor(),  # 转为Tensor
        normalize,
        RandomErasing(probability=args.erasing_p, mean=[0.0, 0.0, 0.0])  # 随机擦除
    ])

    # 测试集数据预处理（仅 resize + 归一化）
    transform_test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((args.img_h, args.img_w)),  # 固定尺寸缩放
        transforms.ToTensor(),
        normalize,
    ])

    # 加载训练集
    end = time.time()
    trainset = DN348Data(
        data_dir=data_path,
        trial=args.trial,
        transform=transform_train
    )
    # 生成按类别分组的样本索引（用于IdentitySampler）
    color_pos, thermal_pos = GenIdx(trainset.train_color_label, trainset.train_thermal_label)

    # 加载测试集（day为query，night为gallery）
    query_img, query_label = process_test_dn348(data_path, modal='day')
    gall_img, gall_label = process_test_dn348(data_path, modal='night')
    # DN348无相机ID，用0填充（适配eval_regdb函数输入格式）
    query_cam = np.zeros_like(query_label)
    gall_cam = np.zeros_like(gall_label)

    # 构建测试集DataLoader
    gallset = TestDataOld1(
        data_dir=os.path.join(data_path, 'night'),
        test_img_file=gall_img,
        test_label=gall_label,
        transform=transform_test,
        img_size=(args.img_w, args.img_h)
    )
    queryset = TestDataOld1(
        data_dir=os.path.join(data_path, 'day'),
        test_img_file=query_img,
        test_label=query_label,
        transform=transform_test,
        img_size=(args.img_w, args.img_h)
    )

    # 测试集DataLoader（禁用多进程，适配Windows）
    gall_loader = data.DataLoader(
        gallset,
        batch_size=args.test_batch,
        shuffle=False,
        num_workers=args.workers,
        multiprocessing_context=None,
        pin_memory=False
    )
    query_loader = data.DataLoader(
        queryset,
        batch_size=args.test_batch,
        shuffle=False,
        num_workers=args.workers,
        multiprocessing_context=None,
        pin_memory=False
    )

    # 打印数据集统计信息
    n_class = len(np.unique(trainset.train_color_label))
    nquery = len(query_label)
    ngall = len(gall_label)
    print('DN348数据集统计:')
    print('  ------------------------------')
    print('  subset   | # ids | # images')
    print('  ------------------------------')
    print('  day(vis) | {:5d} | {:8d}'.format(n_class, len(trainset.train_color_label)))
    print('  night(ir)| {:5d} | {:8d}'.format(n_class, len(trainset.train_thermal_label)))
    print('  ------------------------------')
    print('  query    | {:5d} | {:8d}'.format(len(np.unique(query_label)), nquery))
    print('  gallery  | {:5d} | {:8d}'.format(len(np.unique(gall_label)), ngall))
    print('  ------------------------------')
    print('数据加载时间: {:.3f}'.format(time.time() - end))


    # 5. 模型构建与初始化（对齐原代码）
    print('==> 构建模型..')
    # 初始化AGW/base模型（AGW启用non-local和gm-pool）
    if args.method == 'base':
        net = embed_net(n_class, no_local='off', gm_pool='off', arch=args.arch)
    else:
        net = embed_net(n_class, no_local='on', gm_pool='on', arch=args.arch)
    
    # 权重初始化（原代码逻辑，仅对未加载checkpoint时生效）
    if not args.resume:
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                
    net.to(device)
    cudnn.benchmark = True  # 启用cudnn加速


    # 6. 加载Checkpoint（若有）
    if len(args.resume) > 0:
        model_path = os.path.join(checkpoint_path, args.resume)
        if os.path.isfile(model_path):
            print(f'==> 加载checkpoint: {args.resume}')
            checkpoint = torch.load(model_path)
            start_epoch = checkpoint['epoch'] + 1  # 从下一轮开始训练
            best_acc = checkpoint['cmc'][0]  # 恢复最佳准确率
            net.load_state_dict(checkpoint['net'])  # 恢复模型权重
            print(f'==> 加载完成，起始轮次: {start_epoch}, 最佳Rank-1: {best_acc:.2%}')
        else:
            print(f'==> 未找到checkpoint: {model_path}，将从头训练')


    # 7. 损失函数与优化器（完全对齐原代码）
    criterion_id = nn.CrossEntropyLoss().to(device)  # 分类损失（ID Loss）
    criterion_atten = AttentionLoss().to(device)     # 注意力损失（Attention Loss）
    # 三元组损失：batch_size为跨模态总样本数（每批次类别数×每类样本数）
    loader_batch = args.batch_size * args.num_pos
    criterion_tri = OriTripletLoss(batch_size=loader_batch, margin=args.margin).to(device)

    # 优化器配置（SGD，原代码分层学习率）
    if args.optim == 'sgd':
        # 分层设置学习率：基础网络（backbone）学习率为0.1×主学习率，瓶颈层和分类器为正常学习率
        ignored_params = list(map(id, net.bottleneck.parameters())) + list(map(id, net.classifier.parameters()))
        base_params = filter(lambda p: id(p) not in ignored_params, net.parameters())
        optimizer = optim.SGD([
            {'params': base_params, 'lr': 0.1 * args.lr},
            {'params': net.bottleneck.parameters(), 'lr': args.lr},
            {'params': net.classifier.parameters(), 'lr': args.lr}],
            weight_decay=5e-4,  # 权重衰减（防止过拟合）
            momentum=0.9,        # 动量
            nesterov=True       # 启用Nesterov动量
        )
    # Adam优化器（可选，原代码未用，按需启用）
    elif args.optim == 'adam':
        optimizer = optim.Adam(
            net.parameters(),
            lr=args.lr,
            weight_decay=5e-4
        )


    # 8. 学习率调整策略（完全还原原代码逻辑：前10轮预热+阶梯下降）
    def adjust_learning_rate(optimizer, epoch):
        if epoch < 10:
            # 前10轮线性预热：从0.01逐步升至0.1（适配初始lr=0.1）
            lr = args.lr * (epoch + 1) / 10
        elif epoch >= 10 and epoch < 20:
            # 10-20轮：固定学习率（0.1）
            lr = args.lr
        elif epoch >= 20 and epoch < 50:
            # 20-50轮：学习率降为0.01（×0.1）
            lr = args.lr * 0.1
        else:
            # 50轮后：学习率降为0.001（×0.01）
            lr = args.lr * 0.01
        
        # 应用分层学习率
        optimizer.param_groups[0]['lr'] = 0.1 * lr  # 基础网络
        for i in range(len(optimizer.param_groups) - 1):
            optimizer.param_groups[i + 1]['lr'] = lr  # 瓶颈层+分类器
        return lr


    # 9. 训练函数（完全对齐原代码，无额外修改）
    def train(epoch):
        current_lr = adjust_learning_rate(optimizer, epoch)
        # 损失与时间统计器
        train_loss = AverageMeter()
        id_loss = AverageMeter()
        tri_loss = AverageMeter()
        atten_loss = AverageMeter()
        part_loss = AverageMeter()
        data_time = AverageMeter()
        batch_time = AverageMeter()
        # 准确率统计（单模态+跨模态合并）
        correct = 0
        total = 0

        net.train()  # 切换到训练模式
        end = time.time()
        total_batches = len(trainloader)  # 总迭代次数

        for batch_idx, (input1, input2, input01, input02, label1, label2) in enumerate(trainloader):
            # 数据预处理：合并跨模态标签（白天+晚上）
            labels = torch.cat((label1, label2), 0).long().to(device)
            # 转为Variable（适配原代码，PyTorch 0.4+兼容）
            input1 = Variable(input1.float().to(device))  # 白天模态原始输入
            input2 = Variable(input2.float().to(device))  # 晚上模态原始输入
            input01 = Variable(input01.float().to(device))# 白天模态增强输入
            input02 = Variable(input02.float().to(device))# 晚上模态增强输入

            data_time.update(time.time() - end)  # 统计数据加载时间

            # 前向传播：获取跨模态合并特征、分类logits、注意力权重
            outputs = net(input1, input01, input2, input02)
            if isinstance(outputs, (list, tuple)) and len(outputs) == 4:
                feat, out0, x_fc, part_logits = outputs
            else:
                feat, out0, x_fc = outputs
                part_logits = None

            # 计算损失（原代码权重：ID Loss + Triplet Loss + Attention Loss）
            loss_id = criterion_id(out0, labels)
            loss_tri, batch_acc = criterion_tri(feat, labels)  # batch_acc为跨模态准确率
            loss_atten = criterion_atten(x_fc)  # 注意力损失（无异常处理，原代码逻辑）
            loss_part = torch.tensor(0.0, device=labels.device)
            if part_logits is not None:
                for logit in part_logits:
                    loss_part = loss_part + criterion_id(logit, labels)
                loss_part = loss_part / len(part_logits)
            print(f"train函数中传入AttentionLoss的x_fc均值: {x_fc.mean().item():.4f}")
            # 统计准确率（跨模态准确率+单模态分类准确率，各占一半权重）
            correct += (batch_acc / 2)
            _, predicted = out0.max(1)
            correct += (predicted.eq(labels).sum().item() / 2)
            total += labels.size(0)

            # 总损失（无权重调整，原代码逻辑）
            loss = loss_id + loss_tri + loss_atten + 0.5 * loss_part

            # 反向传播与参数更新
            optimizer.zero_grad()  # 清空梯度
            loss.backward()        # 反向传播
            optimizer.step()       # 更新参数

            # 更新损失统计（样本数为跨模态总样本数：2×单模态样本数）
            batch_samples = 2 * input1.size(0)
            train_loss.update(loss.item(), batch_samples)
            id_loss.update(loss_id.item(), batch_samples)
            tri_loss.update(loss_tri.item(), batch_samples)
            atten_loss.update(loss_atten.item(), batch_samples)
            part_loss.update(loss_part.item(), batch_samples)

            batch_time.update(time.time() - end)  # 统计批次处理时间
            end = time.time()

            # 日志打印：仅打印首批次和末批次（减少冗余）
            if batch_idx == 0 or batch_idx == total_batches - 1:
                batch_label = f"{batch_idx}/{total_batches} (100%)" if batch_idx == total_batches - 1 else f"{batch_idx}/{total_batches}"
                print('Epoch: [{}][{}] '
                      'Time: {batch_time.val:.3f} ({batch_time.avg:.3f}) '
                      'lr:{:.6f} '
                      'Loss: {train_loss.val:.4f} ({train_loss.avg:.4f}) '
                      'iLoss: {id_loss.val:.4f} ({id_loss.avg:.4f}) '
                      'TLoss: {tri_loss.val:.4f} ({tri_loss.avg:.4f}) '
                      'Aloss: {atten_loss.val:.4f} ({atten_loss.avg:.4f}) '
                      'Accu: {:.2f}'.format(
                    epoch, batch_label, current_lr,
                    100. * correct / total,  # 合并准确率（百分比）
                    batch_time=batch_time,
                    train_loss=train_loss, id_loss=id_loss, tri_loss=tri_loss, atten_loss=atten_loss))

        # TensorBoard日志记录（每轮结束）
        writer.add_scalar('total_loss', train_loss.avg, epoch)
        writer.add_scalar('id_loss', id_loss.avg, epoch)
        writer.add_scalar('tri_loss', tri_loss.avg, epoch)
        writer.add_scalar('atten_loss', atten_loss.avg, epoch)
        writer.add_scalar('train_acc', 100. * correct / total, epoch)
        writer.add_scalar('lr', current_lr, epoch)


    # 10. 测试函数（适配DN348，对齐原代码评估逻辑）
    def test(epoch):
        net.eval()  # 切换到评估模式
        print(f'\n测试 Epoch: {epoch}')

        # 提取Gallery（night）特征
        print('提取Gallery（night）特征...')
        start = time.time()
        ptr = 0
        gall_feat = np.zeros((ngall, 2048))    # 全局池化特征
        gall_feat_att = np.zeros((ngall, 2048))# 注意力池化特征
        with torch.no_grad():  # 禁用梯度计算
            for batch_idx, (input, input1, label) in enumerate(gall_loader):
                batch_num = input.size(0)
                input = Variable(input.to(device))
                input1 = Variable(input1.to(device))
                # 前向传播：测试模式，指定模态为night（test_mode[0]=2）
                feat, feat_att = net(input, input1, input, input1, test_mode[0])
                # 保存特征（CPU）
                gall_feat[ptr:ptr + batch_num, :] = feat.detach().cpu().numpy()
                gall_feat_att[ptr:ptr + batch_num, :] = feat_att.detach().cpu().numpy()
                ptr += batch_num
        print(f'Gallery特征提取时间: {time.time() - start:.3f}s')

        # 提取Query（day）特征
        print('提取Query（day）特征...')
        start = time.time()
        ptr = 0
        query_feat = np.zeros((nquery, 2048))
        query_feat_att = np.zeros((nquery, 2048))
        with torch.no_grad():
            for batch_idx, (input, input1, label) in enumerate(query_loader):
                batch_num = input.size(0)
                input = Variable(input.to(device))
                input1 = Variable(input1.to(device))
                # 前向传播：测试模式，指定模态为day（test_mode[1]=1）
                feat, feat_att = net(input, input1, input, input1, test_mode[1])
                query_feat[ptr:ptr + batch_num, :] = feat.detach().cpu().numpy()
                query_feat_att[ptr:ptr + batch_num, :] = feat_att.detach().cpu().numpy()
                ptr += batch_num
        print(f'Query特征提取时间: {time.time() - start:.3f}s')

        # 计算相似度矩阵并评估
        print('评估模型性能...')
        start = time.time()
        # 计算余弦相似度（特征矩阵乘法）
        distmat = np.matmul(query_feat, np.transpose(gall_feat))
        distmat_att = np.matmul(query_feat_att, np.transpose(gall_feat_att))
        # 评估（DN348无相机ID，故仅传标签）
        cmc, mAP, mINP = eval_regdb(-distmat, query_label, gall_label)
        cmc_att, mAP_att, mINP_att = eval_regdb(-distmat_att, query_label, gall_label)
        print(f'评估时间: {time.time() - start:.3f}s')

        # TensorBoard记录测试指标
        writer.add_scalar('test/rank1', cmc[0], epoch)
        writer.add_scalar('test/mAP', mAP, epoch)
        writer.add_scalar('test/mINP', mINP, epoch)
        writer.add_scalar('test/rank1_att', cmc_att[0], epoch)
        writer.add_scalar('test/mAP_att', mAP_att, epoch)
        writer.add_scalar('test/mINP_att', mINP_att, epoch)

        # 打印评估结果
        print('\n=== 测试结果 ===')
        print('POOL（全局池化）:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%} | Rank-20: {:.2%} | mAP: {:.2%} | mINP: {:.2%}'.format(
            cmc[0], cmc[4], cmc[9], cmc[19], mAP, mINP))
        print('FC（注意力池化）:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%} | Rank-20: {:.2%} | mAP: {:.2%} | mINP: {:.2%}'.format(
            cmc_att[0], cmc_att[4], cmc_att[9], cmc_att[19], mAP_att, mINP_att))
        
        return cmc, mAP, mINP, cmc_att, mAP_att, mINP_att


    # 11. 主训练循环
    print('\n==> 开始训练...')
    for epoch in range(start_epoch, 81):  # 总训练80轮
        # 准备数据加载器（每轮重新生成采样索引）
        print(f'\n==> 准备Epoch {epoch} 数据加载器...')
        sampler = IdentitySampler(
            trainset.train_color_label,
            trainset.train_thermal_label,
            color_pos,
            thermal_pos,
            args.num_pos,
            args.batch_size,
            epoch  # 每轮随机种子不同，确保采样多样性
        )
        # 设置训练集采样索引
        trainset.cIndex = sampler.index1
        trainset.tIndex = sampler.index2
        # 打印数据加载器信息
        print(f'Epoch {epoch}: 索引长度 - cIndex={len(trainset.cIndex)}, tIndex={len(trainset.tIndex)}')
        print(f'Epoch {epoch}: 数据集长度 - {len(trainset)}')
        # 构建训练集DataLoader（跨模态总样本数=每批次类别数×每类样本数）
        loader_batch = args.batch_size * args.num_pos
        trainloader = data.DataLoader(
            trainset,
            batch_size=loader_batch,
            sampler=sampler,
            num_workers=args.workers,
            drop_last=True,  # 丢弃不完整批次
            multiprocessing_context=None,
            pin_memory=False
        )
        print(f'Epoch {epoch}: 实际批次大小 - {loader_batch}, 迭代次数 - {len(trainloader)}')

        # 执行训练
        train(epoch)

        # 测试与模型保存（每10轮测试，每20轮保存）
        if epoch > 0 and epoch % 10 == 0:
            cmc, mAP, mINP, cmc_att, mAP_att, mINP_att = test(epoch)

            # 保存最佳模型（以注意力池化的Rank-1为准）
            if cmc_att[0] > best_acc:
                best_acc = cmc_att[0]
                best_epoch = epoch
                # 保存模型权重与指标
                torch.save({
                    'net': net.state_dict(),
                    'cmc': cmc_att,
                    'mAP': mAP_att,
                    'mINP': mINP_att,
                    'epoch': epoch,
                }, os.path.join(checkpoint_path, f'{suffix}_best.t'))
                print(f'\n==> 保存最佳模型（Epoch {epoch}），最佳Rank-1: {best_acc:.2%}')

            # 按间隔保存模型（每20轮）
            if epoch % args.save_epoch == 0:
                torch.save({
                    'net': net.state_dict(),
                    'cmc': cmc,
                    'mAP': mAP,
                    'epoch': epoch,
                }, os.path.join(checkpoint_path, f'{suffix}_epoch_{epoch}.t'))
                print(f'==> 按间隔保存模型（Epoch {epoch}）')

            # 打印最佳结果
            print(f'\n当前最佳模型: Epoch {best_epoch}, 最佳Rank-1（FC）: {best_acc:.2%}')


    # 12. 训练结束
    writer.close()  # 关闭TensorBoard
    print('\n=== 训练完成 ===')
    print(f'最佳测试结果: Epoch {best_epoch}, Rank-1（FC）: {best_acc:.2%}')
    print(f'模型保存路径: {checkpoint_path}')
    print(f'日志保存路径: {log_path}')
