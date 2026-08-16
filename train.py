# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

import torch
import torch.nn as nn
from dataset import get_data_transforms
import numpy as np
import random
import os
from torch.utils.data import  ConcatDataset

from models.uad import ViTill,ViewMoEFusionConcat
from models import vit_encoder
from torch.nn.init import trunc_normal_
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2,Prototype_Block
from dataset import  RealIADDatasetDrop
import argparse
from utils import evaluation_batch,global_cosine_hm_adaptive, WarmCosineScheduler
from torch.nn import functional as F
from functools import partial
from optimizers import StableAdamW
import warnings
import logging
import time
from typing import List, Dict, Any
warnings.filterwarnings("ignore")

def get_combined_masks(mask_a: torch.Tensor, mask_b: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    组合两个二值 Mask (Mask A 和 Mask B)，同时返回两种逻辑的结果。
    
    Args:
        mask_a: 第一个二值 Mask 张量。
        mask_b: 第二个二值 Mask 张量。
        
    Returns:
        Dict[str, torch.Tensor]: 包含两种结果 Mask 的字典。
            - 'A_and_not_B': Mask A == 1 且 Mask B == 0
            - 'A_and_B': Mask A == 1 且 Mask B == 1
    """
    # 1. 形状检查
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"两个 Mask 的形状必须相同。Mask A 形状: {mask_a.shape}, Mask B 形状: {mask_b.shape}")

    # 2. 确保张量是整数类型 (0/1) 且在同一设备上
    mask_a = mask_a.to(dtype=torch.int8)
    mask_b = mask_b.to(dtype=torch.int8)
    
    # 3. 逻辑 1: Mask A AND (NOT Mask B) -> (Mask A == 1 且 Mask B == 0)
    # NOT Mask B: 1 - mask_b
    inverted_mask_b = 1 - mask_b
    # AND 操作: A * (1-B)
    mask_a_not_b = (mask_a * inverted_mask_b).float()
        
    # 4. 逻辑 2: Mask A AND Mask B -> (Mask A == 1 且 Mask B == 1)
    # AND 操作: A * B
    mask_a_and_b = (mask_a * mask_b).float()
    
    return mask_a_not_b,mask_a_and_b
    


def process_mask_to_patches(mask, patch_size=14, threshold=0.5):
    """
    将 mask 分块，计算均值并二值化，并在前面拼接 5 个 CLS Token。
    
    Args:
        mask: 输入张量，形状为 [B, 1, H, W]
        patch_size: patch 的边长 (默认 14)
        threshold: 阈值 (默认 0.5)
        
    Returns:
        处理后的张量，形状为 [B, N_Patches + 5]
    """
    # 1. 确保输入是 float 类型，因为 avg_pool 需要浮点运算
    if mask.dtype != torch.float32 and mask.dtype != torch.float64:
        mask = mask.float()

    # 2. 使用平均池化 (Average Pooling) 计算每个 14x14 区域的平均值
    # kernel_size=14, stride=14 确保窗口是不重叠的
    # 输入: [15, 1, 392, 392] -> 输出: [15, 1, 28, 28]
    # 其中 28 = 392 / 14
    pooled = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size)

    # 3. 阈值判断：如果平均值 > 0.5，则置为 1，否则为 0
    # 这一步会得到一个布尔张量 (True/False)
    binary_mask = pooled > threshold

    # 4. 将布尔值转回 float (0.0 或 1.0)
    result = binary_mask.float()

    # 5. 展平 (Flatten)
    # 将 [15, 1, 28, 28] 展平为 [15, 784]
    # start_dim=1 表示从第1维度开始展平，保留 batch 维度
    result = result.flatten(start_dim=1)

    # 6. 拼接 5 个 CLS Token (值为 0)
    batch_size = result.shape[0]
    num_cls_tokens = 5
    # 创建零向量，形状为 (B, 5)
    # 确保 CLS Token 与 result 在相同设备上，并且数据类型一致
    cls_tokens = torch.zeros((batch_size, num_cls_tokens), 
                             dtype=result.dtype, 
                             device=result.device)
    # 拼接：结果形状为 (B, 784 + 5) -> (B, 789)
    result = torch.cat([cls_tokens, result], dim=1)

    return result


def get_logger(name, save_path=None, level='INFO'):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level))

    log_format = logging.Formatter('%(message)s')
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(log_format)
    logger.addHandler(streamHandler)

    if not save_path is None:
        os.makedirs(save_path, exist_ok=True)
        fileHandler = logging.FileHandler(os.path.join(save_path, 'log.txt'))
        fileHandler.setFormatter(log_format)
        logger.addHandler(fileHandler)

    return logger


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def train(item_list):
    setup_seed(1)

    total_iters = 50000
    batch_size = 3
    image_size = 448
    crop_size = 392

    data_transform, gt_transform = get_data_transforms(image_size, crop_size)

    train_data_list = []
    test_data_list = []
    for i, item in enumerate(item_list):
        # root_path = '/data/disk8T2/guoj/Real-IAD'
        root_path = args.data_path

        train_data = RealIADDatasetDrop(root=root_path, category=item, transform=data_transform, gt_transform=gt_transform,
                                    phase='train')
        train_data.classes = item
        train_data.class_to_idx = {item: i}
        # train_data.samples = [(sample[0], i) for sample in train_data.samples]

        test_data = RealIADDatasetDrop(root=root_path, category=item, transform=data_transform, gt_transform=gt_transform,
                                   phase="test")
        train_data_list.append(train_data)
        test_data_list.append(test_data)

    train_data = ConcatDataset(train_data_list)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4,
                                                   drop_last=True)
    # test_dataloader_list = [torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=4)
    #                         for test_data in test_data_list]

    # encoder_name = 'dinov2reg_vit_small_14'
    encoder_name = 'dinov2reg_vit_base_14'
    # encoder_name = 'dinov2reg_vit_large_14'

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    # target_layers = list(range(4, 19))

    encoder = vit_encoder.load(encoder_name)

    if 'small' in encoder_name:
        embed_dim, num_heads = 384, 6
    elif 'base' in encoder_name:
        embed_dim, num_heads = 768, 12
    elif 'large' in encoder_name:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise "Architecture not in small, base, large."

    bottleneck = []
    decoder = []
    multi_view_decoder = []
    moes = []

    layer1 = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
                       attn=LinearAttention2)
    layer2 = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
                       attn=LinearAttention2)

    bottleneck.append(bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.1, layer1 = layer1, layer2=layer2))
    bottleneck = nn.ModuleList(bottleneck)


    
    for i in range(2):
        blk = ViewMoEFusionConcat(num_views=5, d_model=embed_dim,norm_layer=partial(nn.LayerNorm, eps=1e-8),num_layers=1)
        moes.append(blk)

    for i in range(8):
        blk = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8), attn_drop=0.,
                       attn=LinearAttention2)
        decoder.append(blk)
    for i in range(2):
        blk = Prototype_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        multi_view_decoder.append(blk)


    decoder = nn.ModuleList(decoder)
    multi_view_decoder = nn.ModuleList(multi_view_decoder)

    moes = nn.ModuleList(moes)

    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder, moe_nets=moes,multi_view_decoder=multi_view_decoder,target_layers=target_layers,
                   mask_neighbor_size=0, fuse_layer_encoder=fuse_layer_encoder, fuse_layer_decoder=fuse_layer_decoder)
    model = model.to(device)
    trainable = nn.ModuleList([bottleneck, decoder, moes, multi_view_decoder])
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    optimizer = StableAdamW([{'params': trainable.parameters()}],
                            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4, total_iters=total_iters,
                                       warmup_iters=100)

    print_fn('train image number:{}'.format(len(train_data)))

    it = 0
    for epoch in range(int(np.ceil(total_iters / len(train_dataloader)))):
        model.train()

        loss_list = []

        for img, img_drop, drop_area, mask in train_dataloader:
            img = img.to(device)
            img = img.reshape(-1, img.size(2), img.size(3), img.size(4))
            img_drop = img_drop.to(device)
            img_drop = img_drop.reshape(-1, img_drop.size(2), img_drop.size(3), img_drop.size(4))

            drop_area = drop_area.to(device)
            drop_area = process_mask_to_patches(drop_area.reshape(-1, drop_area.size(2), drop_area.size(3), drop_area.size(4)))  #1为缺失区域

            mask = mask.to(device)
            mask = process_mask_to_patches(mask.reshape(-1, mask.size(2), mask.size(3), mask.size(4)))   #1为mask区域

            mask_normal,mask_incomplete = get_combined_masks(mask, drop_area)


            en, de= model(img, img_drop,train_flag=True,mask_normal=mask_normal, mask_incomplete=mask_incomplete)
  
            loss =global_cosine_hm_adaptive(en, de, y=3,mask_normal=mask_normal, mask_incomplete=mask_incomplete)


            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)

            optimizer.step()
            loss_list.append(loss.item())
            # duibi_loss_list.append(duibi_loss.item())
            lr_scheduler.step()

            if (it + 1) % 50000 == 0:
                torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, 'model.pth'))

                auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
                auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []

                for item, test_data in zip(item_list, test_data_list):
                    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False,
                                                                  num_workers=4)
                    results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
                    # auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
                    auroc_sp, ap_px= results

                    auroc_sp_list.append(auroc_sp)
                    # ap_sp_list.append(ap_sp)
                    # f1_sp_list.append(f1_sp)
                    # auroc_px_list.append(auroc_px)
                    ap_px_list.append(ap_px)
                    # f1_px_list.append(f1_px)
                    # aupro_px_list.append(aupro_px)

                    # print_fn(
                    #     '{} {}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                    #         time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()), item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))
                    print_fn(
                        '{} {}: I-Auroc:{:.4f},P-AP:{:.4f}'.format(
                            time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()), item, auroc_sp, ap_px))

                # print_fn(
                #     'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                #         np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
                #         np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list)))
                print_fn(
                    'Mean: I-Auroc:{:.4f}, P-AP:{:.4f}'.format(
                        np.mean(auroc_sp_list),np.mean(ap_px_list)))
                
                model.train()

            it += 1
            if it == total_iters:
                break
            if (it + 1) % 100 == 0:
  
                print_fn('{} iter [{}/{}], loss:{:.4f}'.format(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()), it, total_iters, np.mean(loss_list)))
                loss_list = []
                duibi_loss_list = []
            

    return


if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "0"
    import argparse

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_path', type=str, default='../realiad')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str,
                        default='IMMoE')
    args = parser.parse_args()
    item_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                 'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                 'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                 'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'usb',
                 'usb_adaptor', 'u_block', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print_fn(device)

    train(item_list)
