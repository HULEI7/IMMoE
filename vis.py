import torch
import torch.nn as nn
from dataset import get_data_transforms, get_strong_transforms
import numpy as np
import os
from torch.utils.data import DataLoader, ConcatDataset
from models.uad import ViTill, ViTillv2,ViewMoEFusionConcat,MultiViewFeatureFusion
from models import vit_encoder
from models.vision_transformer import Block as VitBlock, bMlp, Attention, LinearAttention, \
    LinearAttention2,Prototype_Block
from dataset import MVTecDataset,RealIADDatasetDrop
from functools import partial
import warnings
from utils import get_gaussian_kernel,min_max_norm,cvt2heatmap,cal_anomaly_maps,show_cam_on_image
import cv2
warnings.filterwarnings("ignore")
from torch.nn import functional as F
from tqdm import tqdm


def load_model(weights_path="./saved_results/IMMoE/model.pth"):
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    encoder_name = 'dinov2reg_vit_base_14'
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
    model.load_state_dict(torch.load(weights_path))
    return model


def visualize(model, dataloader, device, _class_='None', save_name='save'):
    model.eval()
    save_dir = os.path.join('./visualize', save_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)

    with torch.no_grad():
        for img, img_drop, gt, label,img_path_put in tqdm(dataloader):

            img_path = []
            batch = img.shape[0]
            for i in range(batch):

                for j in range(5):
                    img_path.append(img_path_put[j][i])

            
            img = img.to(device)
            img_drop = img_drop.to(device)
            img = img.reshape(-1, img.size(2), img.size(3), img.size(4))
            img_drop = img_drop.reshape(-1, img_drop.size(2), img_drop.size(3), img_drop.size(4))
            gt  = gt.reshape(-1,gt.size(2),gt.size(3),gt.size(4))

            label = label.reshape(-1)

            output = model(img, img_drop)

            en, de = output[0], output[1]
            anomaly_map, _ = cal_anomaly_maps(en, de, img.shape[-1])

            anomaly_map = F.interpolate(anomaly_map, size=256, mode='bilinear', align_corners=False)
            gt = F.interpolate(gt, size=256, mode='nearest')

            anomaly_map = gaussian_kernel(anomaly_map)

            for i in range(0, anomaly_map.shape[0]):
                heatmap = min_max_norm(anomaly_map[i, 0].cpu().numpy())
                heatmap = cvt2heatmap(heatmap * 255)
                im = img[i].permute(1, 2, 0).cpu().numpy()
                im = im * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                im = (im * 255).astype('uint8')
                im = im[:, :, ::-1]
                im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_LINEAR)  # 调整到(256,256,3)
                hm_on_img = show_cam_on_image(im, heatmap)
                mask = (gt[i][0].numpy() * 255).astype('uint8')
                save_dir_class = os.path.join(save_dir, str(_class_))
                name = img_path[i].split('/')[-1].split('.')[0]

                name = name.replace("__","_")
                get_name = name
                get_name = get_name.replace(_class_+"_","")
                haohuai = get_name.split("_")[1]
                sample = get_name.split("_")[0]

                if haohuai != 'OK':
                    haohuai_2 = get_name.split("_")[2]
                    save_dir_class = os.path.join(save_dir_class, haohuai,haohuai_2, sample)
                else:
                    save_dir_class = os.path.join(save_dir_class, haohuai, sample)

                os.makedirs(save_dir_class, exist_ok=True)

                cv2.imwrite(save_dir_class + '/' + name + '_img.png', im)
                cv2.imwrite(save_dir_class + '/' + name + '_cam.png', hm_on_img)
                cv2.imwrite(save_dir_class + '/' + name + '_gt.png', mask)

    return


def load_data7visual(model, item_list, test_data_list, device):
    for item,test_data in zip(item_list, test_data_list):
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False,
                                                  num_workers=4)
        visualize(model, test_dataloader,device, _class_=item, save_name='ours')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_path', type=str, default='../realiad')
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    args = parser.parse_args()
    test_data_list = []
    batch_size = 3
    image_size = 448
    crop_size = 392
    data_transform, gt_transform = get_data_transforms(image_size, crop_size)
    item_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                 'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                 'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                 'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'usb',
                 'usb_adaptor', 'u_block', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']
    for i, item in enumerate(item_list):
        test_path = args.data_path
        test_data = RealIADDatasetDrop(root=test_path, category=item, transform=data_transform, gt_transform=gt_transform,
                                   phase="test")
        test_data_list.append(test_data)


    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = load_model()
    load_data7visual(model, item_list, test_data_list,device)