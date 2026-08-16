import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from sklearn.cluster import KMeans
import math
import random
from typing import List, Dict, Any
from typing import Tuple

# def gather_loss(query, keys):
#     distribution = 1. - F.cosine_similarity(query.unsqueeze(2), keys.unsqueeze(1), dim=-1)
#     distance, cluster_index = torch.min(distribution, dim=2)
#     gather_loss = distance.mean()
#     return gather_loss

def gather_loss(query: torch.Tensor, keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算 Query 中每个 token 到 Keys 集合中最近 token 的余弦距离损失。

    Args:
        query: 查询特征，形状为 (L_q, D)。(例如: 789, 764)
        keys: 关键特征，形状为 (L_k, D)。(例如: 611, 764)

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: 
            - gather_loss (torch.Tensor): 平均最小余弦距离 (标量)。
            - cluster_index (torch.Tensor): 每个 Query 对应的 Keys 中的索引 (L_q)。
    """
    
    # 形状验证
    if query.shape[1] != keys.shape[1]:
        raise ValueError("特征维度 (D) 必须一致。")
    
    # --- 核心修正部分 ---
    
    # 1. 扩展维度以启用广播和全连接比较
    # query: (L_q, D) -> (L_q, 1, D)
    # keys: (L_k, D) -> (1, L_k, D)
    # F.cosine_similarity 将沿 D 维度计算相似度，生成 (L_q, L_k) 矩阵
    
    # F.cosine_similarity 需要输入的向量进行归一化，这里使用 F.normalize 确保稳定性
    query_norm = F.normalize(query, dim=-1)
    keys_norm = F.normalize(keys, dim=-1)

    # 结果形状: (789, 611)
    similarity_matrix = F.cosine_similarity(
        query_norm.unsqueeze(1),  # (789, 1, 764)
        keys_norm.unsqueeze(0),   # (1, 611, 764)
        dim=-1                    # 沿特征维度 764 计算相似度
    )
    
    # 2. 转换为距离 (1 - 相似度)
    # 形状: (789, 611)
    distribution = 1. - similarity_matrix
    
    # 3. 找到每个 Query 距离 Keys 集合最近的 Key (即最小距离)
    # distance 形状: (789)
    # cluster_index 形状: (789)
    distance, cluster_index = torch.min(distribution, dim=1)
    
    # 4. 计算平均最小距离作为损失
    gather_loss = distance.mean()
    
    return gather_loss, cluster_index

def calculate_variable_contrastive_loss(
    query_features: torch.Tensor, 
    positive_list: List[torch.Tensor], 
    negative_list: List[torch.Tensor], 
    temperature: float = 0.07
) -> torch.Tensor:
    """

    """
    B, L, D = query_features.shape
    
    if len(positive_list) != B or len(negative_list) != B:
        raise ValueError("正样本和负样本列表的长度必须与 Batch Size (3) 一致。")
        
    total_loss = 0.0
    
    # 遍历每个 Batch 元素
    for i in range(B):
        # 1. 获取当前 Batch 的特征并进行 L2 归一化 (必需)
        query = F.normalize(query_features[i], dim=1)  # [L, D] -> [789, 768]
        pos = F.normalize(positive_list[i], dim=1)      # [N_pos_i, 768]
        neg = F.normalize(negative_list[i], dim=1)      # [N_neg_i, 768]

        N_pos_i = pos.shape[0]
        max_tokens = 400
        
        if N_pos_i > max_tokens:
            # 随机选择索引 (使用 randperm 确保在 GPU 上高效执行)
            rand_indices = torch.randperm(N_pos_i, device=pos.device)[:max_tokens]
            pos = pos[rand_indices]

        loss_i, _ = gather_loss(query,pos)
        
        total_loss += loss_i

    # 返回所有 Batch 的平均损失
    return total_loss / B

def group_and_select_tokens(features: torch.Tensor, mask: torch.Tensor, group_size: int = 5) -> List[torch.Tensor]:
    """
    将相邻的 Batch 合并成组，并在每个组内统一筛选 Mask 值为 True 的 Token。
    
    例如: 如果 features.shape[0]=15, group_size=5, 则输出列表包含 3 个张量。

    Args:
        features (torch.Tensor): 图像特征张量，形状为 [B, L, D] (例如: [15, 789, 768])
        mask (torch.Tensor): 对应的二值 Mask，形状为 [B, L] (例如: [15, 789])
        group_size (int): 相邻 Batch 的分组大小 (例如: 5)

    Returns:
        list[torch.Tensor]: 包含 B/group_size 个张量的列表。
                            每个张量形状为 [N_group_selected, D]，其中 N_group_selected 
                            是该组内所有 Batch 选中的 Token 总数。
    """
    B, L, D = features.shape
    
    if B % group_size != 0:
        raise ValueError(f"Batch Size ({B}) 必须能被 group_size ({group_size}) 整除。")
        
    # num_groups 结果是 15 / 5 = 3
    num_groups = B // group_size
    grouped_results: List[torch.Tensor] = []

    # 遍历 Batch 维度，以 group_size 为步长
    for i in range(0, B, group_size):
        # 提取当前 Batch 组的特征和 Mask
        batch_group_features = features[i:i + group_size]  # [group_size, L, D]
        batch_group_mask = mask[i:i + group_size]          # [group_size, L]
        
        # 1. 展平：将 group_size 和 Token 维度合并
        # 将 [group_size, L, D] 展平为 [group_size * L, D]
        flat_features = batch_group_features.reshape(-1, D) 
        
        # 将 [group_size, L] 展平为 [group_size * L]
        flat_mask = batch_group_mask.reshape(-1)
        
        # 2. 转换为布尔类型
        selection_mask = flat_mask.bool()
        
        # 3. 使用布尔索引选取 Token
        # selected_tokens 形状: [N_group_selected, D]
        selected_tokens = flat_features[selection_mask]
        
        grouped_results.append(selected_tokens)
        
    return grouped_results

class Expert(nn.Module):
    """
    一个简单的专家网络 (MLP)。
    它处理 (B, L, D) 形状的输入，并在 D 维度上进行变换。
    """
    def __init__(self, d_model, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = d_model * 2  # 隐藏层维度，可自行调整
        
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model)
        )

    def forward(self, x):
        # x shape: (B, L, D)
        return self.network(x)

class ViewMoEFusionConcat(nn.Module):
    """
    使用混合专家网络 (MoE) 融合多个视图 (支持 Batch Size)。
    门控网络使用 Concat 后的特征作为输入。

    输入 shape: (B, V, L, D) - (Batch, 视图数, 特征数, 特征维度)
    输出 shape: (B, L, D) - (Batch, 特征数, 特征维度)
    """
    def __init__(self, num_views, d_model,norm_layer=nn.LayerNorm,num_layers=2):
        super().__init__()
        self.num_views = num_views
        self.d_model = d_model
        self.norm1 = norm_layer(d_model)

        # 1. 专家网络：每个视图一个
        self.experts = nn.ModuleList([Expert(d_model) for _ in range(num_views)])

        # 2. 门控网络 (Gating Network)
        # 按照您的要求，输入维度是 V * D (5 * 768)，输出维度是 V (5)
        self.gating_network = nn.Linear(num_views * d_model, num_views)

        #3.
        self.fc1 = nn.Linear(d_model, d_model*4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model*4, d_model)

        # encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True)
        # self.transformer_encoder = nn.TransformerEncoder(encoder_layer,num_layers=num_layers)



    def forward(self, x):
        # x 初始 shape: (B, V, L, D) -> (B, 5, 789, 768)
        
        # 调整维度，方便按 Token 处理：(B, L, V, D)
        # (Batch, Token, View, Dimension)
        x_permuted = x.permute(0, 2, 1, 3)
        # x_permuted shape: (B, 789, 5, 768)
        
        B, L, V, D = x_permuted.shape

        # --- 1. 专家网络路径 (Experts Path) ---
        # (与上一个版本相同)
        
        expert_outputs = []
        for i in range(self.num_views):
            # 提取第 i 个视图的所有 token 特征
            # view_features shape: (B, L, D)
            view_features = x_permuted[:, :, i, :]
            
            # 通过第 i 个专家处理
            # expert_out shape: (B, L, D)
            expert_out = self.experts[i](view_features)
            expert_outputs.append(expert_out)

        # 堆叠专家输出
        # expert_outputs_stacked shape: (B, L, V, D)
        expert_outputs_stacked = torch.stack(expert_outputs, dim=2)

        # --- 2. 门控网络路径 (Gating Path) [已按您的要求修改] ---
        
        # a. 为门控网络准备输入：
        #    我们将 (B, L, V, D) 重塑为 (B, L, V * D)
        #    gating_input shape: (B, L, V * D) -> (B, 789, 5 * 768)
        gating_input = x_permuted.reshape(B, L, V * D)
        
        # b. 通过 (V*D, V) 门控网络
        #    gating_logits shape: (B, L, V)
        gating_logits = self.gating_network(gating_input)

        # c. 使用 Softmax 在 V (视图) 维度上计算权重
        #    gating_weights shape: (B, L, V)
        gating_weights = F.softmax(gating_logits, dim=2)

        # --- 3. 加权融合 (Weighted Sum) ---
        
        # (与上一个版本相同)
        # (B, L, V, 1) * (B, L, V, D) -> (B, L, V, D)
        weighted_expert_outputs = gating_weights.unsqueeze(-1) * expert_outputs_stacked

        # 在 V (视图) 维度上求和，得到最终融合特征
        # fused_output shape: (B, L, D) -> (B, 789, 768)
        fused_output = torch.sum(weighted_expert_outputs, dim=2)

        # 应用最终归一化
        fused_output = self.fc2(self.act(self.fc1(self.norm1(fused_output))))

        # fused_output = self.transformer_encoder(fused_output)

        return fused_output


class MultiViewFeatureFusion(nn.Module):
    def __init__(self, feature_dim=768, keep_tokens=20, num_transformer_layers=2):
        super(MultiViewFeatureFusion, self).__init__()
        
        self.keep_tokens = keep_tokens
        self.feature_dim = feature_dim
        
        # 1. 门控网络 (Gating Network)
        # 将 768 维特征映射到 1 个标量分数，用于评判 Token 的重要性
        self.gate_layer = nn.Linear(feature_dim, 1)
        
        # 2. 两层自注意力网络 (Transformer Encoder)
        # batch_first=True 使得输入格式为 (Batch, Seq, Feature)
        encoder_layer = nn.TransformerEncoderLayer(d_model=feature_dim, nhead=8, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

    def forward(self, x):
        """
        输入 x shape: (B, V, L, C) = (3, 5, 789, 768)
        """
        B, V, L, C = x.shape
        
        # ----------------------------------------------------------
        # 步骤 1: 针对每个视图，筛选出 20 个特征 (Top-K Selection)
        # ----------------------------------------------------------
        
        # 计算分数: (B, V, L, C) -> (B, V, L, 1) -> (B, V, L)
        scores = self.gate_layer(x).squeeze(-1)
        
        # 获取前 keep_tokens (20) 个分数的索引
        # topk_indices shape: (B, V, 20)
        _, topk_indices = torch.topk(scores, k=self.keep_tokens, dim=2)
        
        # 为了使用 gather 提取特征，需要扩展索引维数以匹配特征维度 C
        # indices_expanded shape: (B, V, 20, 768)
        indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, -1, C)
        
        # 根据索引提取特征
        # selected_features shape: (B, V, 20, 768)
        selected_features = torch.gather(x, 2, indices_expanded)
        
        # ----------------------------------------------------------
        # 步骤 2: 将 5 个视图的特征进行拼接 (Concatenation)
        # ----------------------------------------------------------
        
        # 将视图维度 (V) 和筛选后的 Token 维度 (20) 合并
        # (B, 5, 20, 768) -> (B, 100, 768)
        # 其中 100 = 5 * 20
        concatenated_features = selected_features.flatten(1, 2)
        
        # ----------------------------------------------------------
        # 步骤 3: 经过两层自注意力网络 (Transformer)
        # ----------------------------------------------------------
        
        # transformer_output shape: (B, 100, 768) -> (3, 100, 768)
        transformer_output = self.transformer_encoder(concatenated_features)
        
        # ----------------------------------------------------------
        # 步骤 4: 复制 5 遍 (Replication)
        # ----------------------------------------------------------
        
        # 在 Batch 维度上复制 5 次
        # 例如: [Batch1, Batch2, Batch3] -> [B1, B1, B1, B1, B1, B2...]
        # final_output shape: (B * V, 100, 768) -> (15, 100, 768)
        # final_output = torch.repeat_interleave(transformer_output, repeats=V, dim=0)
        
        return transformer_output


class ViTill(nn.Module):
    def __init__(
            self,
            encoder,
            bottleneck,
            decoder,
            moe_nets,
            multi_view_decoder,
            target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
            fuse_layer_encoder=[[0, 1, 2, 3, 4, 5, 6, 7]],
            fuse_layer_decoder=[[0, 1, 2, 3, 4, 5, 6, 7]],
            mask_neighbor_size=0,
            remove_class_token=False,
            encoder_require_grad_layer=[],
    ) -> None:
        super(ViTill, self).__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.fuse_layer_decoder = fuse_layer_decoder
        self.remove_class_token = remove_class_token
        self.encoder_require_grad_layer = encoder_require_grad_layer

        if not hasattr(self.encoder, 'num_register_tokens'):
            self.encoder.num_register_tokens = 0
        self.mask_neighbor_size = mask_neighbor_size
        self.moe_nets = moe_nets
        self.multi_view_decoder = multi_view_decoder

    def forward(self, x_ori, x_drop, train_flag=False,mask_normal=None,mask_incomplete=None):

        #drop前图像，作为标签
        duibi_loss = 0
        x_ori = self.encoder.prepare_tokens(x_ori)
        en_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                if i in self.encoder_require_grad_layer:
                    x_ori = blk(x_ori)
                else:
                    with torch.no_grad():
                        x_ori = blk(x_ori)
            else:
                continue
            if i in self.target_layers:
                en_list.append(x_ori)
        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        if self.remove_class_token:
            en_list = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en_list]


        #drop后图像，作为输入
        x_drop = self.encoder.prepare_tokens(x_drop)
        en_drop_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                if i in self.encoder_require_grad_layer:
                     x_drop = blk( x_drop)
                else:
                    with torch.no_grad():
                         x_drop = blk( x_drop)
            else:
                continue
            if i in self.target_layers:
                en_drop_list.append(x_drop)
        side = int(math.sqrt(en_drop_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        if self.remove_class_token:
            en_drop_list = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en_drop_list]
        
        ##bottleneck编码

        x = self.fuse_feature(en_drop_list)

        for i, blk in enumerate(self.bottleneck):
            x = blk(x,train_flag)


        #多视图融合

        for i, blk in enumerate(self.multi_view_decoder):

            x_multi = x.reshape(-1, 5, x.shape[1], x.shape[2]) 
            x_multi = self.moe_nets[i](x_multi)
            x_multi = x_multi.repeat_interleave(5, dim=0)


            x = blk(x,x_multi)


        if self.mask_neighbor_size > 0:
            attn_mask = self.generate_mask(side, x.device)
        else:
            attn_mask = None

        de_list = []

        for i, blk in enumerate(self.decoder):
            x = blk(x, attn_mask=attn_mask)
            de_list.append(x)
        de_list = de_list[::-1]

        en = [self.fuse_feature([en_list[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        de = [self.fuse_feature([de_list[idx] for idx in idxs]) for idxs in self.fuse_layer_decoder]

        if not self.remove_class_token:  # class tokens have not been removed above
            en = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en]
            de = [d[:, 1 + self.encoder.num_register_tokens:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]


        return en, de

    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)

    def generate_mask(self, feature_size, device='cuda'):
        """
        Generate a square mask for the sequence. The masked positions are filled with float('-inf').
        Unmasked positions are filled with float(0.0).
        """
        h, w = feature_size, feature_size
        hm, wm = self.mask_neighbor_size, self.mask_neighbor_size
        mask = torch.ones(h, w, h, w, device=device)
        for idx_h1 in range(h):
            for idx_w1 in range(w):
                idx_h2_start = max(idx_h1 - hm // 2, 0)
                idx_h2_end = min(idx_h1 + hm // 2 + 1, h)
                idx_w2_start = max(idx_w1 - wm // 2, 0)
                idx_w2_end = min(idx_w1 + wm // 2 + 1, w)
                mask[
                idx_h1, idx_w1, idx_h2_start:idx_h2_end, idx_w2_start:idx_w2_end
                ] = 0
        mask = mask.view(h * w, h * w)
        if self.remove_class_token:
            return mask
        mask_all = torch.ones(h * w + 1 + self.encoder.num_register_tokens,
                              h * w + 1 + self.encoder.num_register_tokens, device=device)
        mask_all[1 + self.encoder.num_register_tokens:, 1 + self.encoder.num_register_tokens:] = mask
        return mask_all
    

class ViTillCat(nn.Module):
    def __init__(
            self,
            encoder,
            bottleneck,
            decoder,
            target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
            fuse_layer_encoder=[1, 3, 5, 7],
            mask_neighbor_size=0,
            remove_class_token=False,
            encoder_require_grad_layer=[],
    ) -> None:
        super(ViTillCat, self).__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.remove_class_token = remove_class_token
        self.encoder_require_grad_layer = encoder_require_grad_layer

        if not hasattr(self.encoder, 'num_register_tokens'):
            self.encoder.num_register_tokens = 0
        self.mask_neighbor_size = mask_neighbor_size

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        en_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                if i in self.encoder_require_grad_layer:
                    x = blk(x)
                else:
                    with torch.no_grad():
                        x = blk(x)
            else:
                continue
            if i in self.target_layers:
                en_list.append(x)
        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        if self.remove_class_token:
            en_list = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en_list]

        x = self.fuse_feature(en_list)
        for i, blk in enumerate(self.bottleneck):
            x = blk(x)

        for i, blk in enumerate(self.decoder):
            x = blk(x)

        en = [torch.cat([en_list[idx] for idx in self.fuse_layer_encoder], dim=2)]
        de = [x]

        if not self.remove_class_token:  # class tokens have not been removed above
            en = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en]
            de = [d[:, 1 + self.encoder.num_register_tokens:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]
        return en, de

    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)

class ViTAD(nn.Module):
    def __init__(
            self,
            encoder,
            bottleneck,
            decoder,
            target_layers=[2, 5, 8, 11],
            fuse_layer_encoder=[0, 1, 2],
            fuse_layer_decoder=[2, 5, 8],
            mask_neighbor_size=0,
            remove_class_token=False,
    ) -> None:
        super(ViTAD, self).__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.fuse_layer_decoder = fuse_layer_decoder
        self.remove_class_token = remove_class_token

        if not hasattr(self.encoder, 'num_register_tokens'):
            self.encoder.num_register_tokens = 0
        self.mask_neighbor_size = mask_neighbor_size

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        en_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                with torch.no_grad():
                    x = blk(x)
            else:
                continue
            if i in self.target_layers:
                en_list.append(x)
        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        if self.remove_class_token:
            en_list = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en_list]
            x = x[:, 1 + self.encoder.num_register_tokens:, :]

        # x = torch.cat(en_list, dim=2)
        for i, blk in enumerate(self.bottleneck):
            x = blk(x)

        if self.mask_neighbor_size > 0:
            attn_mask = self.generate_mask(side, x.device)
        else:
            attn_mask = None

        de_list = []
        for i, blk in enumerate(self.decoder):
            x = blk(x, attn_mask=attn_mask)
            de_list.append(x)
        de_list = de_list[::-1]

        en = [en_list[idx] for idx in self.fuse_layer_encoder]
        de = [de_list[idx] for idx in self.fuse_layer_decoder]

        if not self.remove_class_token:  # class tokens have not been removed above
            en = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en]
            de = [d[:, 1 + self.encoder.num_register_tokens:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]
        return en, de


class ViTillv2(nn.Module):
    def __init__(
            self,
            encoder,
            bottleneck,
            decoder,
            target_layers=[2, 3, 4, 5, 6, 7]
    ) -> None:
        super(ViTillv2, self).__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = target_layers
        if not hasattr(self.encoder, 'num_register_tokens'):
            self.encoder.num_register_tokens = 0

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        en = []
        for i, blk in enumerate(self.encoder.blocks):
            if i <= self.target_layers[-1]:
                with torch.no_grad():
                    x = blk(x)
            else:
                continue
            if i in self.target_layers:
                en.append(x)

        x = self.fuse_feature(en)
        for i, blk in enumerate(self.bottleneck):
            x = blk(x)

        de = []
        for i, blk in enumerate(self.decoder):
            x = blk(x)
            de.append(x)

        side = int(math.sqrt(x.shape[1]))

        en = [e[:, self.encoder.num_register_tokens + 1:, :] for e in en]
        de = [d[:, self.encoder.num_register_tokens + 1:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]

        return en[::-1], de

    def fuse_feature(self, feat_list):
        return torch.stack(feat_list, dim=1).mean(dim=1)


class ViTillv3(nn.Module):
    def __init__(
            self,
            teacher,
            student,
            target_layers=[2, 3, 4, 5, 6, 7, 8, 9],
            fuse_dropout=0.,
    ) -> None:
        super(ViTillv3, self).__init__()
        self.teacher = teacher
        self.student = student
        if fuse_dropout > 0:
            self.fuse_dropout = nn.Dropout(fuse_dropout)
        else:
            self.fuse_dropout = nn.Identity()
        self.target_layers = target_layers
        if not hasattr(self.teacher, 'num_register_tokens'):
            self.teacher.num_register_tokens = 0

    def forward(self, x):
        with torch.no_grad():
            patch = self.teacher.prepare_tokens(x)
            x = patch
            en = []
            for i, blk in enumerate(self.teacher.blocks):
                if i <= self.target_layers[-1]:
                    x = blk(x)
                else:
                    continue
                if i in self.target_layers:
                    en.append(x)
            en = self.fuse_feature(en, fuse_dropout=False)

        x = patch
        de = []
        for i, blk in enumerate(self.student):
            x = blk(x)
            if i in self.target_layers:
                de.append(x)
        de = self.fuse_feature(de, fuse_dropout=False)

        en = en[:, 1 + self.teacher.num_register_tokens:, :]
        de = de[:, 1 + self.teacher.num_register_tokens:, :]
        side = int(math.sqrt(en.shape[1]))

        en = en.permute(0, 2, 1).reshape([x.shape[0], -1, side, side])
        de = de.permute(0, 2, 1).reshape([x.shape[0], -1, side, side])
        return [en.contiguous()], [de.contiguous()]

    def fuse_feature(self, feat_list, fuse_dropout=False):
        if fuse_dropout:
            feat = torch.stack(feat_list, dim=1)
            feat = self.fuse_dropout(feat).mean(dim=1)
            return feat
        else:
            return torch.stack(feat_list, dim=1).mean(dim=1)



def update_moving_average(ma_model, current_model, momentum=0.99):
    for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
        old_weight, up_weight = ma_params.data, current_params.data
        ma_params.data = update_average(old_weight, up_weight)

    for current_buffers, ma_buffers in zip(current_model.buffers(), ma_model.buffers()):
        old_buffer, up_buffer = ma_buffers.data, current_buffers.data
        ma_buffers.data = update_average(old_buffer, up_buffer, momentum)


def update_average(old, new, momentum=0.99):
    if old is None:
        return new
    return old * momentum + (1 - momentum) * new


def disable_running_stats(model):
    def _disable(module):
        if isinstance(module, _BatchNorm):
            module.backup_momentum = module.momentum
            module.momentum = 0

    model.apply(_disable)


def enable_running_stats(model):
    def _enable(module):
        if isinstance(module, _BatchNorm) and hasattr(module, "backup_momentum"):
            module.momentum = module.backup_momentum

    model.apply(_enable)
