
# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import (ATTENTION,
                                      TRANSFORMER_LAYER,
                                      TRANSFORMER_LAYER_SEQUENCE)
from mmcv.cnn.bricks.transformer import build_attention
import math
from mmcv.runner import force_fp32, auto_fp16

from mmcv.runner.base_module import BaseModule, ModuleList, Sequential

from mmcv.utils import ext_loader
from .multi_scale_deformable_attn_function import MultiScaleDeformableAttnFunction_fp32, \
    MultiScaleDeformableAttnFunction_fp16
from projects.mmdet3d_plugin.models.utils.bricks import run_time
ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])
import pdb

@ATTENTION.register_module()
class SpatialCrossAttention(BaseModule):
    """
    空间交叉注意力：负责将 3D Query 分发到对应的 2D 图像视图并收集特征。
    """

    def __init__(self,
                 embed_dims=256,
                 num_cams=6,
                 pc_range=None,
                 dropout=0.1,
                 init_cfg=None,
                 batch_first=False,
                 deformable_attention=dict(
                     type='MSDeformableAttention3D',
                     embed_dims=256,
                     num_levels=4),
                 **kwargs):
        super(SpatialCrossAttention, self).__init__(init_cfg)
        self.init_cfg = init_cfg
        self.dropout = nn.Dropout(dropout)
        self.pc_range = pc_range
        self.fp16_enabled = False # 几何计算强制 FP32
        # 构建核心的可变形注意力算子
        self.deformable_attention = build_attention(deformable_attention)
        self.embed_dims = embed_dims
        self.num_cams = num_cams
        self.output_proj = nn.Linear(embed_dims, embed_dims) # 输出投影层
        self.batch_first = batch_first
        self.init_weight()

    def init_weight(self):
        """参数初始化"""
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
    
    @force_fp32(apply_to=('query', 'key', 'value', 'query_pos', 'reference_points_cam'))
    def forward(self,
                query,                  # 3D 空间的 Query 输入: [bs, Q, C] -> [1, 80000, 128]
                key,                    # 2D 图像特征 输入: [N_cam, L, bs, C] -> [6, 23200, 1, 128]
                value,                  # 2D 图像特征 (与 key 相同)
                residual=None,          # 残差项
                query_pos=None,         # 位置编码
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,    # 2D 特征图的形状
                reference_points_cam=None, # 3D 点投影到 2D 相机平面的归一化坐标 [N_cam, bs, Q, D, 2] -> [6, 1, 80000, 1, 2]
                bev_mask=None,          # 掩码：判断哪些 3D 点落在哪些相机视野里 [N_cam, bs, Q, D] -> [6, 1, 80000, 1]
                level_start_index=None,
                flag='encoder',
                **kwargs):

        # 初始化 key 和 value
        if key is None:
            key = query
        if value is None:
            value = key
        # 处理残差备份
        if residual is None:
            inp_residual = query # 备份 identity [1, 80000, 128]
            slots = torch.zeros_like(query) # 用于存放收集到的 2D 特征
        if query_pos is not None:
            query = query + query_pos # 叠加位置编码

        bs, num_query, _ = query.size()
        D = reference_points_cam.size(3) # 深度方向的锚点数 D = 1

        # 【步骤 1：BEV 查询重组与过滤】
        # 统计每个相机视野内有多少个有效的 3D Query，并计算最大数量以优化显存
        indexes = []
        for i, mask_per_img in enumerate(bev_mask):
            # 统计当前相机 (index i) 覆盖的所有有效点索引
            # mask_per_img[0]: [80000, 1]
            # 这里的 index_query_per_img 维度为 [V_i]，V_i 为该相机可见的点数
            index_query_per_img = mask_per_img[0].sum(-1).nonzero().squeeze(-1)
            indexes.append(index_query_per_img)
        max_len = max([len(each) for each in indexes]) # 本批次中最多的可见点数

        # 创建重组后的张量，只处理“看得见”的点，极大地节省计算开销
        # 创建“临时中转站”张量，维度从 Q 压缩到了 V_max
        # queries_rebatch: [1, 6, V_max, 128]
        queries_rebatch = query.new_zeros(
            [bs, self.num_cams, max_len, self.embed_dims])
        # reference_points_rebatch: [1, 6, V_max, 1, 2]
        reference_points_rebatch = reference_points_cam.new_zeros(
            [bs, self.num_cams, max_len, D, 2])
        
        # 将原始 Query 按照相机视角重新装箱
        for j in range(bs):
            for i, reference_points_per_img in enumerate(reference_points_cam):   
                index_query_per_img = indexes[i]
                # 将该视角可见的 Query 提取出来
                queries_rebatch[j, i, :len(index_query_per_img)] = query[j, index_query_per_img]
                # 提取对应的投影参考点坐标
                reference_points_rebatch[j, i, :len(index_query_per_img)] = reference_points_per_img[j, index_query_per_img]

        # 整理 Key/Value 维度：合并 Batch 和 Camera，变为并行处理格式
        # 原 key: [6, 23200, 1, 128] -> permute -> [1, 6, 23200, 128]
        # reshape 后: [6, 23200, 128] (即 [bs * N_cam, L, C])
        num_cams, l, bs, embed_dims = key.shape
        key = key.permute(2, 0, 1, 3).reshape(bs * self.num_cams, l, self.embed_dims)
        value = value.permute(2, 0, 1, 3).reshape(bs * self.num_cams, l, self.embed_dims)

        # 【步骤 2：并行调用可变形注意力】
        # 这一步是 2D 到 3D 转换的核心计算发生地
        # 输入 query: [6, V_max, 128]
        # 输入 reference_points: [6, V_max, 1, 2]
        # 输出 queries 维度: [1, 6, V_max, 128]
        queries = self.deformable_attention(
            query=queries_rebatch.view(bs*self.num_cams, max_len, self.embed_dims), 
            key=key, 
            value=value,
            reference_points=reference_points_rebatch.view(bs*self.num_cams, max_len, D, 2), 
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index
        ).view(bs, self.num_cams, max_len, self.embed_dims)

        # 【步骤 3：特征填回与融合】
        # 将采样后的特征从“临时箱子”里拿出来，按索引填回原始的 3D 空间
        for j in range(bs):
            for i, index_query_per_img in enumerate(indexes):
                slots[j, index_query_per_img] += queries[j, i, :len(index_query_per_img)]

        # 【步骤 5：均值归一化与输出投影】
        # 计算每个 3D 点被多少个相机看到（处理重叠区域，如前后相机的交界）
        # bev_mask.sum(-1): [6, 1, 80000] -> 判断每个点被哪些相机看到
        # count 维度: [1, 80000] (记录每个体素点被多少路相机同时观测到)
        count = bev_mask.sum(-1) > 0
        count = count.permute(1, 2, 0).sum(-1)
        count = torch.clamp(count, min=1.0)
        # 求均值：防止重叠区域特征强度过大：slots / count -> [1, 80000, 128]
        slots = slots / count[..., None]
        # 最后线性层转换: [1, 80000, 128] -> [1, 80000, 128]
        slots = self.output_proj(slots)
        # 残差连接：最终返回加上残差的结果: [1, 80000, 128]
        return self.dropout(slots) + inp_residual

@ATTENTION.register_module()
class MSDeformableAttention3D(BaseModule):
    """
    3D 多尺度可变形注意力：在投影点周围寻找最有价值的像素点进行采样。
    """

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=4,
                 num_points=8,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=True,
                 norm_cfg=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        # 参数校验与初始化
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points # 每个 Query 在每层采样几个点
        # 线性层：预测采样点的 2D 偏移量
        self.sampling_offsets = nn.Linear(
            embed_dims, num_heads * num_levels * num_points * 2)
        # 线性层：预测采样点的注意力权重
        self.attention_weights = nn.Linear(embed_dims,
                                           num_heads * num_levels * num_points)
        # Value 的线性投影
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """初始化采样偏移量：默认呈放射状圆周分布"""
        constant_init(self.sampling_offsets, 0.)
        # ... (此处省略复杂的圆周分布初始化逻辑) ...
        self._is_init = True

    def forward(self,
                query,                  # 输入的 Query # [B, Q, D]
                key=None,
                value=None,             # [B, V, D]
                identity=None,
                query_pos=None,         # [B, Q, D]
                key_padding_mask=None,
                reference_points=None,  # [B, Q, Z, 2] (归一化的 [x, y] 坐标)
                spatial_shapes=None,    # [L, 2] (每层特征图的 H, W)
                level_start_index=None, # [L] (每层特征在 Flatten 后的起始索引)
                **kwargs):
        # B: Batch Size (批大小)
        # Q: Num Query (Query 数量，如 BEV 网格大小 H*W)
        # L: Num Levels (多尺度特征层数)
        # H: Num Heads (多头注意力的头数)
        # P: Num Points (每个 Query 在每层特征图上采样的点数)
        # D: Embed Dims (特征维度)
        # Z: Num Z Anchors (3D 空间中高度方向的采样点数/锚点)
        # V: Num Value (所有特征层像素的总和)

        # 传统 Transformer 靠的是全域点积（Global Dot-Product），
        # 而这里执行的是局部采样聚合（Local Sampling Aggregation）。我们把这个过程拆解为四个阶段
        # 1. Value 的特征准备 (V)
        # 做法：通过线性层进行投影，并切分为多个头。
        # 意义：这里的 Value 承载了 2D 图像的原始视觉特征。
        # 切分为 H 个头是为了让不同的注意力头能够学习到不同的视觉属性（比如一个头关注边缘，一个头关注色彩）
        # 2. Query 生成“采样指令” (Q)
        # 做法：Query 向量（3D Voxel 特征）经过两个独立的线性层，
        # 直接“吐出”了采样点的位置偏移（Offsets）和这些点的权重（Weights）。
        # 3. Key 的角色：隐式空间索引 (K)
        # Key 的角色由 spatial_shapes 和 reference_points 共同承担。
        # reference_points 告诉模型 Query 在哪里。
        # spatial_shapes 定义了 Key 所在的特征图网格。
        # 4. QKV 的最终交汇：采样与聚合
        # 执行逻辑：
        # 寻址：根据 Q 提供的偏移量 Delta_x 在 V（特征图）上找到坐标。
        # 提取：使用双线性插值从  V  中取出该坐标对应的特征向量。
        # 加权：乘以  Q  预测出来的  A （Attention Weights）。
        # 融合：将所有层（ L ）和所有采样点（ P ）的结果求和。

        # 初始化与维度调整
        if value is None: value = query
        if identity is None: identity = query
        if query_pos is not None: query = query + query_pos
        # bs=B, num_query=Q, num_value=V
        bs, num_query, _ = query.shape
        bs, num_value, _ = value.shape

        # Value 的特征准备 (V)： 对 Value 进行投影变换并切分为多头
        # [B, V, D] -> [B, V, D] -> [B, V, H, D/H]
        value = self.value_proj(value)
        value = value.view(bs, num_value, self.num_heads, -1)

        # 【步骤 4：计算偏移量与权重】
        # 4.1 预测相对于参考点的采样偏移 (dx, dy)
        # Query 生成“采样指令” (Q)
        # 全连接层线性映射 [B, Q, D] -> [B, Q, H*L*P*2] -> [B, Q, H, L, P, 2]
        sampling_offsets = self.sampling_offsets(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        # 4.2 预测采样点的 Softmax 权重
        # 全连接层线性映射 [B, Q, D] -> [B, Q, H*L*P] -> [B, Q, H, L, P]
        attention_weights = self.attention_weights(query).view(
            bs, num_query, self.num_heads, self.num_levels, self.num_points)
        # Softmax 归一化，对最后一个维度 P（采样点数）进行归一化。
        # 实现“注意力”的本质：加权筛选
        attention_weights = attention_weights.softmax(-1)

        # 4.3 将参考点坐标与预测的偏移量相加，得到最终的采样坐标
        # offset_normalizer: [L, 2], 值为 [[W0, H0], [W1, H1], ...]
        offset_normalizer = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        # reference_points 原本维度: [B, Q, Z, 2]
        bs, num_query, num_Z_anchors, xy = reference_points.shape
        # 坐标归一化并广播相加
        # [B, Q, Z, 2] -> [B, Q, 1, 1, 1, Z, 2]
        reference_points = reference_points[:, :, None, None, None, :, :]
        # 归一化偏移量
        # sampling_offsets: [B, Q, H, L, P, 2] / [1, 1, 1, L, 1, 2] -> [B, Q, H, L, P, 2]
        sampling_offsets = sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        # 计算采样位置 (将偏移量应用到参考点上：最终采样点 = 基础参考点 + 学习到的偏移量)
        # 偏移量 reshape 为: [B, Q, H, L, P, 1, 2]
        # 相加结果 sampling_locations: [B, Q, H, L, P, Z, 2]
        sampling_locations = reference_points + sampling_offsets.view(
            bs, num_query, self.num_heads, self.num_levels, -1, num_Z_anchors, 2)
        
        # 展平采样点
        # [B, Q, H, L, P, Z, 2] -> [B, Q, H, L, P*Z, 2]
        sampling_locations = sampling_locations.view(bs, num_query, self.num_heads, self.num_levels, -1, 2)

        # 4.4 核心 CUDA 算子调用：从图像特征图中执行高效的网格采样 (Grid Sample)
        # 输入：
        #   value: [B, V, H, D/H]
        #   sampling_locations: [B, Q, H, L, P*Z, 2]
        #   attention_weights: [B, Q, H, L, P] -> 注意：此处内部会处理 P 与 P*Z 的权重分配
        # QKV 的最终交汇：采样与聚合
        if torch.cuda.is_available() and value.is_cuda:
            MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            # CPU 回退方案: [B, Q, D]
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)
        # 输出维度: [B, Q, D]
        return output