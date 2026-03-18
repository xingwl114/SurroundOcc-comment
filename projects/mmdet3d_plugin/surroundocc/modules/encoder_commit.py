# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

from projects.mmdet3d_plugin.models.utils.bricks import run_time
from projects.mmdet3d_plugin.models.utils.visual import save_tensor
from .custom_base_transformer_layer import MyCustomBaseTransformerLayer
import copy
import warnings
from mmcv.cnn.bricks.registry import (ATTENTION,
                                      TRANSFORMER_LAYER,
                                      TRANSFORMER_LAYER_SEQUENCE)
from mmcv.cnn.bricks.transformer import TransformerLayerSequence
from mmcv.runner import force_fp32, auto_fp16
import numpy as np
import torch
import cv2 as cv
import mmcv
from mmcv.utils import TORCH_VERSION, digit_version
from mmcv.utils import ext_loader
import pdb
import torch.nn.functional as F
import torch.nn as nn
from mmcv.cnn import build_conv_layer, build_norm_layer, build_upsample_layer
ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])

@TRANSFORMER_LAYER_SEQUENCE.register_module()
class OccEncoder(TransformerLayerSequence):
    """
    负责管理 3D 体素 Query 的更新序列，核心在于 3D 到 2D 的坐标映射。
    """

    def __init__(self, *args, pc_range=None, return_intermediate=False, dataset_type='nuscenes',
                 **kwargs):
        super(OccEncoder, self).__init__(*args, **kwargs)
        self.return_intermediate = return_intermediate # 是否返回中间层输出
        self.pc_range = pc_range                        # 物理感知范围 [xmin, ymin, zmin, xmax, ymax, zmax]
        self.fp16_enabled = False                       # 强制不使用 fp16 以保证投影精度

    # 【步骤 1：生成 3D 参考点】
    @staticmethod
    def get_reference_points(H, W, Z, bs=1, device='cuda', dtype=torch.float):
        """在 3D 体素网格中生成归一化的参考点中心坐标 (0.5/N 到 (N-0.5)/N)"""
        
        # 生成 Z、X、Y 三个轴的线性分布坐标并扩展为3D网格 + 归一化处理
        zs = torch.linspace(0.5, Z - 0.5, Z, dtype=dtype,
                            device=device).view(Z, 1, 1).expand(Z, H, W) / Z
        xs = torch.linspace(0.5, W - 0.5, W, dtype=dtype,
                            device=device).view(1, 1, W).expand(Z, H, W) / W
        ys = torch.linspace(0.5, H - 0.5, H, dtype=dtype,
                            device=device).view(1, H, 1).expand(Z, H, W) / H
        
        # 堆叠坐标形成 [H*W*Z, 3] 的形状
        ref_3d = torch.stack((xs, ys, zs), -1)
        ref_3d = ref_3d.permute(3, 0, 1, 2).flatten(1).permute(1, 0)
        # 扩展 Batch 维度，形状变为 [bs, 1, num_query, 3]
        ref_3d = ref_3d[None, None].repeat(bs, 1, 1, 1)
        return ref_3d

    # 【步骤 2：投影转换（点采样）】
    # 此函数必须使用 fp32 以防坐标偏移失效
    @force_fp32(apply_to=('reference_points', 'img_metas'))
    def point_sampling(self, reference_points, pc_range,  img_metas):
        """将 3D 参考点投影到各个相机的 2D 像素坐标系"""

        # 2.1 提取并准备相机内外参矩阵 (Lidar 到 Image 的投影矩阵)
        lidar2img = []
        for img_meta in img_metas:
            lidar2img.append(img_meta['lidar2img'])
        lidar2img = np.asarray(lidar2img)
        lidar2img = reference_points.new_tensor(lidar2img)  # (B, N_cam, 4, 4)
        
        reference_points = reference_points.clone()

        # 2.2 将归一化坐标转换为真实物理坐标 (米)
        reference_points[..., 0:1] = reference_points[..., 0:1] * \
            (pc_range[3] - pc_range[0]) + pc_range[0]
        reference_points[..., 1:2] = reference_points[..., 1:2] * \
            (pc_range[4] - pc_range[1]) + pc_range[1]
        reference_points[..., 2:3] = reference_points[..., 2:3] * \
            (pc_range[5] - pc_range[2]) + pc_range[2]

        # 2.3 转换为齐次坐标 [x, y, z, 1] 准备矩阵乘法
        reference_points = torch.cat(
            (reference_points, torch.ones_like(reference_points[..., :1])), -1)

        reference_points = reference_points.permute(1, 0, 2, 3)
        D, B, num_query = reference_points.size()[:3]
        num_cam = lidar2img.size(1)

        # 2.4 维度对齐：准备进行 (B, N_cam, num_query) 的大批量矩阵乘法
        reference_points = reference_points.view(
            D, B, 1, num_query, 4).repeat(1, 1, num_cam, 1, 1).unsqueeze(-1)

        lidar2img = lidar2img.view(
            1, B, num_cam, 1, 4, 4).repeat(D, 1, 1, num_query, 1, 1)

        # 2.5 执行投影计算：P_cam = M_lidar2img * P_lidar
        reference_points_cam = torch.matmul(lidar2img.to(torch.float32),
                                            reference_points.to(torch.float32)).squeeze(-1)
        eps = 1e-5

        # 2.6 透视除法：从相机空间转换到图像像素空间 (u = x/z, v = y/z)
        # 同时生成 volume_mask：只有 z > 0 (在相机前方) 的点才有效
        volume_mask = (reference_points_cam[..., 2:3] > eps)
        reference_points_cam = reference_points_cam[..., 0:2] / torch.maximum(
            reference_points_cam[..., 2:3], torch.ones_like(reference_points_cam[..., 2:3]) * eps)

        # 2.7 归一化像素坐标到 [0, 1] 范围
        reference_points_cam[..., 0] /= img_metas[0]['img_shape'][0][1]
        reference_points_cam[..., 1] /= img_metas[0]['img_shape'][0][0]

        # 2.8 边界检查：只有落在图像范围内的点 mask 才为 True
        volume_mask = (volume_mask & (reference_points_cam[..., 1:2] > 0.0)
                    & (reference_points_cam[..., 1:2] < 1.0)
                    & (reference_points_cam[..., 0:1] < 1.0)
                    & (reference_points_cam[..., 0:1] > 0.0))
        
        # 处理异常值 (NaN)
        if digit_version(TORCH_VERSION) >= digit_version('1.8'):
            volume_mask = torch.nan_to_num(volume_mask)
        else:
            volume_mask = volume_mask.new_tensor(
                np.nan_to_num(volume_mask.cpu().numpy()))

        # 调整输出维度，方便后续 Attention 模块调用
        reference_points_cam = reference_points_cam.permute(2, 1, 3, 0, 4) # [num_cam, B, num_query, D, 2]
        volume_mask = volume_mask.permute(2, 1, 3, 0, 4).squeeze(-1)

        return reference_points_cam, volume_mask

    @auto_fp16()
    def forward(self,
                volume_query,
                key,
                value,
                *args,
                volume_h=None,
                volume_w=None,
                volume_z=None,
                spatial_shapes=None,
                level_start_index=None,
                **kwargs):
        """核心前向逻辑"""

        output = volume_query
        intermediate = []

        # 运行【步骤 1】：获取 3D 参考点
        ref_3d = self.get_reference_points(
                    volume_h, volume_w, volume_z, bs=volume_query.size(1),  device=volume_query.device, dtype=volume_query.dtype)

        # 运行【步骤 2】：计算投影坐标及掩码
        reference_points_cam, volume_mask = self.point_sampling(
            ref_3d, self.pc_range, kwargs['img_metas'])

        # 调整 Query 维度
        volume_query = volume_query.permute(1, 0, 2)

        # 【步骤 3：层级循环处理】
        # 依次通过每一个 OccLayer 进行特征融合
        for lid, layer in enumerate(self.layers):
            output = layer(
                volume_query,
                key,
                value,
                *args,
                ref_3d=ref_3d,
                volume_h=volume_h,
                volume_w=volume_w,
                volume_z=volume_z,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                reference_points_cam=reference_points_cam,
                bev_mask=volume_mask,
                **kwargs)

            volume_query = output
            if self.return_intermediate:
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output

@TRANSFORMER_LAYER.register_module()
class OccLayer(MyCustomBaseTransformerLayer):
    """
    具体的转换层：包含空间交叉注意力、FFN 和 特有的 3D 卷积层。
    """

    def __init__(self,
                 attn_cfgs,
                 feedforward_channels,
                 embed_dims,
                 ffn_dropout=0.0,
                 operation_order=None,
                 conv_num=1,                 # 该层包含的 3D 卷积数量
                 act_cfg=dict(type='ReLU', inplace=True),
                 norm_cfg=dict(type='LN'),
                 ffn_num_fcs=2,
                 **kwargs):
        super(OccLayer, self).__init__(
            attn_cfgs=attn_cfgs,
            feedforward_channels=feedforward_channels,
            embed_dims=embed_dims,
            ffn_dropout=ffn_dropout,
            operation_order=operation_order,
            act_cfg=act_cfg,
            norm_cfg=norm_cfg,
            ffn_num_fcs=ffn_num_fcs,
            **kwargs)
        self.fp16_enabled = False

        # 初始化 3D 卷积块 (Deblock) 用于提取局部几何特征
        # A. 消除“投影噪声” (Smoothing the Lifting Noise)
        # B. 学习局部空间几何 (Local Geometric Reasoning)
        # C. 特征的“深度加工”
        self.deblock = nn.ModuleList()
        conv_cfg=dict(type='Conv3d', bias=False)
        norm_cfg=dict(type='GN', num_groups=16, requires_grad=True)
        for i in range(conv_num):
            conv_layer = build_conv_layer(
                    conv_cfg,
                    in_channels=embed_dims,
                    out_channels=embed_dims,
                    kernel_size=3,
                    stride=1,
                    padding=1)
            deblock = nn.Sequential(conv_layer,
                                    build_norm_layer(norm_cfg, embed_dims)[1],
                                    nn.ReLU(inplace=True))
            self.deblock.append(deblock)

    def forward(self,
                query,
                key=None,
                value=None,
                query_pos=None,
                key_pos=None,
                attn_masks=None,
                query_key_padding_mask=None,
                key_padding_mask=None,
                ref_3d=None,
                volume_h=None,
                volume_w=None,
                volume_z=None,
                reference_points_cam=None,
                mask=None,
                spatial_shapes=None,
                level_start_index=None,
                **kwargs):
        """Transformer Layer 的标准前向，按 operation_order 执行"""

        norm_index = 0
        attn_index = 0
        ffn_index = 0
        identity = query
        
        # 处理注意力掩码
        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            attn_masks = [copy.deepcopy(attn_masks) for _ in range(self.num_attn)]
        else:
            assert len(attn_masks) == self.num_attn

        # 根据配置的顺序（如 cross_attn -> norm -> ffn -> norm -> conv）执行
        for layer in self.operation_order:
            
            # 【步骤 5：3D 卷积细化】
            if layer == 'conv':
                bs = query.shape[0]
                identity = query # 残差连接备份
                # 将 1D 序列恢复为 3D 空间结构 [B, C, Z, H, W] 进行 3D 卷积处理
                query = query.reshape(bs, volume_z, volume_h, volume_w, -1).permute(0, 4, 3, 2, 1)
                for i in range(len(self.deblock)):
                    query = self.deblock[i](query)
                # 重新展平回序列结构
                query = query.permute(0, 4, 3, 2, 1).reshape(bs, volume_z*volume_h*volume_w, -1)
                query = query + identity # 执行残差加法
    
            elif layer == 'norm':
                # 执行层归一化 (LayerNorm)
                query = self.norms[norm_index](query)
                norm_index += 1

            # 【步骤 4：空间交叉注意力（SCA）】
            elif layer == 'cross_attn':
                # 根据之前 point_sampling 计算出的坐标，从 2D 图像特征 (key/value) 中采样特征
                # 程序会去 self.attentions 里找到由这个 attn_cfgs 构建出的实例。
                # 它接收 ref_3d（3D 坐标）和 reference_points_cam（2D 投影点）。
                # 它执行这个“机械臂”动作：去图像特征图里抠出那几个像素点，把它们贴回到 3D 栅格里。
                query = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    identity if self.pre_norm else None,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    reference_points=ref_3d,
                    reference_points_cam=reference_points_cam,
                    mask=mask,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'ffn':
                # 执行前馈网络
                query = self.ffns[ffn_index](
                    query, identity if self.pre_norm else None)
                ffn_index += 1
            
        return query