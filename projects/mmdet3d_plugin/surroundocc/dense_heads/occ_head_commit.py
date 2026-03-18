# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.models import HEADS
from mmcv.runner import force_fp32, auto_fp16
import numpy as np
import mmcv
import cv2 as cv
from projects.mmdet3d_plugin.models.utils.visual import save_tensor
from projects.mmdet3d_plugin.surroundocc.loss.loss_utils import multiscale_supervision, geo_scal_loss, sem_scal_loss
from mmcv.cnn import build_conv_layer, build_norm_layer, build_upsample_layer
from mmdet.models.utils import build_transformer
from mmcv.cnn.utils.weight_init import constant_init
import os
from torch.autograd import Variable
try:
    from itertools import  ifilterfalse
except ImportError: # py3k
    from itertools import  filterfalse as ifilterfalse

@HEADS.register_module()
class OccHead(nn.Module): 
    # 【步骤 1：组件初始化】
    def __init__(self,
                 *args,
                 transformer_template=None,  # Transformer 的配置模板
                 num_classes=17,             # 分类数（16类+1空闲）
                 volume_h=200,               # 最终输出的 3D 高度 (X轴)
                 volume_w=200,               # 最终输出的 3D 宽度 (Y轴)
                 volume_z=16,                # 最终输出的 3D 深度 (Z轴)
                 upsample_strides=[1, 2, 1, 2], # 上采样步长序列
                 out_indices=[0, 2, 4, 6],      # 指定哪些层产生预测输出
                 conv_input=None,            # 3D 卷积输入通道列表
                 conv_output=None,           # 3D 卷积输出通道列表
                 embed_dims=None,            # 特征嵌入维度列表 [128, 256, 512]
                 img_channels=None,          # 输入图像特征通道数
                 use_semantic=True,          # 是否开启语义预测
                 **kwargs):
        super(OccHead, self).__init__()
        # 保存基础参数
        self.conv_input = conv_input
        self.conv_output = conv_output
        self.num_classes = num_classes
        self.volume_h = volume_h
        self.volume_w = volume_w
        self.volume_z = volume_z
        self.img_channels = img_channels
        self.use_semantic = use_semantic
        self.embed_dims = embed_dims

        self.fpn_level = len(self.embed_dims) # 多尺度层数 (通常为 3)
        self.upsample_strides = upsample_strides
        self.out_indices = out_indices
        self.transformer_template = transformer_template

        # 初始化具体的网络层
        self._init_layers()

    def _init_layers(self):
        """内部子模块构建：Transformer、3D反卷积、分类器"""
        # 1.1 构建多尺度 Transformer 编码器列表
        self.transformer = nn.ModuleList()
        for i in range(self.fpn_level):
            # 深拷贝模板并根据当前尺度修改参数
            transformer = copy.deepcopy(self.transformer_template)
            transformer.embed_dims = transformer.embed_dims[i] # 对应尺度的维度
            # 设置可变形注意力的采样点数
            transformer.encoder.transformerlayers.attn_cfgs[0].deformable_attention.num_points = \
                self.transformer_template.encoder.transformerlayers.attn_cfgs[0].deformable_attention.num_points[i]
            # 设置 FFN 和 Embed 维度
            transformer.encoder.transformerlayers.feedforward_channels = \
                self.transformer_template.encoder.transformerlayers.feedforward_channels[i]
            transformer.encoder.transformerlayers.embed_dims = \
                self.transformer_template.encoder.transformerlayers.embed_dims[i]
            transformer.encoder.transformerlayers.attn_cfgs[0].embed_dims = \
                self.transformer_template.encoder.transformerlayers.attn_cfgs[0].embed_dims[i]
            transformer.encoder.transformerlayers.attn_cfgs[0].deformable_attention.embed_dims = \
                self.transformer_template.encoder.transformerlayers.attn_cfgs[0].deformable_attention.embed_dims[i]
            # 设置该尺度的 Encoder 层数
            transformer.encoder.num_layers = self.transformer_template.encoder.num_layers[i]
            # 实例化 Transformer
            transformer_i = build_transformer(transformer)
            self.transformer.append(transformer_i)

        # 1.2 构建 3D 上采样块 (Deblocks)
        self.deblocks = nn.ModuleList()
        upsample_strides = self.upsample_strides
        out_channels = self.conv_output
        in_channels = self.conv_input
        # 配置归一化和卷积类型
        norm_cfg=dict(type='GN', num_groups=16, requires_grad=True) # 使用 GroupNorm
        upsample_cfg=dict(type='deconv3d', bias=False) # 3D 转置卷积（反卷积）
        conv_cfg=dict(type='Conv3d', bias=False)       # 标准 3D 卷积

        for i, out_channel in enumerate(out_channels):
            stride = upsample_strides[i]
            if stride > 1:
                # 如果步长 > 1，使用反卷积进行空间放大
                upsample_layer = build_upsample_layer(
                    upsample_cfg,
                    in_channels=in_channels[i],
                    out_channels=out_channel,
                    kernel_size=upsample_strides[i],
                    stride=upsample_strides[i])
            else:
                # 如果步长 = 1，使用普通的 3x3 3D 卷积进行特征细化
                upsample_layer = build_conv_layer(
                    conv_cfg,
                    in_channels=in_channels[i],
                    out_channels=out_channel,
                    kernel_size=3,
                    stride=1,
                    padding=1)

            # 组合成 卷积->归一化->激活 的序列
            deblock = nn.Sequential(upsample_layer,
                                    build_norm_layer(norm_cfg, out_channel)[1],
                                    nn.ReLU(inplace=True))
            self.deblocks.append(deblock)

        # 1.3 构建 Occupancy 预测层（1x1 卷积实现分类）
        self.occ = nn.ModuleList()
        for i in self.out_indices:
            if self.use_semantic:
                # 语义预测：输出通道为类别数 (17)
                occ = build_conv_layer(
                    conv_cfg,
                    in_channels=out_channels[i],
                    out_channels=self.num_classes,
                    kernel_size=1,
                    stride=1,
                    padding=0)
                self.occ.append(occ)
            else:
                # 几何预测：输出通道为 1 (判断是否占用)
                occ = build_conv_layer(
                    conv_cfg,
                    in_channels=out_channels[i],
                    out_channels=1,
                    kernel_size=1,
                    stride=1,
                    padding=0)
                self.occ.append(occ)

        # 1.4 构建多尺度 3D 空间 Query (Volume Embedding)
        # 做什么：维度映射： 它为每一个尺度的 3D 网格生成了一个查找表
        # 目的：（1）提供 Transformer 的“提问者”（Starting Queries）；
        # （2）学习“空间先验”（Spatial Priors）
        # （3）实现“多尺度感知”（Multi-scale Strategy）
        self.volume_embedding = nn.ModuleList()
        for i in range(self.fpn_level):
            # 将 3D 空间展平为 1D 序列进行 Embedding 初始化
            self.volume_embedding.append(nn.Embedding(
                    self.volume_h[i] * self.volume_w[i] * self.volume_z[i], self.embed_dims[i]))

        # 1.5 构建图像到 Embedding 的转换卷积 (1x1 卷积统一通道)
        # 做什么： 1x1 卷积： 它不改变图像的空间分辨率（ H  和  W ），只在通道维度（ C ）上进行线性组合。
        # 维度映射： 它将 2D 骨干网络输出的固定通道数（如  512 ）强制转换为与 3D 空间 Query（embed_dims）一致的维度（如  128, 256, 512 ）。
        # 目的：（1）满足 Transformer 交叉注意力的数学要求（Dimensionality Alignment）
        # 多尺度下的特征归一化（Multi-scale Consistency）
        # 引入非线性表达（Feature Refinement）
        self.transfer_conv = nn.ModuleList()
        norm_cfg=dict(type='GN', num_groups=16, requires_grad=True)
        conv_cfg=dict(type='Conv2d', bias=True)
        for i in range(self.fpn_level):
            transfer_layer = build_conv_layer(
                    conv_cfg,
                    in_channels=self.img_channels[i],
                    out_channels=self.embed_dims[i],
                    kernel_size=1,
                    stride=1)
            transfer_block = nn.Sequential(transfer_layer,
                    nn.ReLU(inplace=True))
            self.transfer_conv.append(transfer_block)
        
    def init_weights(self):
        """权重初始化"""
        for i in range(self.fpn_level):
            self.transformer[i].init_weights()
        for m in self.modules():
            if hasattr(m, 'conv_offset'):
                constant_init(m.conv_offset, 0)

    @auto_fp16(apply_to=('mlvl_feats'))
    def forward(self, mlvl_feats, img_metas):
        """
        前向传播逻辑
        输入 mlvl_feats (list): [
            Scale_0: [B, N_cam, 512, H/8, W/8],  # 1/8 分辨率
            Scale_1: [B, N_cam, 512, H/16, W/16],# 1/16 分辨率
            Scale_2: [B, N_cam, 512, H/32, W/32] # 1/32 分辨率
        ]
        """
        # 获取 batch size 和相机数量
        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype = mlvl_feats[0].dtype

        # 【步骤 2：Query 生成与 2D-3D 转换】
        volume_embed = []
        for i in range(self.fpn_level):
            # 2.1 提取当前尺度的 3D 空间 Query 权重
            # volume_queries 维度: [H_i * W_i * Z_i, C_i] 
            # 例如 Scale_0: [100*100*8, 128] | Scale_2: [25*25*2, 512]
            volume_queries = self.volume_embedding[i].weight.to(dtype)
            
            volume_h = self.volume_h[i]
            volume_w = self.volume_w[i]
            volume_z = self.volume_z[i]

            # 2.2 准备 2D 图像特征：reshape 为 4D 后通过 1x1 卷积转换通道
            # mlvl_feats[i] 维度: [B, N_cam, 512, H_img_i, W_img_i]
            _, _, C, H, W = mlvl_feats[i].shape
            # reshape 为 4D: [B*N_cam, 512, H_img_i, W_img_i]
            # transfer_conv[i] 转换通道后: [B*N_cam, C_i, H_img_i, W_img_i]
            # reshape 回 5D: [B, N_cam, C_i, H_img_i, W_img_i]
            view_features = self.transfer_conv[i](mlvl_feats[i].reshape(bs*num_cam, C, H, W)).reshape(bs, num_cam, -1, H, W)

            # 2.3 核心：运行 Transformer 将图像特征投影到 3D Query 中
            # 输入: 2D特征 [B, N, C_i, H, W], 3D Query [Total_Voxel_i, C_i]
            # 输出 volume_embed_i 维度: [B, H_i*W_i*Z_i, C_i]
            # 结果为对应分辨率的 3D 特征体
            volume_embed_i = self.transformer[i](
                [view_features],
                volume_queries,
                volume_h=volume_h,
                volume_w=volume_w,
                volume_z=volume_z,
                img_metas=img_metas
            )
            volume_embed.append(volume_embed_i)
        
        # 2.4 将展平的特征重新排列为 5D 张量：[B, C, Z, W, H]
        volume_embed_reshape = []
        for i in range(self.fpn_level):
            volume_h = self.volume_h[i]
            volume_w = self.volume_w[i]
            volume_z = self.volume_z[i]
            # 将 [BS, Z*W*H, C] 还原为空间结构并置换维度
            # 先 reshape: [B, Z_i, H_i, W_i, C_i]
            # 再 permute(0, 4, 3, 2, 1): 将通道移至第2维，并翻转空间轴
            # 最终 volume_embed_reshape_i 维度: [B, C_i, W_i, H_i, Z_i]
            # 例如 Scale_2 (i=2): [B, 512, 25, 25, 2]
            volume_embed_reshape_i = volume_embed[i].reshape(bs, volume_z, volume_h, volume_w, -1).permute(0, 4, 3, 2, 1)
            volume_embed_reshape.append(volume_embed_reshape_i)
        
        # 【步骤 3：多尺度特征融合与上采样】
        outputs = []
        # 从最深层 (分辨率最低) 的特征开始处理
        # 从最深层 (Scale_2: 1/4分辨率) 开始处理。result 初始维度: [B, 512, 25, 25, 2]
        result = volume_embed_reshape.pop()
        # 遍历上采样序列 (upsample_strides: [1, 2, 1, 2, 1, 2, 1])
        for i in range(len(self.deblocks)):
            # 3.1 运行 3D 卷积/反卷积块
            # i=0: [B, 512, 25, 25, 2] -> [B, 256, 25, 25, 2] (Stride 1)
            # i=1: [B, 256, 25, 25, 2] -> [B, 256, 50, 50, 4] (Stride 2 上采样)
            result = self.deblocks[i](result)

            if i in self.out_indices:
                # 3.2 如果当前层在输出列表中，记录下来用于后续预测
                # 3.2 如果在输出索引中，保存当前尺度的特征图
                # i=0: [B, 256, 25, 25, 2] (Output_0)
                # i=2: [B, 128, 50, 50, 4] (Output_1)
                # i=4: [B, 64, 100, 100, 8] (Output_2)
                # i=6: [B, 32, 200, 200, 16] (Output_3, 最终分辨率)
                outputs.append(result)
            elif i < len(self.deblocks) - 2:  
                # 3.3 关键：跳跃连接 (Skip Connection)
                # 将低分辨率上采样后的结果与原始的高一级的 3D 特征相加融合
                # 3.3 跳跃连接 (Skip Connection)：在下一次上采样前，融合更高分辨率的原始特征
                # 当 i=1 完成上采样后，result 维度为 [B, 256, 50, 50, 4]
                # 此时 pop() 得到 Scale_1: [B, 256, 50, 50, 4]，两者维度匹配，直接相加
                volume_embed_temp = volume_embed_reshape.pop()
                result = result + volume_embed_temp
            
        # 【步骤 4：生成最终预测】
        occ_preds = []
        for i in range(len(outputs)):
            # 对各个尺度的 3D 特征进行 1x1 卷积分类
            # 对各尺度输出进行 1x1x1 卷积实现语义分类
            # outputs[0]: [B, 256, 25, 25, 2]   -> occ_pred: [B, 17, 25, 25, 2]
            # outputs[1]: [B, 128, 50, 50, 4]   -> occ_pred: [B, 17, 50, 50, 4]
            # outputs[2]: [B, 64, 100, 100, 8]  -> occ_pred: [B, 17, 100, 100, 8]
            # outputs[3]: [B, 32, 200, 200, 16] -> occ_pred: [B, 17, 200, 200, 16]
            occ_pred = self.occ[i](outputs[i])
            occ_preds.append(occ_pred)

        outs = {
            'volume_embed': volume_embed, # 原始 3D 特征
            'occ_preds': occ_preds,       # 多个尺度的占用预测结果
        }
        return outs

    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_occ,          # 占用真值
             preds_dicts,     # 模型预测结果
             img_metas):
        """计算多尺度 Loss"""
        
        # 情况 A：非语义模式 (纯几何重建)
        if not self.use_semantic:
            loss_dict = {}
            for i in range(len(preds_dicts['occ_preds'])):
                pred = preds_dicts['occ_preds'][i][:, 0]
                # 计算真值相对于当前预测的分辨率比例
                ratio = 2**(len(preds_dicts['occ_preds']) - 1 - i)
                # 对真值进行下采样以对齐预测尺度
                gt = multiscale_supervision(gt_occ.clone(), ratio, preds_dicts['occ_preds'][i].shape)
                # 合并 BCE 损失和几何缩放损失
                loss_occ_i = (F.binary_cross_entropy_with_logits(pred, gt) + geo_scal_loss(pred, gt.long(), semantic=False))
                # 尺度加权：分辨率越低权重越小
                loss_occ_i =  loss_occ_i * ((0.5)**(len(preds_dicts['occ_preds']) - 1 -i))
                loss_dict['loss_occ_{}'.format(i)] = loss_occ_i
    
        # 情况 B：语义预测模式 (默认)
        else:
            pred = preds_dicts['occ_preds']
            # 标准交叉熵损失，忽略 255 (通常为未标注区域)
            criterion = nn.CrossEntropyLoss(
                ignore_index=255, reduction="mean"
            )
            loss_dict = {}
        
            for i in range(len(preds_dicts['occ_preds'])):
                pred = preds_dicts['occ_preds'][i]
                ratio = 2**(len(preds_dicts['occ_preds']) - 1 - i)
                # 真值多尺度对齐
                # A. 真值下采样 (Ground Truth Alignment)；
                # 动作：将原始的高分辨率真值标签（如  200 * 200 * 16 ）按照比例 ratio 进行下采样。
                # 目的：让  25 * 25 * 2  的预测结果去对比  25 * 25 * 2  的真值。
                # 由于预测和真值的维度必须完全一致才能计算 Loss，所以必须进行这种“对齐”。
                gt = multiscale_supervision(gt_occ.clone(), ratio, preds_dicts['occ_preds'][i].shape)
                # 综合损失：交叉熵 + 语义缩放损失 + 几何缩放损失 (Geo-Scal)
                # B. 三合一组合损失 (Loss Composition)
                # CrossEntropyLoss (criterion)：基础分，判断每个格子（Voxel）的语义类别对不对。
                # sem_scal_loss (语义缩放损失)：专门优化类别不平衡。只关注某个类别的形状对不对，解决“马路太大、路灯太小”的问题。
                # geo_scal_loss (几何缩放损失)：解决 3D 空间的稀疏性。它更关注“这地方到底有没有东西”，即使认错了类别，也要先保证把物体的几何轮廓描对。
                loss_occ_i = (criterion(pred, gt.long()) + sem_scal_loss(pred, gt.long()) + geo_scal_loss(pred, gt.long()))
                # 尺度加权
                loss_occ_i = loss_occ_i * ((0.5)**(len(preds_dicts['occ_preds']) - 1 -i))
                loss_dict['loss_occ_{}'.format(i)] = loss_occ_i
                    
        return loss_dict