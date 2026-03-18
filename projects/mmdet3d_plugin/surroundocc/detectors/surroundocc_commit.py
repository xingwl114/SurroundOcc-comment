# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

# 导入必要的库
from tkinter.messagebox import NO
import torch
from mmcv.runner import force_fp32, auto_fp16
from mmdet.models import DETECTORS
from mmdet3d.core import bbox3d2result
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from projects.mmdet3d_plugin.models.utils.grid_mask import GridMask
import time
import copy
import numpy as np
import mmdet3d
from projects.mmdet3d_plugin.models.utils.bricks import run_time
from projects.mmdet3d_plugin.datasets.evaluation_metrics import evaluation_reconstruction, evaluation_semantic
from sklearn.metrics import confusion_matrix as CM
import time, yaml, os
import torch.nn as nn
import pdb

# 【步骤 1：初始化与组件构建】
@DETECTORS.register_module() # 将此类注册到 MMDetection3D 的检测器库中
class SurroundOcc(MVXTwoStageDetector):
    def __init__(self,
                 use_grid_mask=False,    # 是否使用 GridMask 数据增强
                 pts_voxel_layer=None,   # 体素层配置
                 pts_voxel_encoder=None, # 体素编码器
                 pts_middle_encoder=None,# 中间层编码器
                 pts_fusion_layer=None,  # 特征融合层
                 img_backbone=None,      # 图像骨干网络（如 ResNet）
                 pts_backbone=None,      # 点云/3D骨干网络
                 img_neck=None,          # 图像 Neck（如 FPN）
                 pts_neck=None,          # 3D 特征 Neck
                 pts_bbox_head=None,     # 关键：Occupancy 预测头
                 img_roi_head=None,      # 图像 ROI 头（SurroundOcc 通常不用）
                 img_rpn_head=None,      # 图像 RPN 头
                 train_cfg=None,         # 训练配置
                 test_cfg=None,          # 测试配置
                 pretrained=None,        # 预训练权重路径
                 use_semantic=True,      # 是否进行语义识别
                 is_vis=False,           # 是否开启可视化模式
                 version='v1',           # 版本号
                 ):

        # 调用父类构造函数初始化基础组件
        super(SurroundOcc,
              self).__init__(pts_voxel_layer, pts_voxel_encoder,
                             pts_middle_encoder, pts_fusion_layer,
                             img_backbone, pts_backbone, img_neck, pts_neck,
                             pts_bbox_head, img_roi_head, img_rpn_head,
                             train_cfg, test_cfg, pretrained)
        
        # 初始化 GridMask 增强器（用于随机遮盖图像区域以提高鲁棒性）
        self.grid_mask = GridMask(
            True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask
        self.fp16_enabled = False       # 是否开启半精度训练标志

        self.use_semantic = use_semantic # 语义开关
        self.is_vis = is_vis           # 可视化开关

    # 【步骤 2：多视图特征提取逻辑】
    def extract_img_feat(self, img, img_metas, len_queue=None):
        """提取图像特征"""
        B = img.size(0)                 # 获取 Batch Size
        if img is not None:
            # 处理多维输入：将 [B, N, C, H, W]（N为相机数）拍平成 [B*N, C, H, W] 以喂给 2D 网络
            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_(0)         # 单样本情况压缩维度
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.reshape(B * N, C, H, W)
            
            # 如果开启了 GridMask，在图像输入 Backbone 前进行遮盖增强
            if self.use_grid_mask:
                img = self.grid_mask(img)

            # 运行 2D 骨干网络（ResNet）
            img_feats = self.img_backbone(img)
            
            # 如果输出是字典（某些 Backbone 的特性），转为列表
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None

        # 运行 2D Neck（FPN）进行多尺度特征融合
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)

        # 特征维度重排：将 [B*N, C, H, W] 还原回 [B, N, C, H, W]，方便后续 3D 转换
        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            if len_queue is not None:
                # 针对时序队列的处理
                img_feats_reshaped.append(img_feat.view(int(B/len_queue), len_queue, int(BN / B), C, H, W))
            else:
                # 常规多视角处理：[Batch, Cam_Num, Channel, H, W]
                img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped

    @auto_fp16(apply_to=('img'))
    def extract_feat(self, img, img_metas=None, len_queue=None):
        """核心特征提取接口"""
        # 封装了图像特征提取过程
        img_feats = self.extract_img_feat(img, img_metas, len_queue=len_queue)
        return img_feats

    # 【步骤 3：训练前向传播核心】
    def forward_pts_train(self,
                          pts_feats,    # 2D 图像特征
                          gt_occ,       # 3D 占用真值
                          img_metas):   # 元数据（相机参数等）

        # 核心：调用 OccHead 进行 2D->3D 投影和 Occupancy 预测
        outs = self.pts_bbox_head(
            pts_feats, img_metas)
        
        # 准备损失函数计算
        loss_inputs = [gt_occ, outs]
        # 计算 Occupancy 损失（通常包含 BCE 或交叉熵）
        losses = self.pts_bbox_head.loss(*loss_inputs, img_metas=img_metas)
        return losses

    def forward_dummy(self, img):
        """简单的前向测试，用于检查模型通路"""
        dummy_metas = None
        return self.forward_test(img=img, img_metas=[[dummy_metas]])

    def forward(self, return_loss=True, **kwargs):
        """MMDet 标准接口：根据 return_loss 决定走训练还是测试流"""
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)
    
    @auto_fp16(apply_to=('img', 'points'))
    def forward_train(self,
                      img_metas=None,
                      gt_occ=None,
                      img=None
                      ):
        """完整的训练迭代过程"""
        # 第一步：提取 2D 特征
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        losses = dict()
        # 第二步：计算 3D 损失
        losses_pts = self.forward_pts_train(img_feats, gt_occ,
                                             img_metas)

        losses.update(losses_pts) # 汇总所有 Loss
        return losses

    # 【步骤 4：推理与评价逻辑】
    def forward_test(self, img_metas, img=None, gt_occ=None, **kwargs):
        """测试阶段逻辑"""
        # 运行简单测试流程
        output = self.simple_test(
            img_metas, img, **kwargs)
        
        # 获取占用预测结果（通常取多尺度中的最高分辨率层）
        pred_occ = output['occ_preds']
        if type(pred_occ) == list:
            pred_occ = pred_occ[-1]
        
        # 如果开启可视化模式，生成点云文件并直接返回进度
        if self.is_vis:
            self.generate_output(pred_occ, img_metas)
            return pred_occ.shape[0]

        # 评估阶段：根据是否使用语义，调用不同的评价函数
        if self.use_semantic:
            class_num = pred_occ.shape[1]
            # 取 Softmax 概率最大的类别作为预测类别
            _, pred_occ = torch.max(torch.softmax(pred_occ, dim=1), dim=1)
            # 计算语义分割评价指标（如 mIoU）
            eval_results = evaluation_semantic(pred_occ, gt_occ, img_metas[0], class_num)
        else:
            # 几何重建评价：通过 Sigmoid 映射到 0-1
            pred_occ = torch.sigmoid(pred_occ[:, 0])
            eval_results = evaluation_reconstruction(pred_occ, gt_occ, img_metas[0])
        return {'evaluation': eval_results}
        
    def simple_test_pts(self, x, img_metas, rescale=False):
        """测试时调用 Head 的前向逻辑"""
        outs = self.pts_bbox_head(x, img_metas)
        return outs

    def simple_test(self, img_metas, img=None, rescale=False):
        """不带数据增强的简单推理"""
        # 1. 提取特征
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        # 2. 预测输出
        output = self.simple_test_pts(
            img_feats, img_metas, rescale=rescale)
        return output

    # 【步骤 5：3D 占用网格可视化生成】
    def generate_output(self, pred_occ, img_metas):
        """将模型输出转化为 PLY 点云文件用于 3D 查看"""
        import open3d as o3d # 动态导入 3D 库
        
        # 定义 nuScenes 16 类的颜色表 (RGB 格式)
        color_map = np.array(
                [
                    [0, 0, 0, 255],        # 空白 (Empty)
                    [255, 120, 50, 255],  # 障碍物
                    [255, 192, 203, 255], # 自行车
                    [255, 255, 0, 255],   # 巴士
                    [0, 150, 245, 255],   # 轿车
                    [0, 255, 255, 255],   # 工程车
                    [200, 180, 0, 255],   # 摩托车
                    [255, 0, 255, 255],   # 行人
                    [255, 240, 150, 255], # 交通锥
                    [135, 60, 0, 255],    # 挂车
                    [160, 32, 240, 255],  # 卡车
                    [255, 0, 255, 255],   # 可行驶面
                    [139, 137, 137, 255], # 其他平面
                    [75, 0, 75, 255],     # 人行道
                    [150, 240, 80, 255],  # 地形
                    [230, 230, 250, 255], # 人造物
                    [0, 175, 0, 255],     # 植被
                ]
            )
        
        # 获取最终的体素分类结果
        if self.use_semantic:
            _, voxel = torch.max(torch.softmax(pred_occ, dim=1), dim=1)
        else:
            voxel = torch.sigmoid(pred_occ[:, 0])
        
        # 遍历 Batch 中的每一个样本
        for i in range(voxel.shape[0]):
            # 构建体素网格的坐标系
            x = torch.linspace(0, voxel[i].shape[0] - 1, voxel[i].shape[0])
            y = torch.linspace(0, voxel[i].shape[1] - 1, voxel[i].shape[1])
            z = torch.linspace(0, voxel[i].shape[2] - 1, voxel[i].shape[2])
            X, Y, Z = torch.meshgrid(x, y, z)
            vv = torch.stack([X, Y, Z], dim=-1).to(voxel.device)
        
            # 筛选被“占用”的体素（阈值 > 0.5）
            vertices = vv[voxel[i] > 0.5]
            
            # 将归一化的网格索引坐标转换回真实世界的物理坐标 (米)
            vertices[:, 0] = (vertices[:, 0] + 0.5) * (img_metas[i]['pc_range'][3] - img_metas[i]['pc_range'][0]) /  img_metas[i]['occ_size'][0]  + img_metas[i]['pc_range'][0]
            vertices[:, 1] = (vertices[:, 1] + 0.5) * (img_metas[i]['pc_range'][4] - img_metas[i]['pc_range'][1]) /  img_metas[i]['occ_size'][1]  + img_metas[i]['pc_range'][1]
            vertices[:, 2] = (vertices[:, 2] + 0.5) * (img_metas[i]['pc_range'][5] - img_metas[i]['pc_range'][2]) /  img_metas[i]['occ_size'][2]  + img_metas[i]['pc_range'][2]
            
            vertices = vertices.cpu().numpy()
    
            # 创建 Open3D 点云对象
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(vertices)
            
            # 为点云着色
            if self.use_semantic:
                semantics = voxel[i][voxel[i] > 0].cpu().numpy()
                color = color_map[semantics] / 255.0 # 归一化 RGB 到 [0,1]
                pcd.colors = o3d.utility.Vector3dVector(color[..., :3])
                # 将坐标与语义标签拼接保存
                vertices = np.concatenate([vertices, semantics[:, None]], axis=-1)
    
            # 创建保存目录
            save_dir = os.path.join('visual_dir', img_metas[i]['occ_path'].replace('.npy', '').split('/')[-1])
            os.makedirs(save_dir, exist_ok=True)

            # 导出为 PLY 文件（可用 MeshLab 等查看）
            o3d.io.write_point_cloud(os.path.join(save_dir, 'pred.ply'), pcd)
            # 保存为 Numpy 文件
            np.save(os.path.join(save_dir, 'pred.npy'), vertices)
            
            # 同时复制原始相机图片，方便比对
            for cam_id, cam_path in enumerate(img_metas[i]['filename']):
                os.system('cp {} {}/{}.jpg'.format(cam_path, save_dir, cam_id))