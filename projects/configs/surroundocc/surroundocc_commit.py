# ======================== 【步骤 1：基础环境与全局常量】 ========================

_base_ = [
    '../datasets/custom_nus-3d.py', # 导入数据集定义（包含数据加载路径、基本的 Data Loader 配置）
    '../_base_/default_runtime.py'  # 导入运行时插件（如日志记录器、模型保存钩子等默认设置）
]

plugin = True                       # 标志位：启用自定义插件，允许 MMDetection3D 加载非官方原生代码
plugin_dir = 'projects/mmdet3d_plugin/' # 指定自定义插件（如 OccHead, OccEncoder）所在的文件夹路径

# 定义 3D 感知范围：[xmin, ymin, zmin, xmax, ymax, zmax]，单位为米 (m)
# 这里涵盖了以车为中心，前后左右各 50m，高度从地表下 5m 到上方 3m 的空间
point_cloud_range = [-50, -50, -5.0, 50, 50, 3.0]

# 定义最终输出的占用网格（Voxel）的分辨率：[X轴数量, Y轴数量, Z轴数量]
# 计算：100m/200 = 0.5m，即每个小方块代表 0.5m * 0.5m * 0.5m 的空间
occ_size = [200, 200, 16]

# 是否进行语义分割：True 表示不仅判断“有没有物体”，还要判断“是什么物体”
use_semantic = True

# 图像归一化参数：均值和标准差，这里采用的是 Caffe 模式（ResNet 在 ImageNet 上的标准预训练参数）
img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)

# nuScenes 数据集的 16 个语义类别名称
class_names =  ['barrier','bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle',
                'pedestrian', 'traffic_cone', 'trailer', 'truck', 'driveable_surface',
                'other_flat', 'sidewalk', 'terrain', 'manmade','vegetation']

# 传感器模态配置：SurroundOcc 是纯视觉算法，所以只开启相机（use_camera=True）
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=True)

# ======================== 【步骤 2：多尺度 (Multi-scale) 结构参数】 ========================
# SurroundOcc 采用了从粗到细（Coarse-to-Fine）的结构，分为三个 Level

_dim_ = [128, 256, 512]         # 三个尺度下 3D 特征向量的维度（通道数）
_ffn_dim_ = [256, 512, 1024]    # Transformer 中前馈网络（FFN）的隐藏层维度
volume_h_ = [100, 50, 25]       # 三个尺度在 X 轴上的网格数量（分辨率逐层减半）
volume_w_ = [100, 50, 25]       # 三个尺度在 Y 轴上的网格数量
volume_z_ = [8, 4, 2]           # 三个尺度在 Z 轴上的网格数量
_num_points_ = [2, 4, 8]        # 在执行 3D 可变形注意力采样时，每一层选取的采样点数
_num_layers_ = [1, 3, 6]        # 每个尺度的 Transformer Encoder 堆叠层数

# ======================== 【步骤 3：模型架构详解】 ========================

model = dict(
    type='SurroundOcc',         # 主模型类名
    use_grid_mask=True,         # 使用 GridMask 增强（随机遮挡部分图片）以增强模型鲁棒性
    use_semantic=use_semantic,  # 传递语义开关变量
    
    # 3.1 图像骨干网络 (2D Backbone)
    img_backbone=dict(
       type='ResNet',           # 选用经典的 ResNet-101
       depth=101,               # 网络深度
       num_stages=4,            # ResNet 的四个阶段
       out_indices=(1,2,3),     # 取最后三个阶段的特征图作为输出，用于构建多尺度特征
       frozen_stages=1,         # 冻结第一阶段权重（通常为浅层特征提取，无需微调）
       norm_cfg=dict(type='BN2d', requires_grad=False), # 2D 批归一化，训练时不更新
       norm_eval=True,          # 在训练阶段也将 BN 固定在 eval 模式
       style='caffe',           # Caffe 风格（stride=2 在 3x3 卷积上，而非 1x1）
       dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False), # 引入可变形卷积，捕捉非规则形状物体
       stage_with_dcn=(False, False, True, True)), # 在后两个阶段启用 DCN
    
    # 3.2 2D 特征融合层 (Neck)
    img_neck=dict(
        type='FPN',             # 特征金字塔网络
        in_channels=[512, 1024, 2048], # 对应 ResNet 后三个阶段的通道数
        out_channels=512,       # 统一输出为 512 通道
        start_level=0,          # 从输入的最底层特征图开始处理
        add_extra_convs='on_output', # 在输出端增加额外的卷积层
        num_outs=3,             # 输出 3 种尺度的特征图
        relu_before_extra_convs=True),
    
    # 3.3 核心预测头 (Occupancy Head)
    pts_bbox_head=dict(
        type='OccHead',         # 自定义占用头类
        volume_h=volume_h_,     # 传入预定义的三个尺度的 H 分量
        volume_w=volume_w_,     # 传入 W 分量
        volume_z=volume_z_,     # 传入 Z 分量
        num_query=900,          # 查询向量的数量（类似于 DETR 的 Object Queries）
        num_classes=17,         # 16 类物体 + 1 个 Empty（空闲空间）类
        # 3D 卷积解码器：将不同尺度的 3D 特征合并、上采样并输出最终预测
        conv_input=[_dim_[2], 256, _dim_[1], 128, _dim_[0], 64, 64], # 每一层 3D 卷积的输入通道
        conv_output=[256, _dim_[1], 128, _dim_[0], 64, 64, 32],       # 每一层 3D 卷积的输出通道
        out_indices=[0, 2, 4, 6],       # 指定输出预测结果的层索引
        upsample_strides=[1,2,1,2,1,2,1], # 步长为 2 代表该层进行 2 倍 3D 反卷积上采样
        embed_dims=_dim_,               # 嵌入维度
        img_channels=[512, 512, 512],   # 对应的 2D 图像特征通道数
        use_semantic=use_semantic,      # 是否开启语义预测
        
        # 3.4 空间转换器 (Perception Transformer)
        transformer_template=dict(
            type='PerceptionTransformer',
            embed_dims=_dim_,
            encoder=dict(
                type='OccEncoder',      # 专门用于处理 3D 占用空间的编码器
                num_layers=_num_layers_,# 每个尺度的层数
                pc_range=point_cloud_range, # 空间物理范围
                return_intermediate=False,  # 不返回中间层的计算结果（节省显存）
                transformerlayers=dict(
                    type='OccLayer',    # 单层 Transformer Layer 定义
                    attn_cfgs=[
                        dict(
                            type='SpatialCrossAttention', # 空间交叉注意力：将 2D 图像特征投影到 3D 空间
                            pc_range=point_cloud_range,
                            deformable_attention=dict(
                                type='MSDeformableAttention3D', # 核心：多尺度 3D 可变形注意力
                                embed_dims=_dim_,
                                num_points=_num_points_,
                                num_levels=1),
                            embed_dims=_dim_,
                        )
                    ],
                    feedforward_channels=_ffn_dim_, # 前馈网络维度
                    ffn_dropout=0.1,                # FFN 的 Dropout 比率
                    embed_dims=_dim_,               # 输入维度
                    conv_num=2,                     # 层内包含的 3D 卷积数量（用于局部特征平滑）
                    # 定义每一层内操作的顺序：先计算交叉注意力，然后归一化，再进 FFN，最后 3D 卷积
                    operation_order=('cross_attn', 'norm', 'ffn', 'norm', 'conv')))),
),
)

# ======================== 【步骤 4：数据处理流水线 (Pipeline)】 ========================

dataset_type = 'CustomNuScenesOccDataset' # 使用能处理真值占用标签的数据集类
data_root = 'data/nuscenes/'               # 数据集在硬盘上的存放路径
file_client_args = dict(backend='disk')    # 文件读取后端（从磁盘直接读取）

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True), # 加载 6 路环视相机图片
    dict(type='PhotoMetricDistortionMultiViewImage'),          # 颜色、亮度随机扭曲增强
    dict(type='LoadOccupancy', use_semantic=use_semantic),     # 加载 3D 占用预测的 Ground Truth (真值)
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),      # 图片归一化
    dict(type='PadMultiViewImage', size_divisor=32),           # 图片填充，确保长宽是 32 的倍数（适配 FPN）
    dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False), # 将数据转换为张量格式
    dict(type='CustomCollect3D', keys=['img', 'gt_occ'])       # 收集需要输入模型的数据键值对
]

# 测试流水线：去掉了颜色增强等随机操作，确保评估的一致性
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadOccupancy', use_semantic=use_semantic),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
    dict(type='CustomCollect3D', keys=['img','gt_occ'])
]

# ======================== 【步骤 5：数据加载器配置 (DataLoader)】 ========================

find_unused_parameters = True # 允许模型中有部分参数没参与梯度计算（常用于多分支网络）
data = dict(
    samples_per_gpu=1,        # 每张显卡放 1 个样本（Occ 算法极度吃显存，1 是常态）
    workers_per_gpu=4,        # 每张卡分配 4 个 CPU 线程读取数据
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='data/nuscenes_infos_train.pkl', # 训练集标注文件
        pipeline=train_pipeline,
        modality=input_modality,
        test_mode=False,
        use_valid_flag=True,      # 只使用带有有效标注的帧
        occ_size=occ_size,
        pc_range=point_cloud_range,
        use_semantic=use_semantic,
        classes=class_names,
        box_type_3d='LiDAR'),
    val=dict(type=dataset_type,   # 验证集配置，使用测试流水线
             data_root=data_root,
             ann_file='data/nuscenes_infos_val.pkl',
             pipeline=test_pipeline,  
             occ_size=occ_size,
             pc_range=point_cloud_range,
             use_semantic=use_semantic,
             classes=class_names,
             modality=input_modality),
    test=dict(type=dataset_type,  # 测试集配置
              data_root=data_root,
              ann_file='data/nuscenes_infos_val.pkl',
              pipeline=test_pipeline, 
              occ_size=occ_size,
              pc_range=point_cloud_range,
              use_semantic=use_semantic,
              classes=class_names,
              modality=input_modality),
    shuffler_sampler=dict(type='DistributedGroupSampler'), # 分布式训练下的随机采样器
    nonshuffler_sampler=dict(type='DistributedSampler')    # 顺序采样器（用于验证）
)

# ======================== 【步骤 6：优化器与训练调度】 ========================

optimizer = dict(
    type='AdamW',               # 推荐用于 Transformer 的 AdamW 优化器
    lr=2e-4,                    # 基础学习率
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1), # ResNet 是预训练好的，学习率设为原来的 0.1 倍，防止调崩
        }),
    weight_decay=0.01)          # 权重衰减系数（L2 正则化）

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2)) # 梯度裁剪：防止梯度爆炸，最大模长 35

lr_config = dict(
    policy='CosineAnnealing',   # 余弦退火学习率策略
    warmup='linear',            # 线性预热阶段
    warmup_iters=500,           # 训练前 500 次迭代作为预热
    warmup_ratio=1.0 / 3,       # 预热起始学习率比例
    min_lr_ratio=1e-3)          # 最终退火到的最小学习率比例

total_epochs = 24 # 训练 24 个 Epoch
evaluation = dict(interval=1, pipeline=test_pipeline) # 每个 Epoch 结束后跑一次验证集评估指标

runner = dict(type='EpochBasedRunner', max_epochs=total_epochs) # 运行器设置

# 加载 FCOS3D 的预训练权重。这非常重要！
# SurroundOcc 需要 2D Backbone 具备一定的 3D 空间感知能力，FCOS3D 是最佳起点。
load_from = 'ckpts/r101_dcn_fcos3d_pretrain.pth'

log_config = dict(
    interval=50,                # 每 50 次迭代在屏幕上打印一次 Loss 等信息
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook') # 开启 Tensorboard 可视化
    ])

checkpoint_config = dict(interval=1) # 每个 Epoch 保存一次权重文件（.pth）