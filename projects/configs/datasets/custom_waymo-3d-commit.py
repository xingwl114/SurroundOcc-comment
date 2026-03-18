# 【步骤 1：Waymo 空间与类别适配】
# Waymo 的感知范围通常比 nuScenes 更大，此处设定 X, Y 轴范围及高度 Z 轴
# 格式：[x_min, y_min, z_min, x_max, y_max, z_max]
point_cloud_range = [-74.88, -74.88, -2, 74.88, 74.88, 4]

# Waymo 官方标准的 3 大类检测目标，与 nuScenes 的 10 类不同
class_names = ['Car', 'Pedestrian', 'Cyclist']

# 定义数据集类型，这里通常指向 mmdet3d 中适配 Waymo 的自定义类
dataset_type = 'WaymoDataset' 
data_root = 'data/waymo/kitti_format/' # Waymo 数据通常被预处理为类似 KITTI 的格式以方便读取

# 【步骤 2：数据转换与输入模态】
input_modality = dict(
    use_lidar=True, # 开启激光雷达输入
    use_camera=False, # 基础配置中暂时关闭相机，若跑纯视觉 Occ 需要手动开启
    use_radar=False,
    use_map=False,
    use_external=False)

file_client_args = dict(backend='disk') # 指定从本地磁盘读取数据

# 【步骤 3：训练预处理流水线 (train_pipeline)】
# 核心意义：将 Waymo 的原始点云转化为满足 SurroundOcc 监督要求的格式
train_pipeline = [
    dict(
        type='LoadPointsFromFile', # 步骤 3.1：从 .bin 或 .npy 文件加载点云
        coord_type='LIDAR',
        load_dim=6, # Waymo 点云通常包含 [x, y, z, intensity, elongation, offset]
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='LoadPointsFromMultiSweeps', # 步骤 3.2：多帧聚合
        # 注意：Waymo 频率较高，聚合帧数需根据论文中的 4D 缝合逻辑进行微调
        sweeps_num=5, 
        file_client_args=file_client_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True), # 加载 3D 标注
    dict(
        type='RandomFlip3D', # 数据增强：水平或垂直翻转
        sync_2d=False,
        flip_ratio_bev_horizontal=0.5,
        flip_ratio_bev_vertical=0.5),
    dict(
        type='GlobalRotScaleTrans', # 数据增强：全局旋转与缩放
        rot_range=[-0.78539816, 0.78539816], # 对应正负 45 度
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0.5, 0.5, 0.5]),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range), # 空间范围截断
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range), # 目标范围截断
    dict(type='PointShuffle'), # 随机打乱点云顺序
    dict(type='DefaultFormatBundle3D', class_names=class_names), # 转换为张量
    dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d']) # 数据收集
]

# 【步骤 3.1：测试与验证流水线 (test_pipeline)】
test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=6,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=5,
        file_client_args=file_client_args),
    dict(
        type='MultiScaleFlipAug3D', # 测试时增强
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans',
                rot_range=[0, 0],
                scale_ratio_range=[1.0, 1.0],
                translation_std=[0, 0, 0]),
            dict(type='RandomFlip3D'),
            dict(
                type='PointsRangeFilter', point_cloud_range=point_cloud_range),
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['points'])
        ])
]

# 【步骤 4：数据集实体封装】
data = dict(
    samples_per_gpu=2, # Waymo 数据量巨大且场景复杂，单卡 Batch 通常设小一点
    workers_per_gpu=2,
    train=dict(
        type='RepeatDataset', # 使用重复包装器以增加每个 Epoch 的训练时长
        times=1,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file=data_root + 'waymo_infos_train.pkl', # 训练集索引
            split='training',
            pipeline=train_pipeline,
            modality=input_modality,
            classes=class_names,
            test_mode=False,
            box_type_3d='LiDAR')),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'waymo_infos_val.pkl', # 验证集索引
        split='training', # Waymo 习惯在训练子集中切出一部分做验证
        pipeline=test_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=True,
        box_type_3d='LiDAR'),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'waymo_infos_val.pkl',
        split='training',
        pipeline=test_pipeline,
        modality=input_modality,
        classes=class_names,
        test_mode=True,
        box_type_3d='LiDAR'))

# 【步骤 5：评估策略】
evaluation = dict(interval=24, pipeline=test_pipeline) # 每 24 个 Epoch 进行一次评估