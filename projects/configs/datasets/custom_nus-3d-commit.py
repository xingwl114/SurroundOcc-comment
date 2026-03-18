# 【步骤 1：空间与类别定义】
# 如果点云范围发生变化，模型内部的 Voxel 划分也需随之调整 [cite: 238, 239]
# 格式为 [x_min, y_min, z_min, x_max, y_max, z_max]
point_cloud_range = [-50, -50, -5, 50, 50, 3] 

# 定义 nuScenes 数据集的 10 个标准检测类别 [cite: 29]
class_names = [
    'car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'barrier'
]
dataset_type = 'NuScenesDataset_eval_modified' # 使用修改后的 nuScenes 数据集类
data_root = 'data/nuscenes/' # 数据集存放的根目录 [cite: 50]

# 设置输入模态：此处仅开启 LiDAR，关闭摄像头/雷达/地图等输入
input_modality = dict(
    use_lidar=True,
    use_camera=False,
    use_radar=False,
    use_map=False,
    use_external=False)
file_client_args = dict(backend='disk') # 定义文件读取后端为本地磁盘

# 【步骤 2：训练数据流管道 (train_pipeline)】
# 负责从原始文件到进入模型前的所有预处理操作 [cite: 13, 108]
train_pipeline = [
    dict(
        type='LoadPointsFromFile', # 步骤 2.1：从磁盘加载原始点云 [cite: 22, 25]
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='LoadPointsFromMultiSweeps', # 步骤 3：聚合多帧点云（Sweeps）以增加密度 [cite: 16, 52, 250]
        sweeps_num=10, # 聚合当前帧及前 10 帧数据
        file_client_args=file_client_args),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True), # 加载 3D 边界框标签 [cite: 200]
    dict(
        type='GlobalRotScaleTrans', # 数据增强：全局旋转、缩放、平移
        rot_range=[-0.3925, 0.3925],
        scale_ratio_range=[0.95, 1.05],
        translation_std=[0, 0, 0]),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5), # 数据增强：BEV 水平镜像翻转
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range), # 过滤掉感知范围外的点 [cite: 238]
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range), # 过滤掉感知范围外的物体
    dict(type='ObjectNameFilter', classes=class_names), # 仅保留定义的 10 类物体 [cite: 29]
    dict(type='PointShuffle'), # 打乱点云顺序，增加训练鲁棒性
    dict(type='DefaultFormatBundle3D', class_names=class_names), # 将数据封装为模型可读取的张量格式
    dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d']) # 最终收集送入模型的数据项
]

# 【步骤 2.2：测试数据流管道 (test_pipeline)】
test_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=10,
        file_client_args=file_client_args),
    dict(
        type='MultiScaleFlipAug3D', # 测试时增强（TTA）：支持多尺度和翻转测试
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='GlobalRotScaleTrans', # 测试时不进行随机变换
                rot_range=[0, 0],
                scale_ratio_range=[1., 1.],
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

# 【步骤 2.3：评估数据流管道 (eval_pipeline)】
eval_pipeline = [
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='LoadPointsFromMultiSweeps',
        sweeps_num=10,
        file_client_args=file_client_args),
    dict(
        type='DefaultFormatBundle3D',
        class_names=class_names,
        with_label=False),
    dict(type='Collect3D', keys=['points'])
]

# 【步骤 4：数据集实体配置】
# 定义训练、验证和测试的具体数据集参数
data = dict(
    samples_per_gpu=4, # 每个 GPU 的 Batch Size
    workers_per_gpu=4, # 每个 GPU 的数据加载线程数
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'nuscenes_infos_train.pkl', # 训练集索引文件
        pipeline=train_pipeline, # 绑定训练 Pipeline
        classes=class_names,
        modality=input_modality,
        test_mode=False,
        box_type_3d='LiDAR'), # 显式声明使用 LiDAR 坐标系的边界框 [cite: 208]
    val=dict(
        type=dataset_type,
        ann_file=data_root + 'nuscenes_infos_val.pkl', # 验证集索引文件
        pipeline=test_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR'),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=data_root + 'nuscenes_infos_val.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR'))

# 【步骤 5：评估参数设定】
# 默认训练 24 个 Epoch，此处设置每 24 个 Epoch 评估一次 [cite: 55]
evaluation = dict(interval=24, pipeline=eval_pipeline)