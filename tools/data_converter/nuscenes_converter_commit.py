# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li (适配 SurroundOcc/BEVFormer)
# ---------------------------------------------
import mmcv
import numpy as np
import os
from collections import OrderedDict
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points
from os import path as osp
from pyquaternion import Quaternion
from shapely.geometry import MultiPoint, box
from typing import List, Tuple, Union

from mmdet3d.core.bbox.box_np_ops import points_cam2img
from mmdet3d.datasets import NuScenesDataset

# 定义 nuScenes 官方的 10 类检测目标
nus_categories = ('car', 'truck', 'trailer', 'bus', 'construction_vehicle',
                  'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
                  'barrier')

# 定义目标属性状态
nus_attributes = ('cycle.with_rider', 'cycle.without_rider',
                  'pedestrian.moving', 'pedestrian.standing',
                  'pedestrian.sitting_lying_down', 'vehicle.moving',
                  'vehicle.parked', 'vehicle.stopped', 'None')


# 【步骤 1】主入口函数：驱动整个 Info 文件的生成流程
def create_nuscenes_infos(root_path,
                          out_path,
                          can_bus_root_path,
                          info_prefix,
                          version='v1.0-trainval',
                          max_sweeps=10):
    """创建 nuScenes 数据集的 info 文件（.pkl 索引）。"""
    from nuscenes.nuscenes import NuScenes  # 局部导入官方开发库
    from nuscenes.can_bus.can_bus_api import NuScenesCanBus  # 导入总线数据接口
    print(version, root_path)  # 打印当前数据集版本与根目录
    
    # 实例化数据集管理对象
    nusc = NuScenes(version=version, dataroot=root_path, verbose=True)
    nusc_can_bus = NuScenesCanBus(dataroot=can_bus_root_path) # 实例化 CAN 总线 API
    
    from nuscenes.utils import splits # 导入官方划分规则
    available_vers = ['v1.0-trainval', 'v1.0-test', 'v1.0-mini']
    assert version in available_vers # 确保版本合法
    
    # 根据版本加载对应的场景切分（Train/Val/Test/Mini）
    if version == 'v1.0-trainval':
        train_scenes = splits.train
        val_scenes = splits.val
    elif version == 'v1.0-test':
        train_scenes = splits.test
        val_scenes = []
    elif version == 'v1.0-mini':
        train_scenes = splits.mini_train
        val_scenes = splits.mini_val
    else:
        raise ValueError('unknown version')

    # 【步骤 2】文件校验：确认硬盘上实际存在哪些场景数据
    available_scenes = get_available_scenes(nusc) # 调用下方的检查函数
    available_scene_names = [s['name'] for s in available_scenes] # 提取可用场景名
    
    # 过滤不在硬盘上的场景，并获取其 Token 标识符
    train_scenes = list(filter(lambda x: x in available_scene_names, train_scenes))
    val_scenes = list(filter(lambda x: x in available_scene_names, val_scenes))
    train_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in train_scenes])
    val_scenes = set([available_scenes[available_scene_names.index(s)]['token'] for s in val_scenes])

    test = 'test' in version # 标记是否为测试集（无标注模式）
    if test:
        print('test scene: {}'.format(len(train_scenes)))
    else:
        print('train scene: {}, val scene: {}'.format(len(train_scenes), len(val_scenes)))

    # 【步骤 3】核心填充：调用内部函数循环遍历 sample 抓取数据
    train_nusc_infos, val_nusc_infos = _fill_trainval_infos(
        nusc, nusc_can_bus, train_scenes, val_scenes, test, max_sweeps=max_sweeps)

    metadata = dict(version=version) # 构建元数据字典
    
    # 【步骤 4】持久化：将生成的列表序列化保存为 pkl 文件
    if test:
        print('test sample: {}'.format(len(train_nusc_infos)))
        data = dict(infos=train_nusc_infos, metadata=metadata)
        info_path = osp.join(out_path, '{}_infos_temporal_test.pkl'.format(info_prefix))
        mmcv.dump(data, info_path) # 导出测试集索引
    else:
        print('train sample: {}, val sample: {}'.format(len(train_nusc_infos), len(val_nusc_infos)))
        data = dict(infos=train_nusc_infos, metadata=metadata)
        info_path = osp.join(out_path, '{}_infos_temporal_train.pkl'.format(info_prefix))
        mmcv.dump(data, info_path) # 导出训练集索引
        
        data['infos'] = val_nusc_infos # 替换内容为验证集
        info_val_path = osp.join(out_path, '{}_infos_temporal_val.pkl'.format(info_prefix))
        mmcv.dump(data, info_val_path) # 导出验证集索引


# 【辅助函数】遍历场景并确认文件路径有效性
def get_available_scenes(nusc):
    """从 nuScenes 对象中筛选出文件可用的场景。"""
    available_scenes = []
    print('total scene num: {}'.format(len(nusc.scene)))
    for scene in nusc.scene:
        scene_token = scene['token']
        scene_rec = nusc.get('scene', scene_token) # 获取场景记录
        sample_rec = nusc.get('sample', scene_rec['first_sample_token']) # 获取该场景第一帧
        sd_rec = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP']) # 获取雷达数据记录
        
        has_more_frames = True
        scene_not_exist = False
        while has_more_frames:
            lidar_path, _, _ = nusc.get_sample_data(sd_rec['token']) # 获取文件物理路径
            lidar_path = str(lidar_path)
            if os.getcwd() in lidar_path:
                lidar_path = lidar_path.split(f'{os.getcwd()}/')[-1] # 转换为相对路径
            
            if not mmcv.is_filepath(lidar_path): # 检查文件是否存在于硬盘
                scene_not_exist = True
                break
            else:
                break
        if scene_not_exist:
            continue # 如果文件缺失，跳过该场景
        available_scenes.append(scene)
    print('exist scene num: {}'.format(len(available_scenes)))
    return available_scenes


# 【核心逻辑】从 CAN Bus 接口提取车辆运动数据
def _get_can_bus_info(nusc, nusc_can_bus, sample):
    """获取与 sample 时间戳最接近的车辆姿态、速度、加速度等 18 维信息。"""
    scene_name = nusc.get('scene', sample['scene_token'])['name'] # 获取场景名
    sample_timestamp = sample['timestamp'] # 获取当前样本时间戳
    try:
        pose_list = nusc_can_bus.get_messages(scene_name, 'pose') # 从总线获取位姿报文
    except:
        return np.zeros(18) # 如果数据缺失（如测试集），返回全 0 填充
        
    can_bus = []
    last_pose = pose_list[0]
    # 线性搜索：寻找最后一个时间戳小于等于样本时间戳的位姿记录
    for i, pose in enumerate(pose_list):
        if pose['utime'] > sample_timestamp:
            break
        last_pose = pose
        
    _ = last_pose.pop('utime')  # 剔除冗余时间戳
    pos = last_pose.pop('pos') # 提取 3D 坐标
    rotation = last_pose.pop('orientation') # 提取四元数旋转
    can_bus.extend(pos) # 加入坐标
    can_bus.extend(rotation) # 加入旋转
    for key in last_pose.keys():
        can_bus.extend(pose[key])  # 加入速度、加速度、横摆率等 (共 16 维原始数据)
    can_bus.extend([0., 0.]) # 补齐至 18 维
    return np.array(can_bus)


# 【核心填充函数】时空信息与真值标注的结构化整合
def _fill_trainval_infos(nusc,
                         nusc_can_bus,
                         train_scenes,
                         val_scenes,
                         test=False,
                         max_sweeps=10):
    """循环遍历样本，填充图像、雷达、时序和标注信息。"""
    train_nusc_infos = []
    val_nusc_infos = []
    frame_idx = 0 # 初始化场景内帧序号
    
    for sample in mmcv.track_iter_progress(nusc.sample):
        # 【步骤 5】获取基础雷达数据及外参
        lidar_token = sample['data']['LIDAR_TOP']
        sd_rec = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        cs_record = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token'])
        pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
        lidar_path, boxes, _ = nusc.get_sample_data(lidar_token)

        # 【SurroundOcc 专用】映射占用预测（Occupancy）真值的物理路径
        occ_path = lidar_path
        occ_path = occ_path.replace('nuscenes', 'nuscenes_occ')
        occ_path = occ_path.replace('LIDAR_TOP/', '')

        mmcv.check_file_exist(lidar_path)
        can_bus = _get_can_bus_info(nusc, nusc_can_bus, sample) # 抓取车辆状态向量
        
        # 构建当前帧的基础信息条目
        info = {
            'lidar_path': lidar_path,
            'occ_path': occ_path,
            'token': sample['token'],
            'prev': sample['prev'],    # 指向前一帧关键帧，用于时序对齐
            'next': sample['next'],    # 指向后一帧关键帧
            'can_bus': can_bus,        # 运动补偿数据
            'frame_idx': frame_idx,    # 帧索引（用于判断序列开始）
            'sweeps': [],              # 存储非关键帧 LiDAR 信息
            'cams': dict(),            # 存储 6 路环视相机信息
            'scene_token': sample['scene_token'], 
            'lidar2ego_translation': cs_record['translation'],
            'lidar2ego_rotation': cs_record['rotation'],
            'ego2global_translation': pose_record['translation'],
            'ego2global_rotation': pose_record['rotation'],
            'timestamp': sample['timestamp'],
            'lidar_token': lidar_token,
        }

        # 维护场景内的帧序号计数器
        if sample['next'] == '':
            frame_idx = 0 # 场景结束重置
        else:
            frame_idx += 1 # 场景中递增

        # 转换位姿数据为矩阵格式
        l2e_r = info['lidar2ego_rotation']
        l2e_t = info['lidar2ego_translation']
        e2g_r = info['ego2global_rotation']
        e2g_t = info['ego2global_translation']
        l2e_r_mat = Quaternion(l2e_r).rotation_matrix
        e2g_r_mat = Quaternion(e2g_r).rotation_matrix

        # 【步骤 6】传感器外参计算：将 6 路相机统一投影至 Top LiDAR 坐标系
        camera_types = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
        ]
        for cam in camera_types:
            cam_token = sample['data'][cam]
            cam_path, _, cam_intrinsic = nusc.get_sample_data(cam_token)
            # 计算复杂的坐标变换矩阵（相机->车身->全局->目标车身->目标雷达）
            cam_info = obtain_sensor2top(nusc, cam_token, l2e_t, l2e_r_mat,
                                         e2g_t, e2g_r_mat, cam)
            cam_info.update(cam_intrinsic=cam_intrinsic) # 记录内参
            info['cams'].update({cam: cam_info}) # 存入 Info 字典

        # 【步骤 7】回溯点云扫掠（Sweeps）：获取当前帧之前的非关键帧数据
        sd_rec = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        sweeps = []
        while len(sweeps) < max_sweeps:
            if not sd_rec['prev'] == '':
                # 计算扫掠帧相对于当前帧雷达的相对 RT 变换
                sweep = obtain_sensor2top(nusc, sd_rec['prev'], l2e_t,
                                          l2e_r_mat, e2g_t, e2g_r_mat, 'lidar')
                sweeps.append(sweep)
                sd_rec = nusc.get('sample_data', sd_rec['prev']) # 继续向前搜索
            else:
                break
        info['sweeps'] = sweeps

        # 【步骤 8】标注解析（测试集跳过）：提取 3D 框及类别
        if not test:
            annotations = [
                nusc.get('sample_annotation', token)
                for token in sample['anns']
            ]
            locs = np.array([b.center for b in boxes]).reshape(-1, 3) # 中心点
            dims = np.array([b.wlh for b in boxes]).reshape(-1, 3)   # 尺寸 [w, l, h]
            rots = np.array([b.orientation.yaw_pitch_roll[0]
                             for b in boxes]).reshape(-1, 1)        # 偏航角
            velocity = np.array(
                [nusc.box_velocity(token)[:2] for token in sample['anns']]) # 2D 速度
            # 记录有效标注位：必须包含至少一个雷达或雷达点
            valid_flag = np.array(
                [(anno['num_lidar_pts'] + anno['num_radar_pts']) > 0
                 for anno in annotations],
                dtype=bool).reshape(-1)
            
            # 速度坐标变换：将速度从全局坐标系转到雷达本地坐标系
            for i in range(len(boxes)):
                velo = np.array([*velocity[i], 0.0])
                # 级联逆旋转矩阵实现转换
                velo = velo @ np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(
                    l2e_r_mat).T
                velocity[i] = velo[:2]

            # 类别名称重映射：转换为训练时使用的短别名
            names = [b.name for b in boxes]
            for i in range(len(names)):
                if names[i] in NuScenesDataset.NameMapping:
                    names[i] = NuScenesDataset.NameMapping[names[i]]
            names = np.array(names)
            
            # 【重要】构建最终真值框：[x, y, z, w, l, h, rot_second]
            # 这里对角度进行了处理：-rots - pi/2 以适配 SECOND 坐标系
            gt_boxes = np.concatenate([locs, dims, -rots - np.pi / 2], axis=1)
            assert len(gt_boxes) == len(annotations)
            
            info['gt_boxes'] = gt_boxes
            info['gt_names'] = names
            info['gt_velocity'] = velocity.reshape(-1, 2)
            info['num_lidar_pts'] = np.array([a['num_lidar_pts'] for a in annotations])
            info['num_radar_pts'] = np.array([a['num_radar_pts'] for a in annotations])
            info['valid_flag'] = valid_flag

        # 【步骤 9】归档：根据场景 Token 判断属于 Train 还是 Val
        if sample['scene_token'] in train_scenes:
            train_nusc_infos.append(info)
        else:
            val_nusc_infos.append(info)

    return train_nusc_infos, val_nusc_infos


# 【数学工具】计算跨传感器到顶置雷达的相对位姿矩阵
def obtain_sensor2top(nusc,
                      sensor_token,
                      l2e_t,
                      l2e_r_mat,
                      e2g_t,
                      e2g_r_mat,
                      sensor_type='lidar'):
    """通过级联坐标变换，计算传感器在目标坐标系下的位姿。"""
    sd_rec = nusc.get('sample_data', sensor_token) # 获取传感器采样数据
    cs_record = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token']) # 获取传感器外参
    pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token']) # 获取当时的车身位姿
    data_path = str(nusc.get_sample_data_path(sd_rec['token'])) # 获取原始数据路径
    
    if os.getcwd() in data_path:
        data_path = data_path.split(f'{os.getcwd()}/')[-1] # 转相对路径
        
    sweep = {
        'data_path': data_path,
        'type': sensor_type,
        'sample_data_token': sd_rec['token'],
        'sensor2ego_translation': cs_record['translation'], # S -> E 变换
        'sensor2ego_rotation': cs_record['rotation'],
        'ego2global_translation': pose_record['translation'], # E -> G 变换
        'ego2global_rotation': pose_record['rotation'],
        'timestamp': sd_rec['timestamp']
    }

    l2e_r_s = sweep['sensor2ego_rotation']
    l2e_t_s = sweep['sensor2ego_translation']
    e2g_r_s = sweep['ego2global_rotation']
    e2g_t_s = sweep['ego2global_translation']

    # 【步骤 10】矩阵级联计算
    # 将四元数旋转转换为旋转矩阵
    l2e_r_s_mat = Quaternion(l2e_r_s).rotation_matrix
    e2g_r_s_mat = Quaternion(e2g_r_s).rotation_matrix
    
    # 计算总旋转 R：(S_外参.T @ S_位姿.T) @ (inv(目标位姿) @ inv(目标外参))
    R = (l2e_r_s_mat.T @ e2g_r_s_mat.T) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    # 计算总平移 T
    T = (l2e_t_s @ e2g_r_s_mat.T + e2g_t_s) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T -= e2g_t @ (np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
                  ) + l2e_t @ np.linalg.inv(l2e_r_mat).T
    
    sweep['sensor2lidar_rotation'] = R.T # 保存旋转矩阵（用于计算：p_new = p_old @ R.T + T）
    sweep['sensor2lidar_translation'] = T # 保存平移向量
    return sweep


# 【步骤 11】2D 导出模块：将 3D 标注投影到 2D 图像平面并导出 COCO 格式
def export_2d_annotation(root_path, info_path, version, mono3d=True):
    """从 info 文件和原始数据中导出 2D 标注数据。"""
    camera_types = [
        'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
    ]
    nusc_infos = mmcv.load(info_path)['infos'] # 加载刚生成的 pkl
    nusc = NuScenes(version=version, dataroot=root_path, verbose=True)
    
    # 建立类别 ID 映射
    cat2Ids = [
        dict(id=nus_categories.index(cat_name), name=cat_name)
        for cat_name in nus_categories
    ]
    coco_ann_id = 0
    coco_2d_dict = dict(annotations=[], images=[], categories=cat2Ids) # 初始化 COCO 字典
    
    # 遍历每个 Info 条目
    for info in mmcv.track_iter_progress(nusc_infos):
        for cam in camera_types:
            cam_info = info['cams'][cam]
            # 将 3D 框投影为 2D 框
            coco_infos = get_2d_boxes(
                nusc,
                cam_info['sample_data_token'],
                visibilities=['', '1', '2', '3', '4'], # 过滤可见性等级
                mono3d=mono3d)
            
            # 读取图片宽高
            (height, width, _) = mmcv.imread(cam_info['data_path']).shape
            # 记录图像元数据
            coco_2d_dict['images'].append(
                dict(
                    file_name=cam_info['data_path'].split('data/nuscenes/')[-1],
                    id=cam_info['sample_data_token'],
                    token=info['token'],
                    cam2ego_rotation=cam_info['sensor2ego_rotation'],
                    cam2ego_translation=cam_info['sensor2ego_translation'],
                    ego2global_rotation=info['ego2global_rotation'],
                    ego2global_translation=info['ego2global_translation'],
                    cam_intrinsic=cam_info['cam_intrinsic'],
                    width=width,
                    height=height))
            
            # 将投影后的标注加入列表
            for coco_info in coco_infos:
                if coco_info is None:
                    continue
                coco_info['segmentation'] = [] # COCO 格式占位
                coco_info['id'] = coco_ann_id
                coco_2d_dict['annotations'].append(coco_info)
                coco_ann_id += 1
                
    # 导出 JSON 文件
    json_prefix = f'{info_path[:-4]}_mono3d' if mono3d else f'{info_path[:-4]}'
    mmcv.dump(coco_2d_dict, f'{json_prefix}.coco.json')


# 【辅助函数】核心投影逻辑：3D 框 -> 相机外参 -> 相机内参 -> 2D 像素
def get_2d_boxes(nusc,
                 sample_data_token: str,
                 visibilities: List[str],
                 mono3d=True):
    """获取指定相机关键帧的 2D 标注记录。"""
    sd_rec = nusc.get('sample_data', sample_data_token)
    assert sd_rec['sensor_modality'] == 'camera' # 确保是相机
    
    if not sd_rec['is_key_frame']:
        raise ValueError('仅支持关键帧投影。')

    s_rec = nusc.get('sample', sd_rec['sample_token'])
    cs_rec = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token']) # 相机内参
    pose_rec = nusc.get('ego_pose', sd_rec['ego_pose_token']) # 车身位姿
    camera_intrinsic = np.array(cs_rec['camera_intrinsic'])

    # 过滤可见性符合要求的标注
    ann_recs = [nusc.get('sample_annotation', token) for token in s_rec['anns']]
    ann_recs = [ann_rec for ann_rec in ann_recs if (ann_rec['visibility_token'] in visibilities)]

    repro_recs = []
    for ann_rec in ann_recs:
        ann_rec['sample_annotation_token'] = ann_rec['token']
        ann_rec['sample_data_token'] = sample_data_token

        # 获取全局坐标系下的 3D Box
        box_obj = nusc.get_box(ann_rec['token'])

        # 变换到车身坐标系
        box_obj.translate(-np.array(pose_rec['translation']))
        box_obj.rotate(Quaternion(pose_rec['rotation']).inverse)

        # 变换到相机坐标系
        box_obj.translate(-np.array(cs_rec['translation']))
        box_obj.rotate(Quaternion(cs_rec['rotation']).inverse)

        # 裁剪掉相机背后的点
        corners_3d = box_obj.corners()
        in_front = np.argwhere(corners_3d[2, :] > 0).flatten()
        corners_3d = corners_3d[:, in_front]

        # 利用相机内参进行 2D 投影
        corner_coords = view_points(corners_3d, camera_intrinsic, True).T[:, :2].tolist()

        # 计算 2D 凸包并与图像边界求交集
        final_coords = post_process_coords(corner_coords)

        if final_coords is None:
            continue
        min_x, min_y, max_x, max_y = final_coords

        # 生成 2D 字典记录
        repro_rec = generate_record(ann_rec, min_x, min_y, max_x, max_y,
                                    sample_data_token, sd_rec['filename'])

        # 如果开启了单目 3D 模式，附加相机坐标系下的 3D 参数
        if mono3d and (repro_rec is not None):
            loc = box_obj.center.tolist()
            dim = box_obj.wlh
            dim[[0, 1, 2]] = dim[[1, 2, 0]]  # 转换 [w, l, h] -> [l, h, w]
            dim = dim.tolist()
            rot = box_obj.orientation.yaw_pitch_roll[0]
            rot = [-rot] # 角度转换

            # 计算相机坐标系下的速度
            global_velo2d = nusc.box_velocity(box_obj.token)[:2]
            global_velo3d = np.array([*global_velo2d, 0.0])
            e2g_r_mat = Quaternion(pose_rec['rotation']).rotation_matrix
            c2e_r_mat = Quaternion(cs_rec['rotation']).rotation_matrix
            cam_velo3d = global_velo3d @ np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(c2e_r_mat).T
            velo = cam_velo3d[0::2].tolist()

            repro_rec['bbox_cam3d'] = loc + dim + rot
            repro_rec['velo_cam3d'] = velo

            # 记录 2D 中心及深度
            center3d = np.array(loc).reshape([1, 3])
            center2d = points_cam2img(center3d, camera_intrinsic, with_depth=True)
            repro_rec['center2d'] = center2d.squeeze().tolist()
            if repro_rec['center2d'][2] <= 0: continue

            # 抓取属性 ID
            ann_token = nusc.get('sample_annotation', box_obj.token)['attribute_tokens']
            attr_name = 'None' if len(ann_token) == 0 else nusc.get('attribute', ann_token[0])['name']
            repro_rec['attribute_name'] = attr_name
            repro_rec['attribute_id'] = nus_attributes.index(attr_name)

        repro_recs.append(repro_rec)
    return repro_recs


# 【后处理工具】将投影后的 2D 多边形裁剪并提取最小外接矩形
def post_process_coords(
    corner_coords: List, imsize: Tuple[int, int] = (1600, 900)
) -> Union[Tuple[float, float, float, float], None]:
    """计算再投影框与图像画布的交集。"""
    polygon_from_2d_box = MultiPoint(corner_coords).convex_hull # 构造 2D 点的凸包
    img_canvas = box(0, 0, imsize[0], imsize[1]) # 构造图像画布矩形

    if polygon_from_2d_box.intersects(img_canvas):
        img_intersection = polygon_from_2d_box.intersection(img_canvas) # 求交集
        intersection_coords = np.array([coord for coord in img_intersection.exterior.coords])
        # 计算交集区域的最小外接矩形 (2D BBox)
        min_x, min_y = min(intersection_coords[:, 0]), min(intersection_coords[:, 1])
        max_x, max_y = max(intersection_coords[:, 0]), max(intersection_coords[:, 1])
        return min_x, min_y, max_x, max_y
    else:
        return None


# 【记录生成器】构造符合标准字典格式的 2D 标注
def generate_record(ann_rec: dict, x1: float, y1: float, x2: float, y2: float,
                    sample_data_token: str, filename: str) -> OrderedDict:
    """封装 2D 标注记录。"""
    repro_rec = OrderedDict()
    repro_rec['sample_data_token'] = sample_data_token
    coco_rec = dict()

    # 关键字段复制
    relevant_keys = ['attribute_tokens', 'category_name', 'instance_token', 'next',
                     'num_lidar_pts', 'num_radar_pts', 'prev', 'sample_annotation_token',
                     'sample_data_token', 'visibility_token']
    for key, value in ann_rec.items():
        if key in relevant_keys: repro_rec[key] = value

    # 填充坐标与文件名
    repro_rec['bbox_corners'] = [x1, y1, x2, y2]
    repro_rec['filename'] = filename
    coco_rec['file_name'] = filename
    coco_rec['image_id'] = sample_data_token
    coco_rec['area'] = (y2 - y1) * (x2 - x1)

    # 映射类别
    if repro_rec['category_name'] not in NuScenesDataset.NameMapping: return None
    cat_name = NuScenesDataset.NameMapping[repro_rec['category_name']]
    coco_rec['category_name'] = cat_name
    coco_rec['category_id'] = nus_categories.index(cat_name)
    coco_rec['bbox'] = [x1, y1, x2 - x1, y2 - y1] # [x_min, y_min, w, h]
    coco_rec['iscrowd'] = 0

    return coco_rec