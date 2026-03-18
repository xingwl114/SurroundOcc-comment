import os
import sys
import pdb
import time
import yaml
import torch
import chamfer
import mmcv
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils import splits
from tqdm import tqdm
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion
from mmdet3d.core.bbox import box_np_ops
from mmcv.ops.points_in_boxes import (points_in_boxes_all, points_in_boxes_cpu,
                                      points_in_boxes_part)
from scipy.spatial.transform import Rotation

import open3d
import open3d as o3d
from copy import deepcopy

# 【基础工具】执行泊松重建算法
def run_poisson(pcd, depth, n_threads, min_density=None):
    # 调用 Open3D 算子，根据点云及其法向量生成 3D 表面网格
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, n_threads=8
    )

    # 后处理：根据采样密度移除孤立的、低质量的噪声点
    if min_density:
        vertices_to_remove = densities < np.quantile(densities, min_density)
        mesh.remove_vertices_by_mask(vertices_to_remove)
    # 重新计算顶点的法向量以优化渲染
    mesh.compute_vertex_normals()

    return mesh, densities

# 【基础工具】从点云缓冲区构建网格
def create_mesh_from_map(buffer, depth, n_threads, min_density=None, point_cloud_original= None):

    if point_cloud_original is None:
        # 如果未直接提供点云，则从缓冲区合并点云
        pcd = buffer_to_pointcloud(buffer)
    else:
        pcd = point_cloud_original

    return run_poisson(pcd, depth, n_threads, min_density)

# 【基础工具】将多帧点云合并为单一 PointCloud 对象
def buffer_to_pointcloud(buffer, compute_normals=False):
    pcd = o3d.geometry.PointCloud()
    for cloud in buffer:
        pcd += cloud # 累加点云
    if compute_normals:
        pcd.estimate_normals() # 计算法向量（泊松重建的必要前提）

    return pcd

# 【基础工具】点云预处理：估计法向量
def preprocess_cloud(
    pcd,
    max_nn=20,
    normals=None,
):

    cloud = deepcopy(pcd)
    if normals:
        # 使用最近邻搜索参数
        params = o3d.geometry.KDTreeSearchParamKNN(max_nn)
        cloud.estimate_normals(params) # 估计法向量
        cloud.orient_normals_towards_camera_location() # 统向：法向量朝向相机位置

    return cloud

# 【基础工具】预处理接口
def preprocess(pcd, config):
    return preprocess_cloud(
        pcd,
        config['max_nn'],
        normals=True
    )

# 【基础工具】最近邻匹配（纯 CPU 实现）
def nn_correspondance(verts1, verts2):
    """ 为 verts2 中的每个顶点寻找 verts1 中最近的顶点索引及距离 """
    import open3d as o3d

    indices = []
    distances = []
    if len(verts1) == 0 or len(verts2) == 0:
        return indices, distances

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts1)
    kdtree = o3d.geometry.KDTreeFlann(pcd) # 构建 KD 树加速搜索
    for vert in verts2:
        _, inds, dist = kdtree.search_knn_vector_3d(vert, 1)
        indices.append(inds[0]) # 记录最近点索引
        distances.append(np.sqrt(dist[0])) # 记录距离

    return indices, distances

# 【核心几何逻辑】坐标变换：激光雷达 -> 世界坐标系 -> 目标激光雷达
def lidar_to_world_to_lidar(pc,lidar_calibrated_sensor,lidar_ego_pose,
    cam_calibrated_sensor,
    cam_ego_pose):
    # 将 numpy 点云包装成 NuScenes 类
    pc = LidarPointCloud(pc.T)
    # 1. 旋转平移：从 LiDAR 坐标系转到车身坐标系
    pc.rotate(Quaternion(lidar_calibrated_sensor['rotation']).rotation_matrix)
    pc.translate(np.array(lidar_calibrated_sensor['translation']))

    # 2. 旋转平移：从车身坐标系转到世界全局坐标系
    pc.rotate(Quaternion(lidar_ego_pose['rotation']).rotation_matrix)
    pc.translate(np.array(lidar_ego_pose['translation']))

    # 3. 逆向平移旋转：从世界全局坐标系转到目标时刻的车身坐标系
    pc.translate(-np.array(cam_ego_pose['translation']))
    pc.rotate(Quaternion(cam_ego_pose['rotation']).rotation_matrix.T)

    # 4. 逆向平移旋转：从目标车身坐标系转到目标时刻的传感器坐标系
    pc.translate(-np.array(cam_calibrated_sensor['translation']))
    pc.rotate(Quaternion(cam_calibrated_sensor['rotation']).rotation_matrix.T)

    return pc

# 【主处理逻辑】
def main(nusc, val_list, indice, nuscenesyaml, args, config):

    # 配置参数解析
    save_path = args.save_path
    data_root = args.dataroot
    learning_map = nuscenesyaml['learning_map']
    voxel_size = config['voxel_size']
    pc_range = config['pc_range']
    occ_size = config['occ_size']

    my_scene = nusc.scene[indice] # 获取当前处理的场景
    sensor = 'LIDAR_TOP'

    # 数据集切分逻辑判断
    if args.split == 'train':
        if my_scene['token'] in val_list:
            return
    elif args.split == 'val':
        if my_scene['token'] not in val_list:
            return
    elif args.split == 'all':
        pass
    else:
        raise NotImplementedError

    # 【步骤 1】初始化序列。记录第一帧的位姿作为该序列的“锚点坐标系”
    first_sample_token = my_scene['first_sample_token']
    my_sample = nusc.get('sample', first_sample_token)
    lidar_data = nusc.get('sample_data', my_sample['data'][sensor])
    lidar_ego_pose0 = nusc.get('ego_pose', lidar_data['ego_pose_token'])
    lidar_calibrated_sensor0 = nusc.get('calibrated_sensor', lidar_data['calibrated_sensor_token'])

    dict_list = []

    # 【步骤 2】时序遍历：收集整个场景序列中的所有点云和标注信息
    while True:
        # 获取当前时刻的 LiDAR 路径及 3D 标注框
        lidar_path, boxes, _ = nusc.get_sample_data(lidar_data['token'])
        boxes_token = [box.token for box in boxes]
        # 获取框内物体的 ID 和类别
        object_tokens = [nusc.get('sample_annotation', box_token)['instance_token'] for box_token in boxes_token]
        object_category = [nusc.get('sample_annotation', box_token)['category_name'] for box_token in boxes_token]

        # 语义标签映射：将字符串类别转换为模型训练所需的整数 ID
        converted_object_category = []
        for category in object_category:
            for (j, label) in enumerate(nuscenesyaml['labels']):
                if category == nuscenesyaml['labels'][label]:
                    converted_object_category.append(np.vectorize(learning_map.__getitem__)(label).item())

        # 提取 BBox 属性并进行几何微调
        locs = np.array([b.center for b in boxes]).reshape(-1, 3) # 中心点
        dims = np.array([b.wlh for b in boxes]).reshape(-1, 3) # 宽长高
        rots = np.array([b.orientation.yaw_pitch_roll[0]
                         for b in boxes]).reshape(-1, 1) # 航向角
        gt_bbox_3d = np.concatenate([locs, dims, rots], axis=1).astype(np.float32)
        gt_bbox_3d[:, 6] += np.pi / 2. # 旋转修正
        gt_bbox_3d[:, 2] -= dims[:, 2] / 2. # 高度修正
        gt_bbox_3d[:, 2] = gt_bbox_3d[:, 2] - 0.1  # 略微下移防止浮空
        gt_bbox_3d[:, 3:6] = gt_bbox_3d[:, 3:6] * 1.1 # 放大框以确保包含物体所有点

        # 读取原始 LiDAR 点云文件
        pc_file_name = lidar_data['filename'] 
        pc0 = np.fromfile(os.path.join(data_root, pc_file_name),
                          dtype=np.float32,
                          count=-1).reshape(-1, 5)[..., :4] # 读取 [x, y, z, r]

        # 语义加载：如果是关键帧，加载官方的点云语义分割标签 (Lidarseg)
        if lidar_data['is_key_frame']: 
            lidar_sd_token = lidar_data['token']
            lidarseg_labels_filename = os.path.join(nusc.dataroot,
                                                    nusc.get('lidarseg', lidar_sd_token)['filename'])
            points_label = np.fromfile(lidarseg_labels_filename, dtype=np.uint8).reshape([-1, 1])
            points_label = np.vectorize(learning_map.__getitem__)(points_label) # 标签重映射
            pc_with_semantic = np.concatenate([pc0[:, :3], points_label], axis=1) # [x, y, z, label]

        # 【动静分离】识别哪些点落在标注框（动态物体）内
        points_in_boxes = points_in_boxes_cpu(torch.from_numpy(pc0[:, :3][np.newaxis, :, :]),
                                              torch.from_numpy(gt_bbox_3d[np.newaxis, :]))
        object_points_list = []
        j = 0
        while j < points_in_boxes.shape[-1]:
            object_points_mask = points_in_boxes[0][:,j].bool()
            object_points = pc0[object_points_mask] # 抠出物体点
            object_points_list.append(object_points)
            j = j + 1

        # 提取静态背景点掩码：非物体点即为背景
        moving_mask = torch.ones_like(points_in_boxes)
        points_in_boxes = torch.sum(points_in_boxes * moving_mask, dim=-1).bool()
        points_mask = ~(points_in_boxes[0])

        # 过滤自身点：移除采集车车身周围的点（噪声）
        range_val = config['self_range']
        oneself_mask = torch.from_numpy((np.abs(pc0[:, 0]) > range_val[0]) |
                                        (np.abs(pc0[:, 1]) > range_val[1]) |
                                        (np.abs(pc0[:, 2]) > range_val[2]))

        # 获取最终静态场景片段
        points_mask = points_mask & oneself_mask
        pc = pc0[points_mask]

        # 将当前时刻的点云坐标统一变换到序列第一帧坐标系下（缝合的基础）
        lidar_ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
        lidar_calibrated_sensor = nusc.get('calibrated_sensor', lidar_data['calibrated_sensor_token'])
        lidar_pc = lidar_to_world_to_lidar(pc.copy(), lidar_calibrated_sensor.copy(), lidar_ego_pose.copy(),
                                           lidar_calibrated_sensor0,
                                           lidar_ego_pose0)
        
        # 将当前帧信息存入字典
        dict_data = {"object_tokens": object_tokens,
                "object_points_list": object_points_list,
                "lidar_pc": lidar_pc.points,
                "lidar_ego_pose": lidar_ego_pose,
                "lidar_calibrated_sensor": lidar_calibrated_sensor,
                "lidar_token": lidar_data['token'],
                "is_key_frame": lidar_data['is_key_frame'],
                "gt_bbox_3d": gt_bbox_3d,
                "converted_object_category": converted_object_category,
                "pc_file_name": pc_file_name.split('/')[-1]}
        
        # 记录关键帧的语义点云
        if lidar_data['is_key_frame']:
            pc_with_semantic = pc_with_semantic[points_mask]
            lidar_pc_with_semantic = lidar_to_world_to_lidar(pc_with_semantic.copy(),
                                                             lidar_calibrated_sensor.copy(),
                                                             lidar_ego_pose.copy(),
                                                             lidar_calibrated_sensor0,
                                                             lidar_ego_pose0)
            dict_data["lidar_pc_with_semantic"] = lidar_pc_with_semantic.points

        dict_list.append(dict_data)
        
        # 跳转下一帧
        next_token = lidar_data['next']
        if next_token != '':
            lidar_data = nusc.get('sample_data', next_token)
        else:
            break

    # 【步骤 3】场景聚合。缝合所有非动态点的背景点云（多帧叠加获得稠密背景）
    lidar_pc_list = [d['lidar_pc'] for d in dict_list]
    lidar_pc = np.concatenate(lidar_pc_list, axis=1).T

    # 缝合所有关键帧的语义点云
    lidar_pc_with_semantic_list = []
    for d in dict_list:
        if d['is_key_frame']:
            lidar_pc_with_semantic_list.append(d['lidar_pc_with_semantic'])
    lidar_pc_with_semantic = np.concatenate(lidar_pc_with_semantic_list, axis=1).T

    # 【步骤 4】物体建模。针对每个实例 ID，汇集其在整个序列中出现的全部点，构造稠密物体模型
    object_token_zoo = []
    object_semantic = []
    for d in dict_list:
        for i,object_token in enumerate(d['object_tokens']):
            if object_token not in object_token_zoo:
                if (d['object_points_list'][i].shape[0] > 0):
                    object_token_zoo.append(object_token)
                    object_semantic.append(d['converted_object_category'][i])
                else:
                    continue

    object_points_dict = {}

    for query_object_token in object_token_zoo:
        object_points_dict[query_object_token] = []
        for d in dict_list:
            for i, object_token in enumerate(d['object_tokens']):
                if query_object_token == object_token:
                    object_points = d['object_points_list'][i]
                    if object_points.shape[0] > 0:
                        # 转回局部坐标系：中心点归零并逆旋转
                        object_points = object_points[:,:3] - d['gt_bbox_3d'][i][:3]
                        rots_val = d['gt_bbox_3d'][i][6]
                        Rot_obj = Rotation.from_euler('z', -rots_val, degrees=False)
                        rotated_object_points = Rot_obj.apply(object_points)
                        object_points_dict[query_object_token].append(rotated_object_points)
        
        # 合并同一物体在各帧的点：形成“高清模型”
        object_points_dict[query_object_token] = np.concatenate(object_points_dict[query_object_token],
                                                                axis=0)

    object_points_vertice = []
    for key in object_points_dict.keys():
        point_cloud_obj = object_points_dict[key]
        object_points_vertice.append(point_cloud_obj[:,:3])


    # 【步骤 5】逐关键帧渲染。对每个关键帧，重组背景和当前的物体，生成该时刻的占用真值
    i = 0
    while int(i) < 10000:
        if i >= len(dict_list):
            print('finish scene!')
            return
        dict_i = dict_list[i]
        is_key_frame = dict_i['is_key_frame']
        if not is_key_frame: 
            i = i + 1
            continue

        # 5.1 坐标对齐：将聚合的超大规模背景转回当前时刻的 LiDAR 坐标系
        lidar_calibrated_sensor_i = dict_i['lidar_calibrated_sensor']
        lidar_ego_pose_i = dict_i['lidar_ego_pose']
        lidar_pc_target = lidar_to_world_to_lidar(lidar_pc.copy(),
                                             lidar_calibrated_sensor0.copy(),
                                             lidar_ego_pose0.copy(),
                                             lidar_calibrated_sensor_i,
                                             lidar_ego_pose_i)
        lidar_pc_target_semantic = lidar_to_world_to_lidar(lidar_pc_with_semantic.copy(),
                                                      lidar_calibrated_sensor0.copy(),
                                                      lidar_ego_pose0.copy(),
                                                      lidar_calibrated_sensor_i,
                                                      lidar_ego_pose_i)
        point_cloud_target = lidar_pc_target.points.T[:,:3]
        point_cloud_with_semantic_target = lidar_pc_target_semantic.points.T

        # 加载当前帧的标注框信息
        lidar_path, boxes, _ = nusc.get_sample_data(dict_i['lidar_token'])
        locs_i = np.array([b.center for b in boxes]).reshape(-1, 3)
        dims_i = np.array([b.wlh for b in boxes]).reshape(-1, 3)
        rots_i = np.array([b.orientation.yaw_pitch_roll[0]
                         for b in boxes]).reshape(-1, 1)
        gt_bbox_3d_i = np.concatenate([locs_i, dims_i, rots_i], axis=1).astype(np.float32)
        gt_bbox_3d_i[:, 6] += np.pi / 2.
        gt_bbox_3d_i[:, 2] -= dims_i[:, 2] / 2.
        gt_bbox_3d_i[:, 2] = gt_bbox_3d_i[:, 2] - 0.1
        gt_bbox_3d_i[:, 3:6] = gt_bbox_3d_i[:, 3:6] * 1.1 # 略微膨胀以增强覆盖
        rots_final = gt_bbox_3d_i[:,6:7]
        locs_final = gt_bbox_3d_i[:,0:3]

        # 5.2 物体拼装：根据当前框的位置，将之前构建的“高清模型”放回场景中
        object_points_list_i = []
        object_semantic_list_i = []
        for j, object_token in enumerate(dict_i['object_tokens']):
            for k, object_token_in_zoo in enumerate(object_token_zoo):
                if object_token==object_token_in_zoo:
                    points_obj = object_points_vertice[k]
                    Rot_final = Rotation.from_euler('z', rots_final[j], degrees=False)
                    rotated_object_points_i = Rot_final.apply(points_obj)
                    points_final = rotated_object_points_i + locs_final[j] # 移动到当前 BBox 位置
                    if points_final.shape[0] >= 5:
                        # 二次裁剪：确保模型点严格在当前 BBox 内部
                        points_in_boxes_mask = points_in_boxes_cpu(torch.from_numpy(points_final[:, :3][np.newaxis, :, :]),
                                                              torch.from_numpy(gt_bbox_3d_i[j:j+1][np.newaxis, :]))
                        points_final = points_final[points_in_boxes_mask[0,:,0].bool()]

                    object_points_list_i.append(points_final)
                    # 同时记录对应的语义标签
                    semantics_val = np.ones_like(points_final[:,0:1]) * object_semantic[k]
                    object_semantic_list_i.append(np.concatenate([points_final[:, :3], semantics_val], axis=1))

        # 合并背景点与物体模型点：形成该关键帧的完整稠密场景点云
        try:
            temp_pts = np.concatenate(object_points_list_i)
            scene_points_raw = np.concatenate([point_cloud_target, temp_pts])
        except:
            scene_points_raw = point_cloud_target
        try:
            temp_sem = np.concatenate(object_semantic_list_i)
            scene_semantic_points_raw = np.concatenate([point_cloud_with_semantic_target, temp_sem])
        except:
            scene_semantic_points_raw = point_cloud_with_semantic_target

        # 空间范围过滤：仅保留感知范围内的点
        spatial_mask = (np.abs(scene_points_raw[:, 0]) < 50.0) & (np.abs(scene_points_raw[:, 1]) < 50.0) \
               & (scene_points_raw[:, 2] > -5.0) & (scene_points_raw[:, 2] < 3.0)
        scene_points_raw = scene_points_raw[spatial_mask]

        # 【步骤 6】泊松重建。将该时刻的稠密点云转化为连续的表面网格，实现几何补全
        point_cloud_poisson = o3d.geometry.PointCloud()
        with_normal_pts = o3d.geometry.PointCloud()
        point_cloud_poisson.points = o3d.utility.Vector3dVector(scene_points_raw[:, :3])
        # 预处理：估计法向量
        with_normal_obj = preprocess(point_cloud_poisson, config)
        with_normal_pts.points = with_normal_obj.points
        with_normal_pts.normals = with_normal_obj.normals
        # 调用核心泊松重建算法生成 Mesh
        mesh_final, _ = create_mesh_from_map(None, config['depth'], config['n_threads'],
                                       config['min_density'], with_normal_pts)
        # 提取网格顶点作为稠密点云
        scene_points_recon = np.asarray(mesh_final.vertices, dtype=float)

        # 再次执行范围过滤
        spatial_mask_recon = (np.abs(scene_points_recon[:, 0]) < 50.0) & (np.abs(scene_points_recon[:, 1]) < 50.0) \
               & (scene_points_recon[:, 2] > -5.0) & (scene_points_recon[:, 2] < 3.0)
        scene_points_recon = scene_points_recon[spatial_mask_recon]

        # 【步骤 7】几何体素化。将连续的表面网格点量化为离散的体素网格
        pcd_voxel = scene_points_recon.copy()
        # 归一化并计算网格索引
        pcd_voxel[:, 0] = (pcd_voxel[:, 0] - pc_range[0]) / voxel_size
        pcd_voxel[:, 1] = (pcd_voxel[:, 1] - pc_range[1]) / voxel_size
        pcd_voxel[:, 2] = (pcd_voxel[:, 2] - pc_range[2]) / voxel_size
        pcd_voxel = np.floor(pcd_voxel).astype(int)
        # 初始化 3D 占用矩阵并填 1
        voxel_grid = np.zeros(occ_size)
        voxel_grid[pcd_voxel[:, 0], pcd_voxel[:, 1], pcd_voxel[:, 2]] = 1

        # 反算体素中心的世界坐标，准备进行语义投影
        gt_grid = voxel_grid
        x_lin = np.linspace(0, gt_grid.shape[0] - 1, gt_grid.shape[0])
        y_lin = np.linspace(0, gt_grid.shape[1] - 1, gt_grid.shape[1])
        z_lin = np.linspace(0, gt_grid.shape[2] - 1, gt_grid.shape[2])
        X_grid, Y_grid, Z_grid = np.meshgrid(x_lin, y_lin, z_lin, indexing='ij')
        vv_stack = np.stack([X_grid, Y_grid, Z_grid], axis=-1)
        fov_voxels_pos = vv_stack[gt_grid > 0] # 提取所有被占用的格点位置
        fov_voxels_pos[:, :3] = (fov_voxels_pos[:, :3] + 0.5) * voxel_size
        fov_voxels_pos[:, 0] += pc_range[0]
        fov_voxels_pos[:, 1] += pc_range[1]
        fov_voxels_pos[:, 2] += pc_range[2]

        # 准备带语义的原始点云
        semantic_mask = (np.abs(scene_semantic_points_raw[:, 0]) < 50.0) & (np.abs(scene_semantic_points_raw[:, 1]) < 50.0) \
               & (scene_semantic_points_raw[:, 2] > -5.0) & (scene_semantic_points_raw[:, 2] < 3.0)
        scene_semantic_points_raw = scene_semantic_points_raw[semantic_mask]

        # 【步骤 8】语义映射。使用 Chamfer Distance (最近邻) 将原始稀疏标签传播给重建的稠密体素
        dense_voxels_pts = fov_voxels_pos
        sparse_voxels_sem = scene_semantic_points_raw

        x_tensor = torch.from_numpy(dense_voxels_pts).cuda().unsqueeze(0).float()
        y_tensor = torch.from_numpy(sparse_voxels_sem[:,:3]).cuda().unsqueeze(0).float()
        # 计算最近邻索引
        _, _, idx_nn, _ = chamfer.forward(x_tensor, y_tensor)
        indices_sem = idx_nn[0].cpu().numpy()

        # 根据索引拷贝标签
        dense_semantic_labels = sparse_voxels_sem[:, 3][np.array(indices_sem)]
        # 合并坐标与语义：[x, y, z, label]
        dense_voxels_with_sem = np.concatenate([fov_voxels_pos, dense_semantic_labels[:, np.newaxis]], axis=1)

        # 最终映射回体素整数坐标系以便存储
        pcd_final = dense_voxels_with_sem
        pcd_final[:, 0] = (pcd_final[:, 0] - pc_range[0]) / voxel_size
        pcd_final[:, 1] = (pcd_final[:, 1] - pc_range[1]) / voxel_size
        pcd_final[:, 2] = (pcd_final[:, 2] - pc_range[2]) / voxel_size
        dense_voxels_result = np.floor(pcd_final).astype(int)

        # 【步骤 9】持久化。将结果保存为 .npy 文件，用于模型训练时的真值监督
        save_dirs = os.path.join(save_path, 'dense_voxels_with_semantic/')
        if not os.path.exists(save_dirs):
            os.makedirs(save_dirs)
        np.save(os.path.join(save_dirs, dict_i['pc_file_name'] + '.npy'), dense_voxels_result)

        i = i + 1
        continue

# 辅助函数：保存 PLY 点云文件用于可视化调试
def save_ply(points, name):
    point_cloud_ply = o3d.geometry.PointCloud()
    point_cloud_ply.points = o3d.utility.Vector3dVector(points[:,:3])
    o3d.io.write_point_cloud("{}.ply".format(name), point_cloud_ply)

# 【程序入口】
if __name__ == '__main__':
    from argparse import ArgumentParser
    parse = ArgumentParser()

    # 命令行参数解析
    parse.add_argument('--dataset', type=str, default='nuscenes')
    parse.add_argument('--config_path', type=str, default='config.yaml')
    parse.add_argument('--split', type=str, default='train')
    parse.add_argument('--save_path', type=str, default='./data/GT_occupancy/')
    parse.add_argument('--start', type=int, default=0)
    parse.add_argument('--end', type=int, default=850)
    parse.add_argument('--dataroot', type=str, default='./data/nuScenes/')
    parse.add_argument('--nusc_val_list', type=str, default='./nuscenes_val_list.txt')
    parse.add_argument('--label_mapping', type=str, default='nuscelabel_mappingnes.yaml')
    args_parse = parse.parse_args()


    if args_parse.dataset=='nuscenes':
        # 加载验证集名单
        val_list_data = []
        with open(args_parse.nusc_val_list, 'r') as file_val:
            for item_val in file_val:
                val_list_data.append(item_val[:-1])
        file_val.close()

        # 实例化 NuScenes 工具类
        nusc_obj = NuScenes(version='v1.0-trainval',
                        dataroot=args_parse.dataroot,
                        verbose=True)
        train_scenes = splits.train
        val_scenes = splits.val
    else:
        raise NotImplementedError

    # 加载 YAML 配置文件
    with open(args_parse.config_path, 'r') as stream_cfg:
        config_data = yaml.safe_load(stream_cfg)

    # 加载语义标签映射表
    label_mapping_file = args_parse.label_mapping
    with open(label_mapping_file, 'r') as stream_label:
        nuscenesyaml_data = yaml.safe_load(stream_label)

    # 循环处理指定范围内的所有场景序列
    for scene_idx in range(args_parse.start, args_parse.end):
        print('processing sequence:', scene_idx)
        main(nusc_obj, val_list_data, indice=scene_idx,
             nuscenesyaml=nuscenesyaml_data, args=args_parse, config=config_data)