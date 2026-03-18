# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

from __future__ import division # 确保 Python 2/3 的除法行为一致（返回浮点数）

import argparse # 命令行参数解析库
import copy     # 用于深拷贝对象（如数据集配置）
import mmcv     # 计算机视觉基础库（OpenMMLab 核心依赖）
import os       # 操作系统接口（文件路径、环境变量）
import time     # 时间处理
import torch    # PyTorch 核心库
import warnings # 警告信息管理
from mmcv import Config, DictAction # 加载配置文件及处理字典参数的类
from mmcv.runner import get_dist_info, init_dist # 获取分布式信息及初始化分布式的函数
from os import path as osp # 路径处理简化别名

from mmdet import __version__ as mmdet_version     # 检测库版本
from mmdet3d import __version__ as mmdet3d_version # 3D检测库版本
#from mmdet3d.apis import train_model # 原生训练接口（此处被注释）

from mmdet3d.datasets import build_dataset # 数据集构建工厂函数
from mmdet3d.models import build_model     # 模型构建工厂函数
from mmdet3d.utils import collect_env, get_root_logger # 环境收集与日志获取工具
from mmdet.apis import set_random_seed     # 设置随机种子接口
from mmseg import __version__ as mmseg_version # 分割库版本

from mmcv.utils import TORCH_VERSION, digit_version # 提取 PyTorch 版本并进行数字化对比


# 【步骤 1：参数解析】定义并获取所有的命令行输入
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector') # 创建解析器
    parser.add_argument('config', help='train config file path')     # 必填参数：配置文件路径
    parser.add_argument('--work-dir', help='the dir to save logs and models') # 选填：权重与日志保存目录
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from') # 断点续训：从指定的 .pth 文件继续
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training') # 训练期间是否跳过验证环节
    group_gpus = parser.add_mutually_exclusive_group() # 互斥组：gpus 和 gpu-ids 只能选其一
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)') # 单机训练使用的 GPU 数量
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)') # 单机训练使用的具体 GPU 编号（如 0,1,2）
    parser.add_argument('--seed', type=int, default=0, help='random seed') # 随机种子，默认 0
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.') # 是否开启 CUDNN 确定性模式（牺牲速度换取可复现性）
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file (deprecate), '
        'change to --cfg-options instead.') # 废弃的配置覆盖参数
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.') # 推荐的配置覆盖参数，支持嵌套列表/元组
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher') # 分布式启动器类型
    parser.add_argument('--local_rank', type=int, default=0) # 本地 rank ID（分布式训练自动传入）
    parser.add_argument(
        '--autoscale-lr',
        action='store_true',
        help='automatically scale lr with the number of gpus') # 是否根据 GPU 数量自动缩放学习率
    args = parser.parse_args() # 执行解析
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank) # 设置环境变量以供 PyTorch 后端读取

    # 错误处理：不能同时使用 options 和 cfg-options
    if args.options and args.cfg_options:
        raise ValueError(
            '--options and --cfg-options cannot be both specified, '
            '--options is deprecated in favor of --cfg-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --cfg-options')
        args.cfg_options = args.options

    return args


def main():
    args = parse_args() # 获取解析后的参数

    # 【步骤 2：配置加载】从 .py 文件读取配置
    cfg = Config.fromfile(args.config) 
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options) # 合并来自命令行的动态配置覆盖项
        
    # 如果配置中定义了自定义导入（custom_imports），则将其导入
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    # 【步骤 3：插件注入】动态加载插件目录，使 SurroundOcc 注册到 MMDetection3D 体系
    if hasattr(cfg, 'plugin'):
        if cfg.plugin:
            import importlib
            if hasattr(cfg, 'plugin_dir'):
                # 逻辑：将目录路径 'projects/mmdet3d_plugin' 转换为包路径 'projects.mmdet3d_plugin'
                plugin_dir = cfg.plugin_dir
                _module_dir = os.path.dirname(plugin_dir)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]

                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path) # 动态导入模块
            else:
                # 如果没有显式指定 plugin_dir，则根据配置文件所在的目录推导
                _module_dir = os.path.dirname(args.config)
                _module_dir = _module_dir.split('/')
                _module_path = _module_dir[0]
                for m in _module_dir[1:]:
                    _module_path = _module_path + '.' + m
                print(_module_path)
                plg_lib = importlib.import_module(_module_path)

            # 关键：导入针对 SurroundOcc 特别定制的训练函数
            from projects.mmdet3d_plugin.surroundocc.apis.train import custom_train_model
            
    # 如果配置开启了 cudnn_benchmark，则让 CuDNN 自动寻找最高效的算法
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # 【步骤 4：工作目录设置】优先级：命令行参数 > 配置文件设置 > 以配置名命名
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
                                
    # 处理模型恢复路径
    if args.resume_from is not None and osp.isfile(args.resume_from):
        cfg.resume_from = args.resume_from
        
    # 设置 GPU 编号
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)
        
    # 针对 PyTorch 1.8.1 的 AdamW 官方实现 Bug 进行容错处理
    if digit_version(TORCH_VERSION) == digit_version('1.8.1') and cfg.optimizer['type'] == 'AdamW':
        cfg.optimizer['type'] = 'AdamW2' # 指向修复后的自定义 AdamW2 实现
        
    # 如果开启自动学习率缩放：新学习率 = 原学习率 * GPU总数 / 8 (线性缩放律)
    if args.autoscale_lr:
        cfg.optimizer['lr'] = cfg.optimizer['lr'] * len(cfg.gpu_ids) / 8

    # 【步骤 4.5：分布式初始化】
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params) # 初始化进程组（NCCL）
        _, world_size = get_dist_info() # 获取全局并行进程总数
        cfg.gpu_ids = range(world_size) # 重新映射 GPU ID

    # 创建工作目录并保存当前使用的完整配置文件副本（便于日后复现）
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    
    # 初始化日志记录器（Logger）
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime()) # 生成时间戳
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log') # 定义日志文件路径
    
    # 逻辑：判定是检测任务还是分割任务，从而选择日志前缀名
    if cfg.model.type in ['EncoderDecoder3D']:
        logger_name = 'mmseg'
    else:
        logger_name = 'mmdet'
    logger = get_root_logger(
        log_file=log_file, log_level=cfg.log_level, name=logger_name)

    # 【步骤 5：环境记录】创建元数据字典，用于记录系统信息和种子
    meta = dict()
    env_info_dict = collect_env() # 收集 GPU 型号、CUDA版本、主要包版本等
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info
    meta['config'] = cfg.pretty_text # 保存格式化的配置文本

    # 记录基本训练信息到日志
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # 【步骤 5.5：设置随机种子】确保权重初始化、数据洗牌结果可控
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, '
                    f'deterministic: {args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config) # 记录实验名称

    # 【步骤 6：模型构建】根据配置字典实例化神经网络
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights() # 初始化权重（如下载并加载 ResNet 预训练参数）

    # 打印模型结构
    logger.info(f'Model:\n{model}')
    
    # 【步骤 7：数据集构建】实例化训练集
    datasets = [build_dataset(cfg.data.train)]
    
    # 如果 workflow 长度为 2，表示同时包含训练和验证
    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val) # 深拷贝验证集配置
        # 兼容性处理：如果训练集有 Wrapper（如 RepeatDataset），则验证集复用内部 pipeline
        if 'dataset' in cfg.data.train:
            val_dataset.pipeline = cfg.data.train.dataset.pipeline
        else:
            val_dataset.pipeline = cfg.data.train.pipeline
        val_dataset.test_mode = False # 训练流程中的验证集非测试模式
        datasets.append(build_dataset(val_dataset)) # 添加验证集到列表
        
    # 将训练元数据（版本、配置内容、类别名）存入模型 Checkpoint 配置中
    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(
            mmdet_version=mmdet_version,
            mmseg_version=mmseg_version,
            mmdet3d_version=mmdet3d_version,
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=datasets[0].PALETTE  # 记录颜色调色板（语义分割用）
            if hasattr(datasets[0], 'PALETTE') else None)
            
    # 方便可视化：将类别名列表绑定到模型属性上
    model.CLASSES = datasets[0].CLASSES
    
    # 【步骤 8：启动训练】正式进入 Epoch 循环和 Loss 计算流水线
    custom_train_model(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main() # 脚本入口执行