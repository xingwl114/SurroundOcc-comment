# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------
import random
import warnings

import numpy as np
import torch
import torch.distributed as dist
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel # 导入 MMCV 的数据并行容器
from mmcv.runner import (HOOKS, DistSamplerSeedHook, EpochBasedRunner,
                         Fp16OptimizerHook, OptimizerHook, build_optimizer,
                         build_runner, get_dist_info) # 导入训练运行器相关的核心组件
from mmcv.utils import build_from_cfg # 从配置字典构建对象的通用工具

from mmdet.core import EvalHook # 基础评估钩子

from mmdet.datasets import (build_dataset,
                            replace_ImageToTensor) # 数据集构建与 Pipeline 修改工具
from mmdet.utils import get_root_logger # 获取全局日志记录器
import time
import os.path as osp
from projects.mmdet3d_plugin.datasets.builder import build_dataloader # 插件定制的数据加载器构建器
from projects.mmdet3d_plugin.core.evaluation.eval_hooks import CustomDistEvalHook # 针对 SurroundOcc 定制的分布式评估钩子
from projects.mmdet3d_plugin.datasets import custom_build_dataset # 自定义数据集构建接口

def custom_train_detector(model,
                   dataset,
                   cfg,
                   distributed=False,
                   validate=False,
                   timestamp=None,
                   eval_model=None,
                   meta=None):
    """
    自定义训练执行函数
    model: 待训练模型
    dataset: 训练数据集
    cfg: 完整配置对象
    distributed: 是否分布式训练
    validate: 是否在训练中进行验证
    """
    logger = get_root_logger(cfg.log_level) # 初始化日志

    # 【步骤 1：准备数据加载器 Dataloader】
   
    # 确保数据集是列表格式，以便迭代处理
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    # 兼容性处理：将过时的 "imgs_per_gpu" 替换为 "samples_per_gpu"
    if 'imgs_per_gpu' in cfg.data:
        logger.warning('"imgs_per_gpu" is deprecated in MMDet V2.0. '
                       'Please use "samples_per_gpu" instead')
        if 'samples_per_gpu' in cfg.data:
            logger.warning(
                f'Got "imgs_per_gpu"={cfg.data.imgs_per_gpu} and '
                f'"samples_per_gpu"={cfg.data.samples_per_gpu}, "imgs_per_gpu"'
                f'={cfg.data.imgs_per_gpu} is used in this experiments')
        else:
            logger.warning(
                'Automatically set "samples_per_gpu"="imgs_per_gpu"='
                f'{cfg.data.imgs_per_gpu} in this experiments')
        cfg.data.samples_per_gpu = cfg.data.imgs_per_gpu

    # 为每个数据集创建一个 Dataloader，配置采样器（Shuffle/Non-shuffle）
    data_loaders = [
        build_dataloader(
            ds,
            cfg.data.samples_per_gpu, # 每个 GPU 的样本数（Batch Size）
            cfg.data.workers_per_gpu, # 每个 GPU 的数据读取线程数
            # 如果是分布式，cfg.gpus 会被忽略，由分布式环境决定
            len(cfg.gpu_ids),
            dist=distributed,
            seed=cfg.seed,
            shuffler_sampler=cfg.data.shuffler_sampler,  # 训练用的随机采样器配置
            nonshuffler_sampler=cfg.data.nonshuffler_sampler,  # 验证用的顺序采样器配置
        ) for ds in dataset
    ]

    # 【步骤 2：将模型部署至 GPU 并设置并行模式】
    if distributed:
        # 获取是否查找未使用的参数（用于处理模型中某些分支不参与计算的情况）
        find_unused_parameters = cfg.get('find_unused_parameters', False)
        # 打印当前设备信息与配置的 GPU 列表
        print(torch.cuda.current_device(), cfg.gpu_ids)
        # 将模型封装为分布式数据并行容器
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False, # 优化性能：不广播 Buffer
            find_unused_parameters=find_unused_parameters)
        # 如果存在专门用于评估的模型，同样进行封装
        if eval_model is not None:
            eval_model = MMDistributedDataParallel(
                eval_model.cuda(),
                device_ids=[torch.cuda.current_device()],
                broadcast_buffers=False,
                find_unused_parameters=find_unused_parameters)
    else:
        # 非分布式模式下，使用基础的数据并行容器
        model = MMDataParallel(
            model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)
        if eval_model is not None:
            eval_model = MMDataParallel(
                eval_model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)


    # 【步骤 3：构建优化器与 Runner】
    optimizer = build_optimizer(model, cfg.optimizer) # 构建优化器（如 AdamW）

    # 检查配置中是否有 runner 定义，默认使用 EpochBasedRunner
    if 'runner' not in cfg:
        cfg.runner = {
            'type': 'EpochBasedRunner',
            'max_epochs': cfg.total_epochs
        }
        warnings.warn(
            'config is now expected to have a `runner` section, '
            'please set `runner` in your config.', UserWarning)
    else:
        if 'total_epochs' in cfg:
            assert cfg.total_epochs == cfg.runner.max_epochs

    # 构建 Runner：它负责管理训练循环、Loss 反传和日志输出
    if eval_model is not None:
        runner = build_runner(
            cfg.runner,
            default_args=dict(
                model=model,
                eval_model=eval_model, # 传入独立的评估模型
                optimizer=optimizer,
                work_dir=cfg.work_dir,
                logger=logger,
                meta=meta))
    else:
        runner = build_runner(
            cfg.runner,
            default_args=dict(
                model=model,
                optimizer=optimizer,
                work_dir=cfg.work_dir,
                logger=logger,
                meta=meta))

    # 设置时间戳，确保日志与日志 JSON 文件名一致
    runner.timestamp = timestamp

    # 【步骤 4：配置混合精度 FP16 训练设置】
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        # 使用 Fp16OptimizerHook 自动处理梯度缩放（GradScaler）
        optimizer_config = Fp16OptimizerHook(
            **cfg.optimizer_config, **fp16_cfg, distributed=distributed)
    elif distributed and 'type' not in cfg.optimizer_config:
        # 分布式模式下默认的优化器钩子
        optimizer_config = OptimizerHook(**cfg.optimizer_config)
    else:
        # 常规优化器设置
        optimizer_config = cfg.optimizer_config

    # 【步骤 5：注册基础训练钩子（Hook）】
    # 包括：学习率策略、优化器、权重保存点、日志记录、动量调节
    runner.register_training_hooks(cfg.lr_config, optimizer_config,
                                   cfg.checkpoint_config, cfg.log_config,
                                   cfg.get('momentum_config', None))
    
    # 可选：注册性能分析钩子（默认注释掉）
    #trace_config = dict(type='tb_trace', dir_name='work_dir')
    #profiler_config = dict(on_trace_ready=trace_config)
    #runner.register_profiler_hook(profiler_config)
    
    if distributed:
        # 分布式模式下，每个 Epoch 需要设置不同的随机种子以打乱数据
        if isinstance(runner, EpochBasedRunner):
            runner.register_hook(DistSamplerSeedHook())

    # 【步骤 6：配置与注册验证/评估钩子】
    if validate:
        # 验证环节通常要求 batch_size=1
        val_samples_per_gpu = cfg.data.val.pop('samples_per_gpu', 1)
        if val_samples_per_gpu > 1:
            assert False # SurroundOcc 在验证阶段严格限制单样本输入以保证精度对比
            # 将 Pipeline 中的 ImageToTensor 替换为数据包格式
            cfg.data.val.pipeline = replace_ImageToTensor(
                cfg.data.val.pipeline)
        
        # 构建验证集
        val_dataset = custom_build_dataset(cfg.data.val, dict(test_mode=True))

        # 构建验证 Dataloader
        val_dataloader = build_dataloader(
            val_dataset,
            samples_per_gpu=val_samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=distributed,
            shuffle=False, # 验证不需要打乱数据
            shuffler_sampler=cfg.data.shuffler_sampler,
            nonshuffler_sampler=cfg.data.nonshuffler_sampler,
        )
        # 设置评估参数，包括前缀名、是否按 Epoch 评估等
        eval_cfg = cfg.get('evaluation', {})
        eval_cfg['by_epoch'] = cfg.runner['type'] != 'IterBasedRunner'
        eval_cfg['jsonfile_prefix'] = osp.join('val', cfg.work_dir, time.ctime().replace(' ','_').replace(':','_'))
        
        # 根据是否分布式选择对应的评估钩子（CustomDistEvalHook 是核心亮点）
        eval_hook = CustomDistEvalHook if distributed else EvalHook
        runner.register_hook(eval_hook(val_dataloader, **eval_cfg))

    # 注册用户自定义钩子（如特殊的监测器或定制逻辑）
    if cfg.get('custom_hooks', None):
        custom_hooks = cfg.custom_hooks
        assert isinstance(custom_hooks, list), \
            f'custom_hooks expect list type, but got {type(custom_hooks)}'
        for hook_cfg in cfg.custom_hooks:
            assert isinstance(hook_cfg, dict), \
                'Each item in custom_hooks expects dict type, but got ' \
                f'{type(hook_cfg)}'
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL') # 提取优先级设置
            hook = build_from_cfg(hook_cfg, HOOKS) # 构建钩子实例
            runner.register_hook(hook, priority=priority) # 注册到运行器

    # 【步骤 7：加载断点或预训练模型】
    if cfg.resume_from:
        runner.resume(cfg.resume_from) # 恢复训练（包括优化器状态和 Epoch 数）
    elif cfg.load_from:
        runner.load_checkpoint(cfg.load_from) # 仅加载模型权重

    # 【步骤 8：启动 Runner 运行训练逻辑】
    runner.run(data_loaders, cfg.workflow) # 传入 Dataloader 和工作流（通常是 [('train', 1)]）