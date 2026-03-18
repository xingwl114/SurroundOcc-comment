# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# ---------------------------------------------
#  Modified by Zhiqi Li
# ---------------------------------------------

import copy
import warnings

import torch
import torch.nn as nn

# 导入配置管理工具及弃用 API 警告工具
from mmcv import ConfigDict, deprecated_api_warning
# 导入卷积神经网络常用层（线性层、激活层构建、归一化构建）
from mmcv.cnn import Linear, build_activation_layer, build_norm_layer
# 导入 MMCV 基础模型类
from mmcv.runner.base_module import BaseModule, ModuleList, Sequential

# 从注册器中导入 Transformer 相关的组件注册点
from mmcv.cnn.bricks.registry import (ATTENTION, FEEDFORWARD_NETWORK, POSITIONAL_ENCODING,
                                      TRANSFORMER_LAYER, TRANSFORMER_LAYER_SEQUENCE)

# 【版本兼容性处理】：尝试从新路径导入多尺度可变形注意力机制，否则发出警告
try:
    from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention  # noqa F401
    warnings.warn(
        ImportWarning(
            '``MultiScaleDeformableAttention`` has been moved to '
            '``mmcv.ops.multi_scale_deform_attn``, please change original path '  # noqa E501
            '``from mmcv.cnn.bricks.transformer import MultiScaleDeformableAttention`` '  # noqa E501
            'to ``from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention`` '  # noqa E501
        ))
except ImportError:
    warnings.warn('Fail to import ``MultiScaleDeformableAttention`` from '
                  '``mmcv.ops.multi_scale_deform_attn``, '
                  'You should install ``mmcv-full`` if you need this module. ')
# 导入 FFN 和 Attention 的构建函数
from mmcv.cnn.bricks.transformer import build_feedforward_network, build_attention


@TRANSFORMER_LAYER.register_module()
class MyCustomBaseTransformerLayer(BaseModule):
    """视觉 Transformer 的基础层类。
    支持通过 ConfigDict 构建，并允许通过 attn_cfgs 和 operation_order 灵活定制层内结构。
    """

    def __init__(self,
                 attn_cfgs=None,         # 注意力机制的配置
                 ffn_cfgs=dict(          # 前馈网络的默认配置
                     type='FFN',
                     embed_dims=256,
                     feedforward_channels=1024,
                     num_fcs=2,
                     ffn_drop=0.,
                     act_cfg=dict(type='ReLU', inplace=True),
                 ),
                 operation_order=None,   # 定义层内操作顺序，如 ('norm', 'self_attn', 'ffn')
                 norm_cfg=dict(type='LN'),# 归一化层配置
                 init_cfg=None,          # 初始化配置
                 batch_first=True,       # 数据的 Batch 维度是否在首位
                 **kwargs):

        # 【步骤 1：处理弃用参数】
        # 定义旧参数到新 FFN 配置字典键值的映射
        deprecated_args = dict(
            feedforward_channels='feedforward_channels',
            ffn_dropout='ffn_drop',
            ffn_num_fcs='num_fcs',
            embed_dims='embed_dims')
        # 遍历传入的额外参数，如果包含旧版参数则发出警告并重定向至 ffn_cfgs
        for ori_name, new_name in deprecated_args.items():
            if ori_name in kwargs:
                warnings.warn(
                    f'The arguments `{ori_name}` in BaseTransformerLayer '
                    f'has been deprecated, now you should set `{new_name}` '
                    f'and other FFN related arguments '
                    f'to a dict named `ffn_cfgs`. ')
                ffn_cfgs[new_name] = kwargs[ori_name]

        # 调用父类 BaseModule 进行基础初始化
        super(MyCustomBaseTransformerLayer, self).__init__(init_cfg)

        # 记录数据格式偏好
        self.batch_first = batch_first

        # 【步骤 2：校验操作顺序指令】
        # 确保 operation_order 中只包含受支持的操作类型
        assert set(operation_order) & set(
            ['self_attn', 'norm', 'ffn', 'cross_attn', 'conv']) == \
            set(operation_order), f'The operation_order of' \
            f' {self.__class__.__name__} should ' \
            f'contains all four operation type ' \
            f"{['self_attn', 'norm', 'ffn', 'cross_attn']}"

        # 统计操作指令中包含注意力的总次数
        num_attn = operation_order.count('self_attn') + operation_order.count(
            'cross_attn')
        # 如果配置是单字典，则深拷贝多份供每一层注意力使用
        if isinstance(attn_cfgs, dict):
            attn_cfgs = [copy.deepcopy(attn_cfgs) for _ in range(num_attn)]
        else:
            # 否则校验列表长度是否与操作顺序中的数量对齐
            assert num_attn == len(attn_cfgs), f'The length ' \
                f'of attn_cfg {num_attn} is ' \
                f'not consistent with the number of attention' \
                f'in operation_order {operation_order}.'

        # 初始化模块容器
        self.num_attn = num_attn                        # 记录注意力模块总数
        self.operation_order = operation_order          # 保存操作执行序列
        self.norm_cfg = norm_cfg                        # 保存归一化配置
        self.pre_norm = operation_order[0] == 'norm'    # 判断是否为 Pre-Norm 架构
        self.attentions = ModuleList()                  # 用于存储注意力子模块的容器

        # 【步骤 3：构建注意力模块】
        index = 0                                       # 声明注意力配置索引
        for operation_name in operation_order:          # 遍历操作顺序
            if operation_name in ['self_attn', 'cross_attn']: # 识别注意力指令
                # 确保子模块的 batch_first 设置与当前层一致
                if 'batch_first' in attn_cfgs[index]:
                    assert self.batch_first == attn_cfgs[index]['batch_first']
                else:
                    attn_cfgs[index]['batch_first'] = self.batch_first
                # 根据配置动态构建注意力子模块
                attention = build_attention(attn_cfgs[index])
                # 给子模块打上标签以便后续逻辑区分 Self 还是 Cross
                attention.operation_name = operation_name
                self.attentions.append(attention)       # 加入容器
                index += 1                              # 索引递增

        # 获取嵌入维度（以第一个注意力模块为准）
        self.embed_dims = self.attentions[0].embed_dims

        # 【步骤 4：构建 FFN 模块】
        self.ffns = ModuleList()                        # 前馈网络容器
        num_ffns = operation_order.count('ffn')         # 统计 FFN 出现次数
        if isinstance(ffn_cfgs, dict):                  # 确保配置为 ConfigDict 类型
            ffn_cfgs = ConfigDict(ffn_cfgs)
        if isinstance(ffn_cfgs, dict):                  # 转化为配置列表
            ffn_cfgs = [copy.deepcopy(ffn_cfgs) for _ in range(num_ffns)]
        assert len(ffn_cfgs) == num_ffns                # 校验配置数量
        for ffn_index in range(num_ffns):               # 循环构建 FFN
            if 'embed_dims' not in ffn_cfgs[ffn_index]: # 自动补全维度信息
                ffn_cfgs['embed_dims'] = self.embed_dims
            else:
                assert ffn_cfgs[ffn_index]['embed_dims'] == self.embed_dims

            # 调用工厂函数构建 FFN 实例并添加至容器
            self.ffns.append(
                build_feedforward_network(ffn_cfgs[ffn_index]))

        # 【步骤 5：构建归一化层】
        self.norms = ModuleList()                       # 归一化层容器
        num_norms = operation_order.count('norm')       # 统计 Norm 出现次数
        for _ in range(num_norms):                      # 循环构建
            # build_norm_layer 返回 (name, layer)，此处仅提取 layer 实例
            self.norms.append(build_norm_layer(norm_cfg, self.embed_dims)[1])

    def forward(self,
                query,                     # 输入 Query 特征
                key=None,                  # 输入 Key 特征（Self-Attn 时与 Query 相同）
                value=None,                # 输入 Value 特征
                query_pos=None,            # Query 的位置编码
                key_pos=None,              # Key 的位置编码
                attn_masks=None,           # 注意力掩码列表
                query_key_padding_mask=None,# Query 的 Padding 掩码
                key_padding_mask=None,     # Key 的 Padding 掩码
                **kwargs):                 # 其他透传参数
        """前向计算逻辑，支持按 operation_order 定义的顺序执行。"""

        # 【步骤 6：初始化索引与残差项】
        norm_index = 0                             # 归一化层当前索引
        attn_index = 0                             # 注意力层当前索引
        ffn_index = 0                              # FFN 层当前索引
        identity = query                           # 初始化残差连接的分支路径

        # 【步骤 7：准备注意力掩码】
        if attn_masks is None:                     # 如果未提供掩码，则初始化为空列表
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor): # 如果提供的是单张 Tensor 掩码
            # 将其深拷贝并扩充为列表，使得每一层注意力都使用相同的掩码
            attn_masks = [
                copy.deepcopy(attn_masks) for _ in range(self.num_attn)
            ]
            warnings.warn(f'Use same attn_mask in all attentions in '
                          f'{self.__class__.__name__} ')
        else:
            # 校验掩码列表长度与注意力模块数量是否一致
            assert len(attn_masks) == self.num_attn, f'The length of ' \
                f'attn_masks {len(attn_masks)} must be equal ' \
                f'to the number of attention in ' \
                f'operation_order {self.num_attn}'

        # 【步骤 8：按序执行核心逻辑循环】
        for layer in self.operation_order:         # 遍历操作序列
            # --- 处理自注意力逻辑 ---
            if layer == 'self_attn':
                temp_key = temp_value = query      # 自注意力中 K, V 即是 Q
                query = self.attentions[attn_index](
                    query,
                    temp_key,
                    temp_value,
                    identity if self.pre_norm else None, # Pre-Norm 模式下传入原始残差
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    **kwargs)
                attn_index += 1                    # 更新计数器
                identity = query                   # 更新残差连接的锚点

            # --- 处理归一化逻辑 ---
            elif layer == 'norm':
                query = self.norms[norm_index](query) # 执行 Normalization
                norm_index += 1                    # 更新计数器

            # --- 处理交叉注意力逻辑 ---
            elif layer == 'cross_attn':
                query = self.attentions[attn_index](
                    query,
                    key,
                    value,
                    identity if self.pre_norm else None, # 处理 Pre-Norm 残差逻辑
                    query_pos=query_pos,
                    key_pos=key_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    **kwargs)
                attn_index += 1                    # 更新计数器
                identity = query                   # 更新残差连接的锚点

            # --- 处理前馈网络逻辑 ---
            elif layer == 'ffn':
                query = self.ffns[ffn_index](      # 执行 FFN 计算
                    query, identity if self.pre_norm else None)
                ffn_index += 1                     # 更新计数器

        # 返回最终通过所有操作流水线的特征结果
        return query