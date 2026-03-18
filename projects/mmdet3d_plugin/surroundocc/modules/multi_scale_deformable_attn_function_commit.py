import torch
from torch.cuda.amp import custom_bwd, custom_fwd
from torch.autograd.function import Function, once_differentiable
from mmcv.utils import ext_loader
ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])

class MultiScaleDeformableAttnFunction_fp16(Function):
    """
    多尺度可变形注意力的 FP16 半精度实现版本。
    适用于 Tensor Core 加速，能显著降低显存占用。
    """

    @staticmethod
    @custom_fwd(cast_inputs=torch.float16) # 【步骤 1】强制将输入张量转换为 float16 精度
    def forward(ctx, value, value_spatial_shapes, value_level_start_index,
                sampling_locations, attention_weights, im2col_step):
        """
        多尺度可变形注意力的 GPU 前向传播函数。

        Args:
            value (Tensor): 2D 图像特征值。
                维度: (bs, num_keys, num_heads, embed_dims//num_heads)
                注：num_keys 是所有相机、所有尺度特征图的像素总和。
            value_spatial_shapes (Tensor): 各层特征图的分辨率。
                维度: (num_levels, 2), 每一行存储 (h, w)。
            value_level_start_index (Tensor): 每层特征在一维展开后的起始索引。
                维度: (num_levels,)。
            sampling_locations (Tensor): 采样点的归一化坐标 (x, y)。
                维度: (bs, num_queries, num_heads, num_levels, num_points, 2)
                注：在 SurroundOcc 中，num_points 实际上包含了 Z 轴的采样。
            attention_weights (Tensor): 每个采样点的注意力权重。
                维度: (bs, num_queries, num_heads, num_levels, num_points)
            im2col_step (Tensor): 内部计算步长，用于优化 GPU 并行度。

        Returns:
            output (Tensor): 聚合后的 3D Voxel 特征。
                维度: (bs, num_queries, embed_dims)
        """
        # 【步骤 2】将超参数存入上下文，供反向传播使用
        ctx.im2col_step = im2col_step
        
        # 【步骤 3】核心：调用 C++ 扩展模块执行底层的 CUDA 算子
        # 该算子会根据 sampling_locations 在 value 特征图上执行双线性插值
        output = ext_module.ms_deform_attn_forward(
            value,                      # [bs, num_keys, num_heads, d_head]
            value_spatial_shapes,       # [num_levels, 2]
            value_level_start_index,    # [num_levels]
            sampling_locations,         # [bs, num_queries, num_heads, num_levels, num_points, 2]
            attention_weights,          # [bs, num_queries, num_heads, num_levels, num_points]
            im2col_step=ctx.im2col_step)
            
        # 【步骤 4】保存必要的张量，用于 backward 计算梯度
        ctx.save_for_backward(value, value_spatial_shapes,
                              value_level_start_index, sampling_locations,
                              attention_weights)
        return output # 返回聚合后的特征 [bs, num_queries, embed_dims]

    @staticmethod
    @once_differentiable # 确保反向传播只被执行一次，提高效率
    @custom_bwd
    def backward(ctx, grad_output):
        """
        GPU 反向传播函数。
        
        Args:
            grad_output (Tensor): 损失函数对输出的梯度。
                维度: (bs, num_queries, embed_dims)
        """
        # 【步骤 1】恢复前向传播时保存的张量
        value, value_spatial_shapes, value_level_start_index, \
            sampling_locations, attention_weights = ctx.saved_tensors
        
        # 【步骤 2】初始化梯度张量，全零占位
        grad_value = torch.zeros_like(value)            # 对 Value 的梯度 [bs, num_keys, num_heads, d_head]
        grad_sampling_loc = torch.zeros_like(sampling_locations) # 对坐标的梯度 [bs, n_q, n_h, n_l, n_p, 2]
        grad_attn_weight = torch.zeros_like(attention_weights)   # 对权重的梯度 [bs, n_q, n_h, n_l, n_p]

        # 【步骤 3】调用底层 CUDA Backward 算子，利用链式法则计算输入梯度
        ext_module.ms_deform_attn_backward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            grad_output.contiguous(), # 确保梯度内存连续
            grad_value,
            grad_sampling_loc,
            grad_attn_weight,
            im2col_step=ctx.im2col_step)

        # 【步骤 4】返回对应输入的梯度（不需要梯度的设为 None）
        return grad_value, None, None, \
            grad_sampling_loc, grad_attn_weight, None

class MultiScaleDeformableAttnFunction_fp32(Function):
    """
    多尺度可变形注意力的 FP32 全精度实现版本。
    精度更高，适用于训练初期或对坐标偏差极其敏感的任务。
    """

    @staticmethod
    @custom_fwd(cast_inputs=torch.float32) # 【步骤 1】强制将输入转换为 float32 精度
    def forward(ctx, value, value_spatial_shapes, value_level_start_index,
                sampling_locations, attention_weights, im2col_step):
        """
        GPU 前向传播（维度逻辑与 FP16 完全一致）。
        """

        # 【步骤 2】保存超参数
        ctx.im2col_step = im2col_step
        
        # 【步骤 3】调用 CUDA 算子执行高精度的特征采样与加权聚合
        output = ext_module.ms_deform_attn_forward(
            value,                      # [bs, num_keys, num_heads, C//num_heads]
            value_spatial_shapes,       # [num_levels, 2]
            value_level_start_index,    # [num_levels]
            sampling_locations,         # [bs, num_queries, num_heads, num_levels, num_points, 2]
            attention_weights,          # [bs, num_queries, num_heads, num_levels, num_points]
            im2col_step=ctx.im2col_step)
            
        # 【步骤 4】缓存必要数据
        ctx.save_for_backward(value, value_spatial_shapes,
                              value_level_start_index, sampling_locations,
                              attention_weights)
        return output # 输出聚合特征 [bs, num_queries, embed_dims]

    @staticmethod
    @once_differentiable
    @custom_bwd
    def backward(ctx, grad_output):
        """
        GPU 反向传播，计算相对于坐标和特征的精确梯度。
        """
        # 【步骤 1】解包缓存张量
        value, value_spatial_shapes, value_level_start_index, \
            sampling_locations, attention_weights = ctx.saved_tensors
        
        # 【步骤 2】准备梯度容器
        grad_value = torch.zeros_like(value)
        grad_sampling_loc = torch.zeros_like(sampling_locations)
        grad_attn_weight = torch.zeros_like(attention_weights)

        # 【步骤 3】执行反向计算过程
        # 这里特别关键的是 grad_sampling_loc 的计算，它允许模型学习如何“优化采样位置”
        ext_module.ms_deform_attn_backward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            grad_output.contiguous(),
            grad_value,
            grad_sampling_loc,
            grad_attn_weight,
            im2col_step=ctx.im2col_step)

        # 【步骤 4】返回梯度元组
        return grad_value, None, None, \
            grad_sampling_loc, grad_attn_weight, None