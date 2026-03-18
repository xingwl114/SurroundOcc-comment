@TRANSFORMER.register_module()
class PerceptionTransformer(BaseModule):
    """
    SurroundOcc 的转换器模块，负责 2D 多视角特征到 3D 空间的映射调度。
    """

    # 【步骤 1：组件初始化与参数注册】
    def __init__(self,
                 num_feature_levels=4,       # 特征金字塔的层数 (FPN 输出层数)
                 num_cams=6,                 # 环视摄像头数量
                 two_stage_num_proposals=300,# 两阶段模式下的提案数
                 encoder=None,               # 编码器配置 (通常是 OccEncoder)
                 embed_dims=256,             # 特征嵌入维度
                 use_cams_embeds=True,       # 是否使用摄像头标识编码
                 rotate_center=[100, 100],   # 旋转中心坐标
                 **kwargs):
        super(PerceptionTransformer, self).__init__(**kwargs)

        # 1.1 构建 Transformer 的核心编码器
        self.encoder = build_transformer_layer_sequence(encoder)

        self.embed_dims = embed_dims
        self.num_feature_levels = num_feature_levels
        self.num_cams = num_cams
        self.fp16_enabled = False            # 强制使用 FP32 以保证几何投影精度

        self.use_cams_embeds = use_cams_embeds
        self.two_stage_num_proposals = two_stage_num_proposals
        
        # 1.2 初始化可学习的嵌入层
        self.init_layers()
        self.rotate_center = rotate_center

    def init_layers(self):
        """初始化 Transformer 需要的各种 Embedding 参数"""
        # 用于区分 FPN 不同层级的编码 [num_levels, dim]
        self.level_embeds = nn.Parameter(torch.Tensor(
            self.num_feature_levels, self.embed_dims))
        # 用于区分 6 个不同相机位置的编码 [num_cams, dim]
        self.cams_embeds = nn.Parameter(
            torch.Tensor(self.num_cams, self.embed_dims))
        # 线性层：用于从特征中预测参考点的 3D 坐标
        self.reference_points = nn.Linear(self.embed_dims, 3)

    def init_weights(self):
        """参数初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p) # 使用 Xavier 均匀分布初始化权重
        for m in self.modules():
            # 特别初始化 3D 可变形注意力模块
            if isinstance(m, MSDeformableAttention3D):
                try:
                    m.init_weight()
                except AttributeError:
                    m.init_weights()
        # 初始化 Level 和 Camera 编码
        normal_(self.level_embeds)
        normal_(self.cams_embeds)
        # 初始化参考点线性层
        xavier_init(self.reference_points, distribution='uniform', bias=0.)

    @auto_fp16(apply_to=('mlvl_feats', 'volume_queries'))
    def forward(
            self,
            mlvl_feats,      # 输入的多尺度 2D 图像特征列表[bs, N, C, H_i, W_i]
            volume_queries,  # 初始的 3D 空间 Query [Q, C]
            volume_h,        # 当前尺度的 3D 网格高度
            volume_w,        # 当前尺度的 3D 网格宽度
            volume_z,        # 当前尺度的 3D 网格深度
            **kwargs):

        bs = mlvl_feats[0].size(0) # 获取 Batch Size

        # 【步骤 2：Query 准备】
        # 将原始 Query [num_query, dim] 扩展为 [num_query, bs, dim]
        volume_queries = volume_queries.unsqueeze(1).repeat(1, bs, 1)

        # 【步骤 3：2D 特征展平与位置增强】
        feat_flatten = []
        spatial_shapes = []
        for lvl, feat in enumerate(mlvl_feats):
            # feat 形状: [bs, num_cam, c, h, w]
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w) # 记录当前尺度的 H, W
            
            # 3.1 展平特征图：将 2D 空间维度 H, W 拉直为一维序列
            # 形状变换: [bs, num_cam, c, h, w] -> [num_cam, bs, h*w, c]
            feat = feat.flatten(3).permute(1, 0, 3, 2) 

            # 3.2 叠加摄像头位置信息（让模型知道这张特征图来自哪个视角）
            # cams_embeds: [N, C] -> 扩展为 [N, 1, 1, C]
            # 与 [N, bs, h*w, C] 相加，每一个像素特征向量（ 128  维）都融入了特定相机的“身份信息”。
            # 目的：相机位置编码：A. 打破视觉对称性（Breaking Symmetry）
            # B. 建立“相机标识”与“物理空间”的关联 # C. 处理相机间的感知差异
            if self.use_cams_embeds:
                feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
            
            # 3.3 叠加特征层级信息（让模型区分细节特征和语义特征）
            # 层级编码：level_embeds[lvl]: [C] -> 扩展为 [1, 1, 1, C]
            # 目的：让模型区分这是来自 1/8 还是 1/32 分辨率的特征
            feat = feat + self.level_embeds[None,
                                        None, lvl:lvl + 1, :].to(feat.dtype)
            spatial_shapes.append(spatial_shape)
            feat_flatten.append(feat)

        # 【步骤 4：时空索引构建】
        # 4.1 拼接所有尺度的特征序列
        # 将 list 中的 [N, bs, h_i*w_i, C] 在第 2 维拼接
        # 输出 feat_flatten: [N, bs, Sum(h*w), C]
        feat_flatten = torch.cat(feat_flatten, 2)
        # 4.2 记录多尺度的形状，供后续 Deformable Attention 采样定位
        # [L, 2] (即 [[h0, w0], [h1, w1], ...])
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=feat_flatten.device)
        # 4.3 计算每一尺度特征在拉直序列中的起始索引点
        # [L] (用于在 Sum(h*w) 长序列中定位每一层的开始)
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        # 4.4 转换维度为 [num_cam, H*W_all_levels, bs, embed_dims]
        # [N, bs, Sum(h*w), C] -> [N, Sum(h*w), bs, C]
        feat_flatten = feat_flatten.permute(0, 2, 1, 3) 

        # 【步骤 5：调用编码器执行融合】
        # 将 3D 空间的 Query 和处理好的 2D 环视图像特征流喂入 Encoder
        # volume_queries (Query): [Q, bs, C]
        # feat_flatten (Key/Value): [N, Sum(h*w), bs, C]
        # 内部会执行 SpatialCrossAttention，根据 3D->2D 投影坐标从 Key 中采样
        volume_embed = self.encoder(
                volume_queries,   # 3D 查询向量 (Query)
                feat_flatten,     # 2D 图像特征 (Key)
                feat_flatten,     # 2D 图像特征 (Value)
                volume_h=volume_h,
                volume_w=volume_w,
                volume_z=volume_z,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                **kwargs
            )
        # 返回更新后的 3D 特征体: [Q, bs, C]
        return volume_embed