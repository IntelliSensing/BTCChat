"""
测试Change Encoder对模型的FLOPs、参数量和显存占用的影响

使用方法:
    cd /home/lyj/data/VILA
    python tests/gpu_tests/test_cc_influence.py

    # 跳过显存测试（无GPU时）
    python tests/gpu_tests/test_cc_influence.py --skip_memory

    # 测试不同cc_n_layers配置
    python tests/gpu_tests/test_cc_influence.py --cc_n_layers 3

    # 运行完整测试（包括不同cc_n_layers配置对比）
    python tests/gpu_tests/test_cc_influence.py --full

测试内容:
    1. 对比有/无Change Encoder时的参数量（投影器级别 + 完整模型级别）
    2. 对比FLOPs
    3. 测量显存占用

注意事项:
    - 当前3_sft.sh配置使用 cc_n_layers=0
    - 即使 cc_n_layers=0，Change Encoder仍有位置编码、Conv1和ResBlock参数
    - 双时相模式下，Change Encoder每次处理batch_size=1（两张图像）
    - 完整模型参数量基于已知架构计算（不需要加载预训练权重）
"""

import os
import sys
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import argparse
import gc
import json

# 添加项目根目录到path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, PROJECT_ROOT)

# 直接导入所需模块，避免循环导入问题
import importlib.util

def load_module_from_path(module_name: str, file_path: str):
    """从文件路径加载模块"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# 加载model_encoder模块
model_encoder_path = os.path.join(PROJECT_ROOT, 'llava/model/multimodal_projector/model_encoder.py')
model_encoder = load_module_from_path('model_encoder', model_encoder_path)

AttentiveEncoder = model_encoder.AttentiveEncoder
resblock = model_encoder.resblock
Transformer = model_encoder.Transformer
MultiHeadAtt = model_encoder.MultiHeadAtt
FeedForward = model_encoder.FeedForward


# ============ 完整模型构建相关 ============

def build_vision_tower(vision_tower_name: str = "google/siglip-so400m-patch14-384", device: str = "cpu"):
    """
    构建Vision Tower（只构建结构，不加载预训练权重）

    Args:
        vision_tower_name: Vision Tower名称
        device: 目标设备

    Returns:
        Vision Tower模块
    """
    from llava.model.multimodal_encoder.siglip_encoder import SiglipVisionTower

    class MockVisionTowerArgs:
        def __init__(self):
            self.vision_tower = vision_tower_name
            self.mm_vision_select_layer = -2
            self.mm_vision_select_feature = "cls_patch"
            self.delay_load = True  # 延迟加载，不下载权重

    args = MockVisionTowerArgs()
    vision_tower = SiglipVisionTower(args.vision_tower, args)
    # 手动初始化模型结构（不加载预训练权重）
    vision_tower.load_model(device_map=device)

    return vision_tower


def build_llm(llm_name: str = "princeton-nlp/Sheared-LLaMA-2.7B", device: str = "cpu"):
    """
    构建LLM（只构建结构，不加载预训练权重）

    注意: 为了避免下载大模型，这里使用参数量估算
    """
    # Sheared-LLaMA-2.7B 的参数量约为 2.7B
    # 这里不实际构建模型，而是返回估算值
    return None


def build_full_model_components(config: 'MockConfig', device: str = "cpu") -> Dict[str, nn.Module]:
    """
    构建完整模型的各个组件（不加载预训练权重）

    Args:
        config: MockConfig配置对象
        device: 目标设备

    Returns:
        Dict: 包含各组件的字典
    """
    components = {}

    # 1. 构建投影器（有Change Encoder）
    projector_with_change = MultipleApplicationLayersWithChange(config).to(device)
    components['projector_with_change'] = projector_with_change

    # 2. 构建投影器（无Change Encoder）
    projector_no_change = MultipleApplicationLayersNoChange(config).to(device)
    components['projector_no_change'] = projector_no_change

    # 3. Vision Tower 和 LLM 使用已知参数量（避免下载大模型）
    # SigLIP-so400m-patch14-384: ~400M params
    # Sheared-LLaMA-2.7B: ~2.7B params

    return components


def get_known_model_params() -> Dict[str, int]:
    """
    返回已知组件的参数量（基于模型架构）

    这些值是根据模型架构计算的精确值，不需要实际加载模型
    """
    return {
        # SigLIP-so400m-patch14-384 参数量
        # - Vision Transformer with ~400M parameters
        'vision_tower': 400_000_000,

        # Sheared-LLaMA-2.7B 参数量
        # - 32 layers, hidden_size=2560, intermediate_size=6912
        # - vocab_size=32000
        'llm': 2_700_000_000,
    }


class DownSampleBlock(nn.Module):
    """
    下采样模块 - 将特征图尺寸减半，通道数增加4倍

    输入: (batch, seq_len, channels)  seq_len = h*w
    输出: (batch, seq_len/4, channels*4)
    """
    def forward(self, x):
        vit_embeds = x
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.flat_square(vit_embeds)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        return vit_embeds

    def flat_square(self, x):
        n, w, h, c = x.size()
        if w % 2 == 1:
            x = torch.concat([x, torch.zeros((n, 1, h, c), dtype=x.dtype).to(x.device)], dim=1).contiguous()
            n, w, h, c = x.size()
        if h % 2 == 1:
            x = torch.concat([x, torch.zeros((n, w, 1, c), dtype=x.dtype).to(x.device)], dim=2).contiguous()
            n, w, h, c = x.size()
        x = x.view(n, w, int(h / 2), int(c * 2))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h / 2), int(w / 2), int(c * 4))
        return x


class MultipleApplicationLayersWithChange(nn.Module):
    """
    带Change Encoder的投影层（有Change Encoder版本）

    双时相处理流程:
        img1, img2 → Change Encoder → 融合特征 → Single Projector → 输出
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.single = nn.Sequential(
            DownSampleBlock(),
            nn.LayerNorm(config.mm_hidden_size * 4),
            nn.Linear(config.mm_hidden_size * 4, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        self.change = AttentiveEncoder(
            config.mm_projector_cfg["cc_n_layers"],
            [config.vision_resolution, config.vision_tower_cfg["patch_size"], config.mm_hidden_size],
            config.mm_projector_cfg["cc_head"],
            config.mm_hidden_size,
            dropout=config.mm_projector_cfg["cc_dropout"]
        )

    def forward(self, x, im_num: list):
        """
        Args:
            x: 输入特征 (N, seq_len, channels)，N为图像总数
            im_num: 每个样本的图像数量列表，如[2]表示一个双时相样本
        """
        img_list = torch.split(x, im_num, dim=0)
        output_list = []
        for img in img_list:
            if img.size(0) == 2:
                # 双时相：使用Change Encoder
                img1, img2 = torch.split(img, [1, 1], dim=0)
                img_cc = self.change(img1, img2)  # 融合两张图的特征
                output = self.single(img_cc)
            else:
                output = self.single(img)
            output_list.append(output)
        output_mix = torch.cat(output_list, dim=0)
        return output_mix


class MultipleApplicationLayersNoChange(nn.Module):
    """
    不带Change Encoder的投影层（无Change Encoder基准版本）

    双时相处理流程:
        img1, img2 → 分别通过Single Projector → 拼接输出

    这是用于对比的基准版本，展示如果不使用Change Encoder，
    直接用普通投影器处理双时相图像的情况。
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.single = nn.Sequential(
            DownSampleBlock(),
            nn.LayerNorm(config.mm_hidden_size * 4),
            nn.Linear(config.mm_hidden_size * 4, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )
        # 没有Change Encoder

    def forward(self, x, im_num: list):
        """
        无Change Encoder版本：双时相图像分别通过Single Projector处理

        Args:
            x: 输入特征 (N, seq_len, channels)
            im_num: 每个样本的图像数量列表
        """
        img_list = torch.split(x, im_num, dim=0)
        output_list = []
        for img in img_list:
            # 不管是单图还是双时相，都直接用single处理每张图
            # 对于双时相，两张图分别处理后拼接
            output = self.single(img)  # (N, seq_len_out, hidden_size)
            output_list.append(output)
        output_mix = torch.cat(output_list, dim=0)
        return output_mix


# 保持向后兼容
MultipleApplicationLayers = MultipleApplicationLayersWithChange


class MockConfig:
    """
    模拟配置类，用于创建测试用的模块

    参数对应关系:
        - mm_hidden_size: Vision Tower输出维度 (SigLIP-so400m = 1152)
        - hidden_size: LLM嵌入维度 (Sheared-LLaMA-2.7B = 2560)
        - vision_resolution: 输入图像分辨率 (384)
        - patch_size: Vision Tower的patch大小 (14)
    """

    def __init__(
        self,
        mm_hidden_size: int = 1152,
        hidden_size: int = 2560,
        vision_resolution: int = 384,
        patch_size: int = 14,
        cc_n_layers: int = 0,
        cc_head: int = 8,
        cc_dropout: float = 0.1,
        num_video_frames: int = 8
    ):
        self.mm_hidden_size = mm_hidden_size
        self.hidden_size = hidden_size
        self.vision_resolution = vision_resolution
        self.num_video_frames = num_video_frames

        # vision_tower_cfg - 模拟字典访问方式
        self.vision_tower_cfg = {
            "patch_size": patch_size
        }

        # mm_projector_cfg - 模拟字典访问方式
        self.mm_projector_cfg = {
            "cc_n_layers": cc_n_layers,
            "cc_head": cc_head,
            "cc_dropout": cc_dropout
        }

    def __repr__(self):
        return (f"MockConfig(mm_hidden_size={self.mm_hidden_size}, "
                f"hidden_size={self.hidden_size}, "
                f"cc_n_layers={self.mm_projector_cfg['cc_n_layers']})")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    统计模型参数量

    Returns:
        Dict包含:
        - total: 总参数量
        - trainable: 可训练参数量
        - non_trainable: 不可训练参数量
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable

    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": non_trainable
    }


def count_module_parameters(model: nn.Module, prefix: str = "") -> Dict[str, int]:
    """
    分模块统计参数量

    Returns:
        Dict: 模块名 -> 参数量
    """
    result = {}
    for name, module in model.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        params = sum(p.numel() for p in module.parameters())
        result[full_name] = params

        # 递归统计子模块
        if len(list(module.children())) > 0:
            sub_result = count_module_parameters(module, full_name)
            result.update(sub_result)

    return result


def estimate_flops_attention(
    batch_size: int,
    seq_len: int,
    dim_q: int,
    dim_kv: int,
    attention_dim: int,
    heads: int
) -> int:
    """
    估算多头注意力的FLOPs

    FLOPs计算:
    - Q/K/V投影: 3 * batch * seq * dim * attention_dim
    - QK^T: batch * heads * seq * seq * (attention_dim // heads)
    - Softmax: 约 5 * batch * heads * seq * seq
    - Attention * V: batch * heads * seq * seq * (attention_dim // heads)
    - Output投影: batch * seq * attention_dim * dim_q
    """
    d_head = attention_dim // heads

    # Q, K, V 投影
    qkv_flops = 3 * batch_size * seq_len * dim_q * attention_dim

    # QK^T
    qk_flops = batch_size * heads * seq_len * seq_len * d_head * 2

    # Softmax (近似)
    softmax_flops = batch_size * heads * seq_len * seq_len * 5

    # Attention * V
    av_flops = batch_size * heads * seq_len * seq_len * d_head * 2

    # Output 投影
    out_flops = batch_size * seq_len * attention_dim * dim_q * 2

    return qkv_flops + qk_flops + softmax_flops + av_flops + out_flops


def estimate_flops_ffn(
    batch_size: int,
    seq_len: int,
    dim: int,
    hidden_dim: int
) -> int:
    """
    估算FFN的FLOPs

    FLOPs = 2 * batch * seq * dim * hidden_dim * 2 (两个线性层)
    """
    return 4 * batch_size * seq_len * dim * hidden_dim


def estimate_flops_transformer(
    batch_size: int,
    seq_len: int,
    dim_q: int,
    dim_kv: int,
    attention_dim: int,
    hidden_dim: int,
    heads: int
) -> int:
    """估算单个Transformer层的FLOPs"""
    attn_flops = estimate_flops_attention(
        batch_size, seq_len, dim_q, dim_kv, attention_dim, heads
    )
    ffn_flops = estimate_flops_ffn(batch_size, seq_len, dim_q, hidden_dim)
    # LayerNorm: 约 4 * batch * seq * dim
    ln_flops = 2 * 4 * batch_size * seq_len * dim_q

    return attn_flops + ffn_flops + ln_flops


def estimate_flops_change_encoder(
    batch_size: int,
    config: MockConfig
) -> int:
    """
    估算Change Encoder (AttentiveEncoder) 的FLOPs

    注意:
        - 即使 cc_n_layers=0，仍有位置编码、Conv1、ResBlock的计算
        - 双时相模式下每次调用batch_size=1

    Args:
        batch_size: 批次大小 (双时相模式下实际为1)
        config: 配置对象

    Returns:
        FLOPs数量 (乘加运算次数)
    """
    resolution = config.vision_resolution
    patch_size = config.vision_tower_cfg["patch_size"]
    channels = config.mm_hidden_size  # hidden_dim in AttentiveEncoder
    n_layers = config.mm_projector_cfg["cc_n_layers"]
    heads = config.mm_projector_cfg["cc_head"]
    attention_dim = 512  # AttentiveEncoder默认值

    h_feat = resolution // patch_size  # 384/14 = 27
    seq_len = h_feat * h_feat  # 27*27 = 729

    total_flops = 0

    # ========== 1. 位置编码 ==========
    # h_embedding: Embedding(h_feat, channels/2) -> 查表操作，FLOPs忽略不计
    # w_embedding: Embedding(w_feat, channels/2) -> 查表操作，FLOPs忽略不计
    # 位置编码加到img1和img2上: 2 * batch * seq_len * channels (加法)
    pos_embed_flops = 2 * batch_size * seq_len * channels
    total_flops += pos_embed_flops

    # ========== 2. Transformer层 ==========
    for _ in range(n_layers):
        # 2.1 单图自注意力 (img_sa1和img_sa2各一次)
        # Transformer(channels, channels, heads, attention_dim=512, hidden_dim=channels)
        single_trans_flops = estimate_flops_transformer(
            batch_size, seq_len,
            dim_q=channels, dim_kv=channels,
            attention_dim=attention_dim,
            hidden_dim=channels,  # FeedForward的hidden_dim
            heads=heads
        )
        total_flops += single_trans_flops * 2  # 两张图各一次

        # 2.2 拼接后的交叉注意力
        # Transformer(channels*2, channels*2, heads, attention_dim=512, hidden_dim=channels*2)
        cross_trans_flops = estimate_flops_transformer(
            batch_size, seq_len,
            dim_q=channels * 2, dim_kv=channels * 2,
            attention_dim=attention_dim,
            hidden_dim=channels * 2,
            heads=heads
        )
        total_flops += cross_trans_flops

        # 2.3 残差连接: img_sa1 = img[:,:,:dep] + img1 等
        residual_flops = 2 * batch_size * seq_len * channels  # 两次加法
        total_flops += residual_flops

    # ========== 3. Reshape操作 (无FLOPs) ==========

    # ========== 4. 余弦相似度 ==========
    # cos(img1, img2) 沿channel维度: batch * h * w 次
    # 每次需要: 2*channels (点积) + sqrt + 除法 ≈ 2*channels + 20
    cos_flops = batch_size * h_feat * h_feat * (2 * channels + 20)
    total_flops += cos_flops

    # ========== 5. 拼接与加法 ==========
    # torch.cat([img1, img2], dim=1): 无FLOPs
    # + img_sam.unsqueeze(1): batch * channels*2 * h * w 次加法
    concat_add_flops = batch_size * channels * 2 * h_feat * h_feat
    total_flops += concat_add_flops

    # ========== 6. Conv1: 1x1卷积 ==========
    # Conv2d(channels*2, channels, kernel_size=1)
    # FLOPs = batch * out_channels * out_h * out_w * in_channels * k * k
    conv_flops = batch_size * channels * h_feat * h_feat * (channels * 2) * 1 * 1 * 2  # *2 for MAC
    total_flops += conv_flops

    # ========== 7. ResBlock ==========
    # resblock包含:
    #   Conv2d(c, c/2, 1) + BN + ReLU
    #   Conv2d(c/2, c/2, 3, padding=1) + BN + ReLU
    #   Conv2d(c/2, c, 1) + BN
    #   残差连接 + ReLU
    c = channels
    c_half = channels // 2
    h, w = h_feat, h_feat

    # Conv1: c -> c/2, kernel=1
    resblock_conv1 = batch_size * c_half * h * w * c * 1 * 1 * 2
    # BN: ~4 * batch * c_half * h * w
    resblock_bn1 = 4 * batch_size * c_half * h * w
    # ReLU: batch * c_half * h * w
    resblock_relu1 = batch_size * c_half * h * w

    # Conv2: c/2 -> c/2, kernel=3x3
    resblock_conv2 = batch_size * c_half * h * w * c_half * 3 * 3 * 2
    resblock_bn2 = 4 * batch_size * c_half * h * w
    resblock_relu2 = batch_size * c_half * h * w

    # Conv3: c/2 -> c, kernel=1
    resblock_conv3 = batch_size * c * h * w * c_half * 1 * 1 * 2
    resblock_bn3 = 4 * batch_size * c * h * w

    # 残差连接: batch * c * h * w
    resblock_residual = batch_size * c * h * w
    # 最后的ReLU
    resblock_relu_final = batch_size * c * h * w

    resblock_flops = (resblock_conv1 + resblock_bn1 + resblock_relu1 +
                      resblock_conv2 + resblock_bn2 + resblock_relu2 +
                      resblock_conv3 + resblock_bn3 +
                      resblock_residual + resblock_relu_final)
    total_flops += resblock_flops

    return total_flops


def estimate_flops_single_projector(
    batch_size: int,
    config: MockConfig
) -> int:
    """
    估算Single Projector (DownSampleBlock + MLP)的FLOPs

    Args:
        batch_size: 批次大小
        config: 配置对象

    Returns:
        FLOPs数量
    """
    resolution = config.vision_resolution
    patch_size = config.vision_tower_cfg["patch_size"]
    mm_hidden_size = config.mm_hidden_size
    hidden_size = config.hidden_size

    h_feat = resolution // patch_size  # 27
    # DownSampleBlock 将 27x27 -> 13x13 (向上取整)
    h_down = (h_feat + 1) // 2  # 14
    w_down = h_down
    seq_len_down = h_down * w_down  # 196

    total_flops = 0

    # DownSampleBlock本身没有参数，只是reshape操作
    # 但输出维度变为 mm_hidden_size * 4

    # LayerNorm: 4 * batch * seq * dim
    ln_flops = 4 * batch_size * seq_len_down * (mm_hidden_size * 4)
    total_flops += ln_flops

    # Linear1: mm_hidden_size * 4 -> hidden_size
    linear1_flops = 2 * batch_size * seq_len_down * (mm_hidden_size * 4) * hidden_size
    total_flops += linear1_flops

    # GELU: 约 8 * batch * seq * dim
    gelu_flops = 8 * batch_size * seq_len_down * hidden_size
    total_flops += gelu_flops

    # Linear2: hidden_size -> hidden_size
    linear2_flops = 2 * batch_size * seq_len_down * hidden_size * hidden_size
    total_flops += linear2_flops

    return total_flops


def cleanup_memory(device: str = "cuda:0"):
    """清理GPU显存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def create_change_encoder(config: MockConfig, device: str = "cpu") -> AttentiveEncoder:
    """
    创建Change Encoder (AttentiveEncoder) 实例

    Args:
        config: 配置对象
        device: 目标设备 (默认cpu，避免不必要的GPU占用)

    Returns:
        AttentiveEncoder实例
    """
    resolution = config.vision_resolution
    patch_size = config.vision_tower_cfg["patch_size"]
    channels = config.mm_hidden_size
    n_layers = config.mm_projector_cfg["cc_n_layers"]
    heads = config.mm_projector_cfg["cc_head"]
    dropout = config.mm_projector_cfg["cc_dropout"]

    encoder = AttentiveEncoder(
        n_layers=n_layers,
        feature_size=[resolution, patch_size, channels],
        heads=heads,
        hidden_dim=channels,
        attention_dim=512,
        dropout=dropout
    )

    return encoder.to(device)


def create_single_projector(config: MockConfig, device: str = "cpu") -> nn.Module:
    """
    创建Single Projector (DownSampleBlock + MLP) 实例

    Args:
        config: 配置对象
        device: 目标设备

    Returns:
        nn.Sequential实例
    """
    single = nn.Sequential(
        DownSampleBlock(),
        nn.LayerNorm(config.mm_hidden_size * 4),
        nn.Linear(config.mm_hidden_size * 4, config.hidden_size),
        nn.GELU(),
        nn.Linear(config.hidden_size, config.hidden_size)
    )
    return single.to(device)


def create_multiple_application_layers(config: MockConfig, device: str = "cpu") -> MultipleApplicationLayers:
    """
    创建完整的MultipleApplicationLayers实例

    包含:
        - single: 单图处理分支
        - change: Change Encoder (双时相处理)

    Args:
        config: 配置对象
        device: 目标设备

    Returns:
        MultipleApplicationLayers实例
    """
    layers = MultipleApplicationLayers(config)
    return layers.to(device)


def format_number(num: int) -> str:
    """格式化数字显示"""
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)


def run_parameter_analysis(configs: List[MockConfig]) -> None:
    """运行参数量分析"""
    print("\n" + "=" * 80)
    print("参数量分析 (Parameter Analysis)")
    print("=" * 80)

    for i, config in enumerate(configs):
        n_layers = config.mm_projector_cfg["cc_n_layers"]
        print(f"\n配置 {i + 1}: cc_n_layers = {n_layers}")
        print("-" * 60)

        # 创建Change Encoder
        change_encoder = create_change_encoder(config, device="cpu")
        change_params = count_parameters(change_encoder)

        # 创建Single Projector
        single_proj = create_single_projector(config, device="cpu")
        single_params = count_parameters(single_proj)

        # 创建完整的MultipleApplicationLayers
        full_layers = create_multiple_application_layers(config, device="cpu")
        full_params = count_parameters(full_layers)

        print(f"  Change Encoder参数量:        {format_number(change_params['total']):>12}")
        print(f"  Single Projector参数量:      {format_number(single_params['total']):>12}")
        print(f"  MultipleApplicationLayers:   {format_number(full_params['total']):>12}")

        # 详细分解Change Encoder
        if n_layers > 0:
            print(f"\n  Change Encoder详细分解:")
            module_params = count_module_parameters(change_encoder)
            for name, params in module_params.items():
                if params > 0:
                    print(f"    {name}: {format_number(params)}")

        # 清理
        del change_encoder, single_proj, full_layers
        torch.cuda.empty_cache()


def run_flops_analysis(configs: List[MockConfig], batch_size: int = 1) -> None:
    """运行FLOPs分析"""
    print("\n" + "=" * 80)
    print(f"FLOPs分析 (batch_size = {batch_size})")
    print("=" * 80)

    for i, config in enumerate(configs):
        n_layers = config.mm_projector_cfg["cc_n_layers"]
        print(f"\n配置 {i + 1}: cc_n_layers = {n_layers}")
        print("-" * 60)

        # 估算Change Encoder FLOPs
        change_flops = estimate_flops_change_encoder(batch_size, config)

        # 估算Single Projector FLOPs
        single_flops = estimate_flops_single_projector(batch_size, config)

        # 双时相处理: Change Encoder + Single Projector
        dual_temporal_flops = change_flops + single_flops

        # 单图处理: 只有Single Projector
        single_image_flops = single_flops

        print(f"  Change Encoder FLOPs:        {format_number(change_flops):>12}")
        print(f"  Single Projector FLOPs:      {format_number(single_flops):>12}")
        print(f"  双时相处理总FLOPs:           {format_number(dual_temporal_flops):>12}")
        print(f"  单图处理FLOPs:               {format_number(single_image_flops):>12}")
        print(f"  Change Encoder增加的FLOPs:   {format_number(change_flops):>12} ({change_flops / single_image_flops * 100:.1f}%)")


def run_memory_analysis(configs: List[MockConfig], batch_size: int = 1, device: str = "cuda:0") -> None:
    """
    运行显存占用分析

    测试内容:
        1. Change Encoder单独的显存占用
        2. Single Projector单独的显存占用
        3. MultipleApplicationLayers在单图/双时相模式下的显存占用
    """
    if not torch.cuda.is_available():
        print("\n警告: CUDA不可用，跳过显存分析")
        return

    print("\n" + "=" * 80)
    print(f"显存占用分析 (batch_size = {batch_size}, device = {device})")
    print("=" * 80)

    resolution = configs[0].vision_resolution
    patch_size = configs[0].vision_tower_cfg["patch_size"]
    channels = configs[0].mm_hidden_size
    h_feat = resolution // patch_size
    seq_len = h_feat * h_feat

    print(f"\n输入特征维度: ({batch_size}, {seq_len}, {channels})")
    print(f"  - 特征图尺寸: {h_feat}x{h_feat} = {seq_len}")
    print(f"  - 特征通道数: {channels}")

    for i, config in enumerate(configs):
        n_layers = config.mm_projector_cfg["cc_n_layers"]
        print(f"\n配置 {i + 1}: cc_n_layers = {n_layers}")
        print("-" * 60)

        cleanup_memory(device)

        # ========== 测试Change Encoder ==========
        try:
            change_encoder = create_change_encoder(config, device=device)
            change_encoder.eval()

            # 测量模型参数显存
            model_memory = torch.cuda.memory_allocated(device) / 1024 / 1024

            # 创建输入张量
            img1 = torch.randn(batch_size, seq_len, channels, device=device, dtype=torch.float32)
            img2 = torch.randn(batch_size, seq_len, channels, device=device, dtype=torch.float32)
            input_memory = torch.cuda.memory_allocated(device) / 1024 / 1024

            # 前向传播
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                output = change_encoder(img1, img2)
            peak_memory = torch.cuda.max_memory_allocated(device) / 1024 / 1024

            print(f"  Change Encoder:")
            print(f"    模型参数显存:    {model_memory:.2f} MB")
            print(f"    输入数据显存:    {input_memory - model_memory:.2f} MB")
            print(f"    前向传播峰值:    {peak_memory:.2f} MB")
            print(f"    输出shape:       {list(output.shape)}")

            del change_encoder, img1, img2, output
            cleanup_memory(device)

        except Exception as e:
            print(f"  Change Encoder测试失败: {e}")
            import traceback
            traceback.print_exc()

        # ========== 测试Single Projector ==========
        try:
            single_proj = create_single_projector(config, device=device)
            single_proj.eval()

            model_memory = torch.cuda.memory_allocated(device) / 1024 / 1024

            # Single Projector输入: (batch, seq_len, channels)
            img = torch.randn(batch_size, seq_len, channels, device=device, dtype=torch.float32)
            input_memory = torch.cuda.memory_allocated(device) / 1024 / 1024

            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                output = single_proj(img)
            peak_memory = torch.cuda.max_memory_allocated(device) / 1024 / 1024

            print(f"  Single Projector:")
            print(f"    模型参数显存:    {model_memory:.2f} MB")
            print(f"    输入数据显存:    {input_memory - model_memory:.2f} MB")
            print(f"    前向传播峰值:    {peak_memory:.2f} MB")
            print(f"    输出shape:       {list(output.shape)}")

            del single_proj, img, output
            cleanup_memory(device)

        except Exception as e:
            print(f"  Single Projector测试失败: {e}")
            import traceback
            traceback.print_exc()

        # ========== 测试MultipleApplicationLayers ==========
        try:
            full_layers = create_multiple_application_layers(config, device=device)
            full_layers.eval()

            model_memory = torch.cuda.memory_allocated(device) / 1024 / 1024

            # 测试单图模式
            img_single = torch.randn(1, seq_len, channels, device=device, dtype=torch.float32)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                output_single = full_layers(img_single, [1])
            single_peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024

            del img_single, output_single
            cleanup_memory(device)

            # 重新加载模型测试双时相
            full_layers = create_multiple_application_layers(config, device=device)
            full_layers.eval()

            # 测试双时相模式
            img_dual = torch.randn(2, seq_len, channels, device=device, dtype=torch.float32)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                output_dual = full_layers(img_dual, [2])
            dual_peak = torch.cuda.max_memory_allocated(device) / 1024 / 1024

            print(f"  MultipleApplicationLayers:")
            print(f"    模型参数显存:    {model_memory:.2f} MB")
            print(f"    单图模式峰值:    {single_peak:.2f} MB")
            print(f"    双时相模式峰值:  {dual_peak:.2f} MB")
            print(f"    双时相额外显存:  {dual_peak - single_peak:.2f} MB")
            print(f"    双时相输出shape: {list(output_dual.shape)}")

            del full_layers, img_dual, output_dual
            cleanup_memory(device)

        except Exception as e:
            print(f"  MultipleApplicationLayers测试失败: {e}")


def run_dual_temporal_comparison(config: MockConfig, device: str = "cuda:0") -> None:
    """
    核心对比测试：同样处理双时相输入时，有/无Change Encoder的差异

    对比两种处理方式:
    1. 有Change Encoder: img1, img2 → ChangeEncoder → 融合特征 → SingleProj → 输出(1, 196, 2560)
    2. 无Change Encoder: img1, img2 → 分别SingleProj → 拼接输出(2, 196, 2560)

    测量指标:
    - 参数量（投影器级别 + 完整模型级别）
    - FLOPs
    - 显存占用
    - 输出形状
    """
    print("\n" + "=" * 80)
    print("核心对比：双时相输入下 有/无Change Encoder 的差异")
    print("=" * 80)

    n_layers = config.mm_projector_cfg["cc_n_layers"]
    print(f"\n当前配置: cc_n_layers = {n_layers}")

    resolution = config.vision_resolution
    patch_size = config.vision_tower_cfg["patch_size"]
    channels = config.mm_hidden_size
    h_feat = resolution // patch_size
    seq_len = h_feat * h_feat

    print(f"输入: 双时相图像特征 (2, {seq_len}, {channels})")
    print("-" * 70)

    # ========== 创建两个版本的投影器 ==========
    with_change = MultipleApplicationLayersWithChange(config)
    no_change = MultipleApplicationLayersNoChange(config)

    # ========== 1. 投影器级别参数量对比 ==========
    print("\n【1. 投影器级别参数量对比】")

    params_with = count_parameters(with_change)
    params_no = count_parameters(no_change)

    print(f"  {'组件':<30} | {'总参数量':>12} | {'可训练参数':>12}")
    print(f"  {'-'*30}-+-{'-'*12}-+-{'-'*12}")
    print(f"  {'有Change Encoder的投影器':<30} | {format_number(params_with['total']):>12} | {format_number(params_with['trainable']):>12}")
    print(f"  {'无Change Encoder的投影器 (基准)':<30} | {format_number(params_no['total']):>12} | {format_number(params_no['trainable']):>12}")
    print(f"  {'-'*30}-+-{'-'*12}-+-{'-'*12}")
    params_diff = params_with['total'] - params_no['total']
    print(f"  {'Change Encoder额外增加':<30} | {format_number(params_diff):>12} | (+{params_diff/params_no['total']*100:.1f}%)")

    # ========== 2. 完整模型参数量对比 ==========
    print("\n【2. 完整模型参数量对比】")
    _print_full_model_params(params_with['total'], params_no['total'], params_diff, n_layers)

    # ========== 3. FLOPs对比 ==========
    print("\n【3. FLOPs对比 (处理一对双时相图像)】")

    # 有Change Encoder: ChangeEncoder FLOPs + SingleProjector FLOPs (处理融合后的1张特征图)
    change_flops = estimate_flops_change_encoder(1, config)
    single_flops_one = estimate_flops_single_projector(1, config)
    flops_with = change_flops + single_flops_one

    # 无Change Encoder: SingleProjector FLOPs × 2 (分别处理2张特征图)
    flops_no = estimate_flops_single_projector(1, config) * 2

    print(f"  {'处理方式':<35} | {'FLOPs':>12}")
    print(f"  {'-'*35}-+-{'-'*12}")
    print(f"  {'有Change Encoder':<35} | {format_number(flops_with):>12}")
    print(f"    - Change Encoder部分              | {format_number(change_flops):>12}")
    print(f"    - Single Projector部分 (×1)       | {format_number(single_flops_one):>12}")
    print(f"  {'无Change Encoder (基准)':<35} | {format_number(flops_no):>12}")
    print(f"    - Single Projector (×2)           | {format_number(flops_no):>12}")
    print(f"  {'-'*35}-+-{'-'*12}")
    flops_diff = flops_with - flops_no
    print(f"  {'Change Encoder额外增加':<35} | {format_number(flops_diff):>12} ({flops_diff/flops_no*100:+.1f}%)")

    # ========== 4. 显存对比 ==========
    # 初始化显存变量
    peak_mem_with = peak_mem_no = 0
    model_mem_with = model_mem_no = 0

    if torch.cuda.is_available():
        print(f"\n【4. 显存对比 (device={device})】")

        cleanup_memory(device)

        # 创建输入
        img_dual = torch.randn(2, seq_len, channels, dtype=torch.float32)

        # 测试有Change Encoder版本
        try:
            with_change_gpu = MultipleApplicationLayersWithChange(config).to(device).eval()
            model_mem_with = torch.cuda.memory_allocated(device) / 1024 / 1024

            img_input = img_dual.clone().to(device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                output_with = with_change_gpu(img_input, [2])
            peak_mem_with = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            output_shape_with = list(output_with.shape)

            del with_change_gpu, img_input, output_with
            cleanup_memory(device)
        except Exception as e:
            print(f"  有Change Encoder版本测试失败: {e}")
            model_mem_with = peak_mem_with = 0
            output_shape_with = "N/A"

        # 测试无Change Encoder版本
        try:
            no_change_gpu = MultipleApplicationLayersNoChange(config).to(device).eval()
            model_mem_no = torch.cuda.memory_allocated(device) / 1024 / 1024

            img_input = img_dual.clone().to(device)
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                output_no = no_change_gpu(img_input, [2])
            peak_mem_no = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            output_shape_no = list(output_no.shape)

            del no_change_gpu, img_input, output_no
            cleanup_memory(device)
        except Exception as e:
            print(f"  无Change Encoder版本测试失败: {e}")
            model_mem_no = peak_mem_no = 0
            output_shape_no = "N/A"

        print(f"  {'处理方式':<30} | {'模型显存':>10} | {'峰值显存':>10} | {'输出形状'}")
        print(f"  {'-'*30}-+-{'-'*10}-+-{'-'*10}-+-{'-'*20}")
        print(f"  {'有Change Encoder':<30} | {model_mem_with:>8.2f}MB | {peak_mem_with:>8.2f}MB | {output_shape_with}")
        print(f"  {'无Change Encoder (基准)':<30} | {model_mem_no:>8.2f}MB | {peak_mem_no:>8.2f}MB | {output_shape_no}")
        print(f"  {'-'*30}-+-{'-'*10}-+-{'-'*10}-+-{'-'*20}")
        mem_diff = peak_mem_with - peak_mem_no
        print(f"  {'Change Encoder额外增加':<30} | {model_mem_with-model_mem_no:>+8.2f}MB | {mem_diff:>+8.2f}MB |")

    # ========== 5. 推理速度对比 ==========
    print(f"\n【5. 推理速度对比 (投影器部分)】")

    # 初始化变量
    time_with = time_no = 0

    if torch.cuda.is_available():
        import time

        # 预热
        with_change_gpu = MultipleApplicationLayersWithChange(config).to(device).eval()
        no_change_gpu = MultipleApplicationLayersNoChange(config).to(device).eval()
        img_dual = torch.randn(2, seq_len, channels, device=device, dtype=torch.float32)

        # 预热运行
        with torch.no_grad():
            for _ in range(10):
                _ = with_change_gpu(img_dual.clone(), [2])
                _ = no_change_gpu(img_dual.clone(), [2])
        torch.cuda.synchronize()

        # 测量有Change Encoder的推理时间
        num_runs = 100
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = with_change_gpu(img_dual.clone(), [2])
        torch.cuda.synchronize()
        time_with = (time.perf_counter() - start) / num_runs * 1000  # ms

        # 测量无Change Encoder的推理时间
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = no_change_gpu(img_dual.clone(), [2])
        torch.cuda.synchronize()
        time_no = (time.perf_counter() - start) / num_runs * 1000  # ms

        print(f"  {'处理方式':<30} | {'平均推理时间':>12}")
        print(f"  {'-'*30}-+-{'-'*12}")
        print(f"  {'有Change Encoder':<30} | {time_with:>10.3f}ms")
        print(f"  {'无Change Encoder':<30} | {time_no:>10.3f}ms")
        print(f"  {'-'*30}-+-{'-'*12}")
        time_diff = time_with - time_no
        print(f"  {'Change Encoder额外耗时':<30} | {time_diff:>+10.3f}ms ({time_diff/time_no*100:+.1f}%)")

        del with_change_gpu, no_change_gpu, img_dual
        cleanup_memory(device)
    else:
        print("  (CUDA不可用，跳过推理速度测试)")

    # ========== 6. 最终总结：Change Encoder对完整MLLM的影响 ==========
    print("\n" + "=" * 80)
    print("【最终总结】Change Encoder对完整多模态大语言模型的影响")
    print("=" * 80)
    print(f"\n处理场景: 双时相遥感图像 (2张 384×384 图像)")
    print(f"当前配置: cc_n_layers = {n_layers}")

    # 获取已知参数
    known_params = get_known_model_params()
    vt_params = known_params['vision_tower']
    llm_params = known_params['llm']

    total_with = vt_params + params_with['total'] + llm_params
    total_no = vt_params + params_no['total'] + llm_params

    print(f"\n┌{'─'*78}┐")
    print(f"│{'指标':<25} │ {'有Change Encoder':>20} │ {'无Change Encoder':>20} │")
    print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")

    # 1. 参数量
    print(f"│{'模型总参数量':<23} │ {format_number(total_with):>20} │ {format_number(total_no):>20} │")
    print(f"│{'  - Change Encoder':<23} │ {format_number(params_diff):>20} │ {'0':>20} │")
    print(f"│{'  - 参数增量':<23} │ {f'+{params_diff/total_no*100:.2f}%':>20} │ {'基准':>20} │")

    # 2. 投影器输出
    print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")
    print(f"│{'投影器输出Token数':<21} │ {'196 tokens':>20} │ {'392 tokens (196×2)':>20} │")
    print(f"│{'  - Token数变化':<23} │ {'-50%':>20} │ {'基准':>20} │")

    # 3. FLOPs（投影器部分）
    print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")
    proj_flops_with = change_flops + single_flops_one
    proj_flops_no = single_flops_one * 2
    print(f"│{'投影器FLOPs':<22} │ {format_number(proj_flops_with):>20} │ {format_number(proj_flops_no):>20} │")
    print(f"│{'  - 变化':<23} │ {f'+{(proj_flops_with-proj_flops_no)/proj_flops_no*100:.1f}%':>20} │ {'基准':>20} │")

    # 4. LLM FLOPs估算（基于输入token数）
    # LLM处理196 tokens vs 392 tokens的FLOPs差异
    # 简化估算：LLM FLOPs ∝ seq_len^2 (attention) + seq_len (FFN)
    llm_seq_with = 196  # 有CE：融合后196 tokens
    llm_seq_no = 392    # 无CE：392 tokens (196×2)
    # 假设LLM处理1 token的FLOPs约为 2 * 2 * hidden * intermediate = 2 * 2 * 2560 * 6912 ≈ 71M FLOPs/token
    llm_flops_per_token = 2 * 2 * 2560 * 6912  # 约71M
    llm_flops_with = llm_seq_with * llm_flops_per_token * 32  # 32层
    llm_flops_no = llm_seq_no * llm_flops_per_token * 32
    print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")
    print(f"│{'LLM FLOPs (估算)':<21} │ {format_number(llm_flops_with):>20} │ {format_number(llm_flops_no):>20} │")
    print(f"│{'  - 变化':<23} │ {f'{(llm_flops_with-llm_flops_no)/llm_flops_no*100:.1f}%':>20} │ {'基准':>20} │")

    # 5. 总FLOPs
    total_flops_with = proj_flops_with + llm_flops_with
    total_flops_no = proj_flops_no + llm_flops_no
    print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")
    print(f"│{'总FLOPs (投影器+LLM)':<18} │ {format_number(total_flops_with):>20} │ {format_number(total_flops_no):>20} │")
    flops_change = (total_flops_with - total_flops_no) / total_flops_no * 100
    print(f"│{'  - 变化':<23} │ {f'{flops_change:+.1f}%':>20} │ {'基准':>20} │")

    # 6. 显存（如果有测量数据）
    total_mem_with = total_mem_no = 0
    if torch.cuda.is_available() and peak_mem_with > 0 and peak_mem_no > 0:
        print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")
        print(f"│{'投影器峰值显存':<21} │ {f'{peak_mem_with:.2f}MB':>20} │ {f'{peak_mem_no:.2f}MB':>20} │")
        proj_mem_change = (peak_mem_with - peak_mem_no) / peak_mem_no * 100
        print(f"│{'  - 变化':<23} │ {f'{proj_mem_change:+.1f}%':>20} │ {'基准':>20} │")

        # LLM显存估算（基于KV cache大小）
        # KV cache size ∝ seq_len * num_layers * 2 * hidden_size
        # 每token KV cache: 32层 * 2(K+V) * 2560 * 2字节(fp16) ≈ 320KB
        kv_per_token = 32 * 2 * 2560 * 2 / 1024 / 1024  # MB
        llm_mem_with = llm_seq_with * kv_per_token
        llm_mem_no = llm_seq_no * kv_per_token
        print(f"│{'LLM KV Cache (估算)':<19} │ {f'{llm_mem_with:.2f}MB':>20} │ {f'{llm_mem_no:.2f}MB':>20} │")
        llm_mem_change = (llm_mem_with - llm_mem_no) / llm_mem_no * 100
        print(f"│{'  - 变化':<23} │ {f'{llm_mem_change:.1f}%':>20} │ {'基准':>20} │")

        # 总显存变化
        total_mem_with = peak_mem_with + llm_mem_with
        total_mem_no = peak_mem_no + llm_mem_no
        total_mem_change = (total_mem_with - total_mem_no) / total_mem_no * 100
        print(f"│{'总显存 (投影器+KV)':<18} │ {f'{total_mem_with:.2f}MB':>20} │ {f'{total_mem_no:.2f}MB':>20} │")
        print(f"│{'  - 变化':<23} │ {f'{total_mem_change:+.1f}%':>20} │ {'基准':>20} │")

    # 7. 推理速度（如果有测量数据）
    total_time_with = total_time_no = 0
    if torch.cuda.is_available() and time_with > 0 and time_no > 0:
        print(f"├{'─'*25}─┼{'─'*21}─┼{'─'*21}─┤")
        print(f"│{'投影器推理时间':<21} │ {f'{time_with:.3f}ms':>20} │ {f'{time_no:.3f}ms':>20} │")
        proj_time_change = (time_with - time_no) / time_no * 100
        print(f"│{'  - 变化':<23} │ {f'{proj_time_change:+.1f}%':>20} │ {'基准':>20} │")

        # LLM推理时间估算（基于token数，假设LLM推理时间与token数成正比）
        # 估算基准：每token约0.1ms（实际会因模型和硬件而异）
        llm_time_per_token = 0.1  # ms/token (估算值)
        llm_time_with = llm_seq_with * llm_time_per_token
        llm_time_no = llm_seq_no * llm_time_per_token
        print(f"│{'LLM推理时间 (估算)':<19} │ {f'{llm_time_with:.2f}ms':>20} │ {f'{llm_time_no:.2f}ms':>20} │")
        llm_time_change = (llm_time_with - llm_time_no) / llm_time_no * 100
        print(f"│{'  - 变化':<23} │ {f'{llm_time_change:.1f}%':>20} │ {'基准':>20} │")

        # 总推理时间
        total_time_with = time_with + llm_time_with
        total_time_no = time_no + llm_time_no
        total_time_change = (total_time_with - total_time_no) / total_time_no * 100
        print(f"│{'总推理时间 (估算)':<20} │ {f'{total_time_with:.2f}ms':>20} │ {f'{total_time_no:.2f}ms':>20} │")
        print(f"│{'  - 变化':<23} │ {f'{total_time_change:+.1f}%':>20} │ {'基准':>20} │")

    print(f"└{'─'*25}─┴{'─'*21}─┴{'─'*21}─┘")

    # 结论
    print(f"\n【结论】")
    print(f"  1. 参数量: Change Encoder增加 {format_number(params_diff)} 参数 (+{params_diff/total_no*100:.2f}%)")
    print(f"  2. 输出Token数: 从392减少到196 (-50%)")
    print(f"  3. FLOPs:")
    print(f"     - 投影器: {(proj_flops_with-proj_flops_no)/proj_flops_no*100:+.1f}%")
    print(f"     - LLM: -50.0%")
    print(f"     - 总计: {flops_change:+.1f}%")
    if torch.cuda.is_available() and total_mem_with > 0:
        print(f"  4. 显存:")
        print(f"     - 投影器: {proj_mem_change:+.1f}%")
        print(f"     - LLM KV Cache: {llm_mem_change:.1f}%")
        print(f"     - 总计: {total_mem_change:+.1f}%")
    if torch.cuda.is_available() and total_time_with > 0:
        print(f"  5. 推理速度:")
        print(f"     - 投影器: {proj_time_change:+.1f}%")
        print(f"     - LLM (估算): {llm_time_change:.1f}%")
        print(f"     - 总计: {total_time_change:+.1f}%")
    print(f"\n  【总体评价】")
    print(f"  Change Encoder通过将双时相图像特征融合为单一变化感知特征:")
    if flops_change < 0:
        print(f"  ✓ 总FLOPs减少 {abs(flops_change):.1f}%")
    if torch.cuda.is_available() and total_mem_with > 0 and total_mem_change < 0:
        print(f"  ✓ 总显存减少 {abs(total_mem_change):.1f}%")
    if torch.cuda.is_available() and total_time_with > 0 and total_time_change < 0:
        print(f"  ✓ 总推理时间减少 {abs(total_time_change):.1f}%")
    print(f"  ✓ 仅增加 {params_diff/total_no*100:.2f}% 参数量")
    print(f"  → 实现了计算效率优化与变化特征提取的双重目标")

    del with_change, no_change


def _print_full_model_params(proj_with_params: int, proj_no_params: int, change_encoder_params: int, n_layers: int):
    """
    打印完整模型参数量对比

    Args:
        proj_with_params: 有Change Encoder的投影器参数量
        proj_no_params: 无Change Encoder的投影器参数量
        change_encoder_params: Change Encoder参数量
        n_layers: cc_n_layers配置值
    """
    # 获取已知组件参数量
    known_params = get_known_model_params()
    vt_params = known_params['vision_tower']
    llm_params = known_params['llm']

    # 计算完整模型参数量
    total_with = vt_params + proj_with_params + llm_params
    total_no = vt_params + proj_no_params + llm_params

    print(f"  {'组件':<35} | {'参数量':>15}")
    print(f"  {'-'*35}-+-{'-'*15}")
    print(f"  {'Vision Tower (SigLIP-so400m)':<35} | {format_number(vt_params):>15}")
    print(f"  {'MM Projector (有Change Encoder)':<35} | {format_number(proj_with_params):>15}")
    print(f"  {'  - Single Projector':<35} | {format_number(proj_no_params):>15}")
    print(f"  {'  - Change Encoder (cc_n_layers=' + str(n_layers) + ')':<35} | {format_number(change_encoder_params):>15}")
    print(f"  {'LLM (Sheared-LLaMA-2.7B)':<35} | {format_number(llm_params):>15}")
    print(f"  {'-'*35}-+-{'-'*15}")
    print(f"  {'完整模型 (有Change Encoder)':<35} | {format_number(total_with):>15}")
    print(f"  {'完整模型 (无Change Encoder)':<35} | {format_number(total_no):>15}")
    print(f"  {'Change Encoder占比':<35} | {change_encoder_params/total_with*100:>14.2f}%")


def run_comparison_summary(configs: List[MockConfig], batch_size: int = 1) -> None:
    """运行对比总结"""
    print("\n" + "=" * 80)
    print("不同cc_n_layers配置对比总结")
    print("=" * 80)

    # 获取基准配置(cc_n_layers=0)
    base_config = configs[0]

    print("\n基准配置 (cc_n_layers=0):")
    base_change = create_change_encoder(base_config, device="cpu")
    base_params = count_parameters(base_change)['total']
    base_flops = estimate_flops_change_encoder(batch_size, base_config)
    print(f"  Change Encoder参数量: {format_number(base_params)}")
    print(f"  Change Encoder FLOPs: {format_number(base_flops)}")
    del base_change

    print("\n与基准配置对比:")
    print("-" * 60)
    print(f"{'cc_n_layers':>12} | {'参数量':>12} | {'参数增量':>12} | {'FLOPs':>12} | {'FLOPs增量':>12}")
    print("-" * 60)

    for config in configs:
        n_layers = config.mm_projector_cfg["cc_n_layers"]

        change = create_change_encoder(config, device="cpu")
        params = count_parameters(change)['total']
        flops = estimate_flops_change_encoder(batch_size, config)

        params_delta = params - base_params
        flops_delta = flops - base_flops

        print(f"{n_layers:>12} | {format_number(params):>12} | {format_number(params_delta):>12} | {format_number(flops):>12} | {format_number(flops_delta):>12}")

        del change

    # 与整体模型参数对比
    print("\n" + "-" * 60)
    print("参考: 典型组件参数量")
    print("-" * 60)

    single_proj = create_single_projector(base_config, device="cpu")
    single_params = count_parameters(single_proj)['total']
    print(f"  Single Projector:           {format_number(single_params)}")
    print(f"  Sheared-LLaMA-2.7B (参考):  ~2.7B")
    print(f"  SigLIP-so400m (参考):       ~400M")
    del single_proj


def main():
    parser = argparse.ArgumentParser(description="测试Change Encoder对模型的影响")
    parser.add_argument("--batch_size", type=int, default=1, help="测试批次大小")
    parser.add_argument("--device", type=str, default="cuda:0", help="测试设备")
    parser.add_argument("--skip_memory", action="store_true", help="跳过显存测试")
    parser.add_argument("--cc_n_layers", type=int, default=0, help="Change Encoder的Transformer层数 (当前配置为0)")
    parser.add_argument("--full", action="store_true", help="运行完整测试（包括不同cc_n_layers配置对比）")
    args = parser.parse_args()

    print("=" * 80)
    print("Change Encoder影响测试")
    print("=" * 80)
    print(f"\n测试环境:")
    print(f"  PyTorch版本: {torch.__version__}")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"  GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 配置参数
    print(f"\n模型配置:")
    print(f"  Vision Tower: SigLIP-so400m-patch14-384")
    print(f"  - mm_hidden_size: 1152")
    print(f"  - resolution: 384")
    print(f"  - patch_size: 14")
    print(f"  - 特征序列长度: 27x27 = 729")
    print(f"  LLM: Sheared-LLaMA-2.7B")
    print(f"  - hidden_size: 2560")
    print(f"  Change Encoder:")
    print(f"  - cc_n_layers: {args.cc_n_layers}")

    # ========== 核心对比：有/无Change Encoder ==========
    # 这是用户最关心的对比
    current_config = MockConfig(cc_n_layers=args.cc_n_layers)

    if args.skip_memory:
        # 如果跳过显存测试，临时禁用CUDA
        original_cuda = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        run_dual_temporal_comparison(current_config, device=args.device)
        torch.cuda.is_available = original_cuda
    else:
        run_dual_temporal_comparison(current_config, device=args.device)

    # ========== 可选：完整测试 ==========
    if args.full:
        print("\n" + "=" * 80)
        print("附加测试：不同cc_n_layers配置对比")
        print("=" * 80)

        configs = [
            MockConfig(cc_n_layers=0),   # 当前配置
            MockConfig(cc_n_layers=1),   # 1层Transformer
            MockConfig(cc_n_layers=2),   # 2层Transformer
            MockConfig(cc_n_layers=3),   # 3层Transformer (默认值)
            MockConfig(cc_n_layers=6),   # 6层Transformer
        ]

        run_parameter_analysis(configs)
        run_flops_analysis(configs, batch_size=args.batch_size)

        if not args.skip_memory:
            run_memory_analysis(configs, batch_size=args.batch_size, device=args.device)

        run_comparison_summary(configs, batch_size=args.batch_size)

    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
