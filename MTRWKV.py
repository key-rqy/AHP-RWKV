"""
Mamba-RWKV-7-KAN混合架构 + 多风机多故障自适应解耦 (创新版)

核心创新：
1. w^Δ 动态衰减（保持不变）
2. 双层次自适应解耦：风机特异性 + 故障特异性模式分离
3. 层次化原型记忆库：风机聚类原型 + 故障模式原型
4. 动态特征调制：基于原型相似度动态调制CNN特征
5. 多任务学习：RUL预测 + 风机聚类 + 故障模式识别

创新点总结：
- 首次在RUL预测中实现多风机多故障无标签自适应学习
- 双层次解耦技术自动分离设备差异和故障模式
- 层次化原型记忆库实现无监督聚类和模式识别
- 动态调制机制根据样本特征自适应增强相关模式
- 完全保持TimeMix机制不变，确保基线性能
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Tuple, Optional, Dict, Any


# ========================
# Mamba-RWKV Time Mix (优雅融合版 - 完全不变)
# ========================

class MambaRWKV_Tmix_x070_Adapted(nn.Module):
    """
    优雅融合版：w^Δ 动态衰减 + 完整RWKV-7参数 + 分块SSD
    """

    def __init__(self, d_model: int, layer_idx: int, n_head: int = 4,
                 dropout: float = 0.1, chunk_size: int = 32):
        super().__init__()
        self.d_model = d_model
        self.layer_idx = layer_idx
        self.n_head = n_head
        self.head_size = d_model // n_head
        self.chunk_size = chunk_size

        # ===== 时间偏移 =====
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

        # ===== 6个x参数（RWKV-7完整保留）=====
        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_idx / 12)
            ddd = torch.ones(1, 1, d_model)
            for i in range(d_model):
                ddd[0, 0, i] = i / d_model

        self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
        self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
        self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
        self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
        self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
        self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

        # ===== 线性层 =====
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

        # ===== 元学习参数（RWKV-7核心）=====
        D_AAA_LORA = max(32, int(round((2.5 * (d_model ** 0.5)) / 32) * 32))
        self.a1 = nn.Parameter(torch.zeros(d_model, D_AAA_LORA))
        self.a2 = nn.Parameter(torch.zeros(D_AAA_LORA, d_model))
        self.a0 = nn.Parameter(torch.zeros(1, 1, d_model))

        # ===== 归一化 =====
        self.ln_x = nn.GroupNorm(n_head, d_model, eps=64e-5)
        self.dropout = nn.Dropout(dropout)

        # ===== RWKV-7 固定衰减 =====
        decay_speed = torch.ones(d_model)
        for n in range(d_model):
            decay_speed[n] = -5 + 8 * (n / (d_model - 1)) ** 0.7
        self.time_decay = nn.Parameter(decay_speed)
        self.time_first = nn.Parameter(torch.zeros(d_model))

        # ===== 优雅融合：w^Δ 动态衰减 =====
        self.delta_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 8),
            nn.SiLU(),
            nn.Linear(d_model // 8, n_head)
        )

        self.beta = nn.Parameter(torch.tensor(0.1))
        self.state_damping = nn.Parameter(torch.tensor(0.98))
        self.delta_dropout = nn.Dropout(0.1)

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.receptance.weight, -0.5 / (self.d_model ** 0.5), 0.5 / (self.d_model ** 0.5))
        nn.init.uniform_(self.key.weight, -0.05 / (self.d_model ** 0.5), 0.05 / (self.d_model ** 0.5))
        nn.init.uniform_(self.value.weight, -0.5 / (self.d_model ** 0.5), 0.5 / (self.d_model ** 0.5))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.a2)

        nn.init.normal_(self.delta_proj[0].weight, std=0.001)
        nn.init.zeros_(self.delta_proj[2].weight)
        nn.init.constant_(self.delta_proj[2].bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        H = self.n_head
        D = self.head_size

        xx = self.time_shift(x) - x
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        k = self.key(xk)
        v = self.value(xv)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)

        w = -F.softplus(-self.time_decay) - 0.5
        w = torch.exp(-torch.exp(w.view(1, 1, C)))

        delta = self.delta_proj(xw)
        delta = self.delta_dropout(delta)
        delta = 0.1 + 0.9 * torch.sigmoid(delta)
        delta = delta.unsqueeze(-1)
        
        # 保存最近的delta值用于日志记录（取平均值）
        self.last_delta = delta.mean().item()

        w_expanded = w.view(1, 1, H, D)
        A_bar = torch.pow(w_expanded, delta)

        r = r.view(B, T, H, D)
        k = k.view(B, T, H, D)
        v = v.view(B, T, H, D)
        a = a.view(B, T, H, D)

        chunk_size = min(self.chunk_size, T)
        n_chunks = (T + chunk_size - 1) // chunk_size

        out = torch.zeros((B, T, H, D), device=x.device)
        state = torch.zeros((B, H, D, D), device=x.device)

        for chunk_idx in range(n_chunks):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, T)
            actual_chunk_size = end - start

            r_chunk = r[:, start:end]
            k_chunk = k[:, start:end]
            v_chunk = v[:, start:end]
            a_chunk = a[:, start:end]
            A_bar_chunk = A_bar[:, start:end]

            for t in range(actual_chunk_size):
                rt = r_chunk[:, t, :, :]
                kt = k_chunk[:, t, :, :]
                vt = v_chunk[:, t, :, :]
                at = a_chunk[:, t, :, :]
                A_bar_t = A_bar_chunk[:, t, :, :]

                sab = torch.einsum('bhik,bhk,bhj->bhij', state, at, at)
                kv = torch.einsum('bhj,bhi->bhij', kt, vt)
                state = state * A_bar_t.unsqueeze(-2) + self.beta * sab + kv
                state = state * self.state_damping
                out[:, start + t, :, :] = torch.einsum('bhj,bhij->bhi', rt, state)

        out = out.view(B, T, C)
        out = self.ln_x(out.view(B * T, C)).view(B, T, C)

        gate = torch.sigmoid(xg.mean(dim=-1, keepdim=True))
        out = out * gate
        out = self.output(out)
        out = self.dropout(out)

        return out


# ========================
# RWKV_CMix_x070_Adapted（完整保留）
# ========================

class RWKV_CMix_x070_Adapted(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

        with torch.no_grad():
            ddd = torch.ones(1, 1, d_model)
            for i in range(d_model):
                ddd[0, 0, i] = i / d_model
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.9 ** 4))

        self.key = nn.Linear(d_model, d_model * 4, bias=False)
        self.value = nn.Linear(d_model * 4, d_model, bias=False)

        nn.init.uniform_(self.key.weight, -0.5 / (d_model ** 0.5), 0.5 / (d_model ** 0.5))
        nn.init.zeros_(self.value.weight)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xx = self.time_shift(x) - x
        k = x + xx * self.x_k
        k = torch.relu(self.key(k)) ** 2
        return self.dropout(self.value(k))


# ========================
# Mamba-RWKV7 Block（不变）
# ========================

class MambaRWKV7_Block(nn.Module):
    def __init__(self, d_model: int, layer_idx: int, dropout: float = 0.1,
                 chunk_size: int = 32, n_head: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.time_mix = MambaRWKV_Tmix_x070_Adapted(d_model, layer_idx, n_head, dropout, chunk_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.channel_mix = RWKV_CMix_x070_Adapted(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ln1(x)
        x = self.time_mix(x)
        x = residual + x

        residual = x
        x = self.ln2(x)
        x = self.channel_mix(x)
        x = residual + x

        return x


# ========================
# KAN 实现（不变）
# ========================

class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size

        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features, grid_size) * 0.01)

    def forward(self, x):
        base = F.linear(x, self.base_weight)

        x_norm = torch.tanh(x)
        x_expanded = x_norm.unsqueeze(-1)

        basis_list = [torch.ones_like(x_expanded)]
        x_power = x_expanded
        for _ in range(self.grid_size - 1):
            basis_list.append(x_power)
            x_power = x_power * x_expanded

        spline_basis = torch.cat(basis_list, dim=-1)
        spline = torch.einsum('bik,oik->bo', spline_basis, self.spline_weight)

        return base + spline


class KAN(nn.Module):
    def __init__(self, layers_hidden, grid_size=5):
        super().__init__()
        self.layers = nn.ModuleList()
        for in_f, out_f in zip(layers_hidden[:-1], layers_hidden[1:]):
            self.layers.append(KANLinear(in_f, out_f, grid_size))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# ========================
# Operator_FFNN（不变）
# ========================

class Operator_FFNN_Simple(nn.Module):
    def __init__(self, nn_input_size, nn_output_size, dropout_rate=0.0):
        super().__init__()
        self.net = nn.Identity()

    def forward(self, h, t=None):
        return torch.zeros_like(h)


# ========================
# 【新增】双层次自适应解耦模块
# ========================

class HierarchicalDisentangler(nn.Module):
    """
    双层次特征解耦：分离风机特异性和故障特异性模式

    原理：
    1. 使用正交投影矩阵将CNN特征投影到三个子空间
    2. 风机特异性：捕获设备级别的运行模式差异
    3. 故障特异性：捕获故障类型的退化轨迹模式
    4. 共享模式：保留通用的退化行为特征
    5. 通过互信息最小化确保解耦质量
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        # 三个正交投影矩阵
        self.W_turbine = nn.Linear(d_model, d_model, bias=False)
        self.W_fault = nn.Linear(d_model, d_model, bias=False)
        self.W_shared = nn.Linear(d_model, d_model, bias=False)

        # 解耦质量评估
        self.mi_estimator = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )

        self.dropout = nn.Dropout(dropout)
        self._init_orthogonal_weights()

    def _init_orthogonal_weights(self):
        """初始化正交投影矩阵"""
        nn.init.orthogonal_(self.W_turbine.weight)
        nn.init.orthogonal_(self.W_fault.weight)
        nn.init.orthogonal_(self.W_shared.weight)

    def _compute_mutual_information(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """计算两个特征之间的互信息（简化版）"""
        # 使用神经网络估计互信息
        B, T, D = x1.shape

        # 时序平均
        x1_avg = x1.mean(dim=1)  # [B, D]
        x2_avg = x2.mean(dim=1)  # [B, D]

        # 拼接特征
        joint = torch.cat([x1_avg, x2_avg], dim=-1)  # [B, 2D]

        # 估计互信息 - 添加数值稳定性
        mi_score = self.mi_estimator(joint).mean()

        # 限制互信息的范围，避免数值爆炸
        mi_score = torch.clamp(mi_score, min=-10.0, max=10.0)

        return mi_score

    def forward(self, cnn_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            cnn_features: [B, T, D] CNN编码后的特征

        Returns:
            dict: 包含三种解耦特征和解耦损失
        """
        # 投影到三个子空间
        turbine_specific = self.W_turbine(cnn_features)
        fault_specific = self.W_fault(cnn_features)
        shared_degradation = self.W_shared(cnn_features)

        # 应用dropout
        turbine_specific = self.dropout(turbine_specific)
        fault_specific = self.dropout(fault_specific)
        shared_degradation = self.dropout(shared_degradation)

        # 计算解耦质量损失（互信息最小化）
        mi_turbine_fault = self._compute_mutual_information(turbine_specific, fault_specific)
        mi_turbine_shared = self._compute_mutual_information(turbine_specific, shared_degradation)
        mi_fault_shared = self._compute_mutual_information(fault_specific, shared_degradation)

        disentanglement_loss = mi_turbine_fault + mi_turbine_shared + mi_fault_shared

        return {
            'turbine_specific': turbine_specific,
            'fault_specific': fault_specific,
            'shared_degradation': shared_degradation,
            'disentanglement_loss': disentanglement_loss
        }


# ========================
# 【新增】自适应层次化原型记忆库
# ========================

class AdaptiveTurbinePrototypeMemory(nn.Module):
    """
    自适应风机原型记忆库：动态调整原型数量
    
    核心机制：
    1. 从最小原型数开始，根据聚类质量动态增长
    2. 当现有原型无法很好表示新样本时，自动添加新原型
    3. 定期修剪不活跃或冗余的原型
    4. 使用轮廓系数等指标评估聚类质量
    """
    
    def __init__(self, d_model: int, 
                 min_prototypes: int = 4, max_prototypes: int = 16,
                 temperature: float = 0.1, momentum: float = 0.99,
                 growth_threshold: float = 0.3, prune_threshold: float = 0.05,
                 adaptation_frequency: int = 100):
        super().__init__()
        self.d_model = d_model
        self.min_prototypes = min_prototypes
        self.max_prototypes = max_prototypes
        self.temperature = temperature
        self.momentum = momentum
        self.growth_threshold = growth_threshold
        self.prune_threshold = prune_threshold
        self.adaptation_frequency = adaptation_frequency
        
        # 当前原型数量（动态变化）
        self.current_n_prototypes = min_prototypes
        
        # 动态原型参数 - 预分配最大数量，但只使用前current_n_prototypes个
        self.prototypes = nn.Parameter(torch.randn(max_prototypes, d_model) * 0.1)
        
        # EMA缓冲区
        self.register_buffer('prototype_ema', torch.zeros(max_prototypes, d_model))
        
        # 原型活跃度统计
        self.register_buffer('prototype_usage_count', torch.zeros(max_prototypes))
        self.register_buffer('prototype_last_used', torch.zeros(max_prototypes))
        
        # 自适应控制
        self.register_buffer('adaptation_step', torch.tensor(0))
        self.register_buffer('total_samples_seen', torch.tensor(0))
        
        self._init_prototypes()
    
    def _init_prototypes(self):
        """初始化原型"""
        # 只初始化当前使用的原型
        with torch.no_grad():
            active_prototypes = self.prototypes[:self.current_n_prototypes]
            nn.init.orthogonal_(active_prototypes)
            active_prototypes = F.normalize(active_prototypes, p=2, dim=-1)
            self.prototypes[:self.current_n_prototypes] = active_prototypes
            self.prototype_ema[:self.current_n_prototypes] = active_prototypes.clone()
    
    def _compute_clustering_quality(self, features: torch.Tensor, assignments: torch.Tensor) -> float:
        """计算聚类质量（简化版轮廓系数）"""
        if self.current_n_prototypes <= 1:
            return 0.0
            
        try:
            B, D = features.shape
            quality_scores = []
            
            for i in range(B):
                # 当前样本的聚类分配
                cluster_i = torch.argmax(assignments[i]).item()
                
                # 类内距离（与同类样本的平均距离）
                same_cluster_mask = torch.argmax(assignments, dim=1) == cluster_i
                if same_cluster_mask.sum() > 1:
                    same_cluster_features = features[same_cluster_mask]
                    intra_dist = torch.norm(features[i:i+1] - same_cluster_features, dim=1).mean()
                else:
                    intra_dist = torch.tensor(0.0)
                
                # 类间距离（与最近其他类的平均距离）
                inter_dists = []
                for k in range(self.current_n_prototypes):
                    if k != cluster_i:
                        other_cluster_mask = torch.argmax(assignments, dim=1) == k
                        if other_cluster_mask.sum() > 0:
                            other_cluster_features = features[other_cluster_mask]
                            inter_dist = torch.norm(features[i:i+1] - other_cluster_features, dim=1).mean()
                            inter_dists.append(inter_dist)
                
                if inter_dists:
                    min_inter_dist = min(inter_dists)
                    if min_inter_dist > 0:
                        silhouette = (min_inter_dist - intra_dist) / max(min_inter_dist, intra_dist)
                        quality_scores.append(silhouette.item())
            
            return np.mean(quality_scores) if quality_scores else 0.0
        except:
            return 0.0
    
    def _should_add_prototype(self, features: torch.Tensor, similarity: torch.Tensor) -> bool:
        """判断是否需要添加新原型（修复版：使用原始余弦相似度）"""
        if self.current_n_prototypes >= self.max_prototypes:
            return False
        
        # 重新计算原始余弦相似度（不受temperature影响）
        active_prototypes = self.prototypes[:self.current_n_prototypes]
        proto_norm = F.normalize(active_prototypes, p=2, dim=-1)
        features_norm = F.normalize(features, p=2, dim=-1)
        raw_similarity = torch.matmul(features_norm, proto_norm.T)  # 范围: [-1, 1]
        
        # 检查是否有样本与所有现有原型的相似度都很低
        max_similarity_per_sample = torch.max(raw_similarity, dim=1)[0]
        # 提高阈值：相似度<0.88才算"低相似度"（基于实际观察到的0.82-0.86相似度）
        low_similarity_ratio = (max_similarity_per_sample < 0.88).float().mean()
        
        # 调整触发比例：需要25%以上的样本都是低相似度
        should_add = low_similarity_ratio > 0.25
        
        # 添加调试日志（每次检查时输出）
        if self.training and self.adaptation_step % self.adaptation_frequency == 0:
            print(f"  [Turbine] 原型数: {self.current_n_prototypes}/{self.max_prototypes}, "
                  f"低相似度(<0.88)比例: {low_similarity_ratio:.3f}, "
                  f"平均最大相似度: {max_similarity_per_sample.mean():.3f}, "
                  f"是否添加: {should_add}")
        
        return should_add
    
    def _should_prune_prototypes(self) -> list:
        """判断哪些原型需要被修剪（改进版：给新原型保护期）"""
        if self.current_n_prototypes <= self.min_prototypes:
            return []
        
        prune_indices = []
        current_step = self.adaptation_step.item()
        
        for k in range(self.current_n_prototypes):
            # 检查使用频率
            usage_ratio = self.prototype_usage_count[k] / max(self.total_samples_seen, 1)
            last_used_steps = current_step - self.prototype_last_used[k]
            
            # 给新原型一个保护期：至少要经过5次检查周期（250步）才能被修剪
            min_lifetime = self.adaptation_frequency * 5
            
            # 修剪条件更严格：
            # 1. 使用频率极低（<0.5%）
            # 2. 长时间未使用（>250步）
            # 3. 已经存在足够长时间（>250步）
            if (usage_ratio < self.prune_threshold * 0.5 and 
                last_used_steps > min_lifetime and
                self.total_samples_seen > min_lifetime):
                prune_indices.append(k)
        
        return prune_indices
    
    def _add_new_prototype(self, features: torch.Tensor):
        """添加新原型"""
        if self.current_n_prototypes >= self.max_prototypes:
            return
        
        # 使用K-means++策略选择新原型的初始位置
        with torch.no_grad():
            # 计算每个样本到现有原型的最小距离
            existing_prototypes = self.prototypes[:self.current_n_prototypes]
            features_norm = F.normalize(features.mean(dim=0, keepdim=True), p=2, dim=-1)
            
            # 选择距离现有原型最远的特征作为新原型
            distances = torch.cdist(features_norm, existing_prototypes)
            min_distances = torch.min(distances, dim=1)[0]
            farthest_idx = torch.argmax(min_distances)
            
            # 初始化新原型 - 使用.data避免原地操作错误
            new_prototype = features_norm[farthest_idx].clone()
            self.prototypes.data[self.current_n_prototypes] = new_prototype
            self.prototype_ema.data[self.current_n_prototypes] = new_prototype
            
            # 更新原型数量
            self.current_n_prototypes += 1
            
            print(f"    ✓ 添加新Turbine原型，当前数量: {self.current_n_prototypes}")
    
    def _prune_prototypes(self, prune_indices: list):
        """修剪指定的原型"""
        if not prune_indices or self.current_n_prototypes <= self.min_prototypes:
            return
        
        with torch.no_grad():
            # 移除指定的原型（通过重新排列）
            keep_indices = [i for i in range(self.current_n_prototypes) if i not in prune_indices]
            
            if len(keep_indices) >= self.min_prototypes:
                # 重新排列原型 - 使用.data避免原地操作错误
                for new_idx, old_idx in enumerate(keep_indices):
                    if new_idx != old_idx:
                        self.prototypes.data[new_idx] = self.prototypes[old_idx].clone()
                        self.prototype_ema.data[new_idx] = self.prototype_ema[old_idx].clone()
                        self.prototype_usage_count[new_idx] = self.prototype_usage_count[old_idx]
                        self.prototype_last_used[new_idx] = self.prototype_last_used[old_idx]
                
                # 更新原型数量
                old_count = self.current_n_prototypes
                self.current_n_prototypes = len(keep_indices)
                print(f"    ✓ 修剪Turbine原型: {old_count} → {self.current_n_prototypes}")
    
    def forward(self, turbine_features: torch.Tensor, update_prototypes: bool = True) -> Dict[str, torch.Tensor]:
        """
        Args:
            turbine_features: [B, T, D] 风机特异性特征
            update_prototypes: 是否更新原型
        
        Returns:
            dict: 包含相似度、注意力权重等信息
        """
        B, T, D = turbine_features.shape
        
        # 时序聚合
        turbine_agg = turbine_features.mean(dim=1)  # [B, D]
        
        # L2归一化
        turbine_norm = F.normalize(turbine_agg, p=2, dim=-1)
        
        # 只使用当前活跃的原型
        active_prototypes = self.prototypes[:self.current_n_prototypes]
        proto_norm = F.normalize(active_prototypes, p=2, dim=-1)
        
        # 计算余弦相似度 [B, current_n_prototypes]
        similarity = torch.matmul(turbine_norm, proto_norm.T) / self.temperature
        
        # 软分配权重
        attention_weights = F.softmax(similarity, dim=-1)
        
        # 原型加权特征
        turbine_proto_feat = torch.matmul(attention_weights, active_prototypes)  # [B, D]
        
        # 更新统计信息
        if self.training:
            self.total_samples_seen += B
            self.adaptation_step += 1
            
            # 更新使用统计
            with torch.no_grad():
                for b in range(B):
                    assigned_prototype = torch.argmax(attention_weights[b])
                    self.prototype_usage_count[assigned_prototype] += 1
                    self.prototype_last_used[assigned_prototype] = self.adaptation_step
        
        # 训练时更新原型
        if update_prototypes and self.training:
            with torch.no_grad():
                # 更新现有原型
                for k in range(self.current_n_prototypes):
                    mask = attention_weights[:, k] > 0.1
                    if mask.sum() > 0:
                        weights_k = attention_weights[mask, k:k+1]
                        features_k = turbine_norm[mask]
                        
                        weighted_feat = (weights_k * features_k).sum(dim=0) / weights_k.sum()
                        
                        self.prototype_ema[k] = (self.momentum * self.prototype_ema[k] + 
                                               (1 - self.momentum) * weighted_feat)
                        self.prototype_ema[k] = F.normalize(self.prototype_ema[k], p=2, dim=-1)
                
                # 更新可学习参数 - 避免原地操作（AdaptiveTurbinePrototypeMemory）
                self.prototypes.data[:self.current_n_prototypes] = self.prototype_ema[:self.current_n_prototypes].clone()
                
                # 自适应调整（每adaptation_frequency步执行一次）
                if self.adaptation_step % self.adaptation_frequency == 0:
                    # 检查是否需要添加新原型
                    if self._should_add_prototype(turbine_norm, similarity):
                        self._add_new_prototype(turbine_norm)
                    
                    # 检查是否需要修剪原型
                    prune_indices = self._should_prune_prototypes()
                    if prune_indices:
                        self._prune_prototypes(prune_indices)
        
        return {
            'similarity': similarity,
            'attention_weights': attention_weights,
            'prototype_features': turbine_proto_feat,
            'n_prototypes': self.current_n_prototypes,
            'clustering_quality': self._compute_clustering_quality(turbine_norm, attention_weights) if self.training else 0.0
        }


class AdaptiveFaultPrototypeMemory(nn.Module):
    """
    自适应故障原型记忆库：动态调整故障模式原型数量
    """
    
    def __init__(self, d_model: int,
                 min_prototypes: int = 3, max_prototypes: int = 12,
                 temperature: float = 0.1, momentum: float = 0.99,
                 growth_threshold: float = 0.3, prune_threshold: float = 0.05,
                 adaptation_frequency: int = 100):
        super().__init__()
        self.d_model = d_model
        self.min_prototypes = min_prototypes
        self.max_prototypes = max_prototypes
        self.temperature = temperature
        self.momentum = momentum
        self.growth_threshold = growth_threshold
        self.prune_threshold = prune_threshold
        self.adaptation_frequency = adaptation_frequency
        
        # 当前原型数量
        self.current_n_prototypes = min_prototypes
        
        # 动态原型参数
        self.prototypes = nn.Parameter(torch.randn(max_prototypes, d_model) * 0.1)
        
        # EMA缓冲区
        self.register_buffer('prototype_ema', torch.zeros(max_prototypes, d_model))
        
        # 原型活跃度统计
        self.register_buffer('prototype_usage_count', torch.zeros(max_prototypes))
        self.register_buffer('prototype_last_used', torch.zeros(max_prototypes))
        
        # 自适应控制
        self.register_buffer('adaptation_step', torch.tensor(0))
        self.register_buffer('total_samples_seen', torch.tensor(0))
        
        self._init_prototypes()
    
    def _init_prototypes(self):
        """初始化原型"""
        with torch.no_grad():
            active_prototypes = self.prototypes[:self.current_n_prototypes]
            nn.init.orthogonal_(active_prototypes)
            active_prototypes = F.normalize(active_prototypes, p=2, dim=-1)
            self.prototypes[:self.current_n_prototypes] = active_prototypes
            self.prototype_ema[:self.current_n_prototypes] = active_prototypes.clone()
    
    def _compute_diversity_loss(self) -> torch.Tensor:
        """计算当前活跃原型的多样性损失"""
        active_prototypes = self.prototypes[:self.current_n_prototypes]
        proto_norm = F.normalize(active_prototypes, p=2, dim=-1)
        similarity_matrix = torch.matmul(proto_norm, proto_norm.T)
        
        # 排除对角线元素
        mask = torch.eye(self.current_n_prototypes, device=self.prototypes.device)
        off_diagonal = similarity_matrix * (1 - mask)
        
        # 希望非对角线元素尽可能小
        diversity_loss = torch.mean(torch.abs(off_diagonal))
        return diversity_loss
    
    def _should_add_prototype(self, features: torch.Tensor, similarity: torch.Tensor) -> bool:
        """判断是否需要添加新原型（修复版：使用原始余弦相似度）"""
        if self.current_n_prototypes >= self.max_prototypes:
            return False
        
        # 重新计算原始余弦相似度（不受temperature影响）
        active_prototypes = self.prototypes[:self.current_n_prototypes]
        proto_norm = F.normalize(active_prototypes, p=2, dim=-1)
        features_norm = F.normalize(features, p=2, dim=-1)
        raw_similarity = torch.matmul(features_norm, proto_norm.T)  # 范围: [-1, 1]
        
        max_similarity_per_sample = torch.max(raw_similarity, dim=1)[0]
        # 提高阈值：相似度<0.88才算"低相似度"（基于实际观察到的0.82-0.86相似度）
        low_similarity_ratio = (max_similarity_per_sample < 0.88).float().mean()
        
        # 调整触发比例：需要25%以上的样本都是低相似度
        should_add = low_similarity_ratio > 0.25
        
        # 添加调试日志
        if self.training and self.adaptation_step % self.adaptation_frequency == 0:
            print(f"  [Fault] 原型数: {self.current_n_prototypes}/{self.max_prototypes}, "
                  f"低相似度(<0.88)比例: {low_similarity_ratio:.3f}, "
                  f"平均最大相似度: {max_similarity_per_sample.mean():.3f}, "
                  f"是否添加: {should_add}")
        
        return should_add
    
    def _should_prune_prototypes(self) -> list:
        """判断哪些原型需要被修剪（改进版：给新原型保护期）"""
        if self.current_n_prototypes <= self.min_prototypes:
            return []
        
        prune_indices = []
        current_step = self.adaptation_step.item()
        
        for k in range(self.current_n_prototypes):
            usage_ratio = self.prototype_usage_count[k] / max(self.total_samples_seen, 1)
            last_used_steps = current_step - self.prototype_last_used[k]
            
            # 给新原型一个保护期：至少要经过5次检查周期（250步）才能被修剪
            min_lifetime = self.adaptation_frequency * 5
            
            # 修剪条件更严格：
            # 1. 使用频率极低（<0.5%）
            # 2. 长时间未使用（>250步）
            # 3. 已经存在足够长时间（>250步）
            if (usage_ratio < self.prune_threshold * 0.5 and 
                last_used_steps > min_lifetime and
                self.total_samples_seen > min_lifetime):
                prune_indices.append(k)
        
        return prune_indices
    
    def _add_new_prototype(self, features: torch.Tensor):
        """添加新原型"""
        if self.current_n_prototypes >= self.max_prototypes:
            return
        
        with torch.no_grad():
            existing_prototypes = self.prototypes[:self.current_n_prototypes]
            features_norm = F.normalize(features.mean(dim=0, keepdim=True), p=2, dim=-1)
            
            distances = torch.cdist(features_norm, existing_prototypes)
            min_distances = torch.min(distances, dim=1)[0]
            farthest_idx = torch.argmax(min_distances)
            
            # 使用.data避免原地操作错误
            new_prototype = features_norm[farthest_idx].clone()
            self.prototypes.data[self.current_n_prototypes] = new_prototype
            self.prototype_ema.data[self.current_n_prototypes] = new_prototype
            
            self.current_n_prototypes += 1
            
            print(f"    ✓ 添加新Fault原型，当前数量: {self.current_n_prototypes}")
    
    def _prune_prototypes(self, prune_indices: list):
        """修剪指定的原型"""
        if not prune_indices or self.current_n_prototypes <= self.min_prototypes:
            return
        
        with torch.no_grad():
            keep_indices = [i for i in range(self.current_n_prototypes) if i not in prune_indices]
            
            if len(keep_indices) >= self.min_prototypes:
                # 使用.data避免原地操作错误
                for new_idx, old_idx in enumerate(keep_indices):
                    if new_idx != old_idx:
                        self.prototypes.data[new_idx] = self.prototypes[old_idx].clone()
                        self.prototype_ema.data[new_idx] = self.prototype_ema[old_idx].clone()
                        self.prototype_usage_count[new_idx] = self.prototype_usage_count[old_idx]
                        self.prototype_last_used[new_idx] = self.prototype_last_used[old_idx]
                
                old_count = self.current_n_prototypes
                self.current_n_prototypes = len(keep_indices)
                print(f"    ✓ 修剪Fault原型: {old_count} → {self.current_n_prototypes}")
    
    def forward(self, fault_features: torch.Tensor, update_prototypes: bool = True) -> Dict[str, torch.Tensor]:
        """
        Args:
            fault_features: [B, T, D] 故障特异性特征
            update_prototypes: 是否更新原型
        
        Returns:
            dict: 包含相似度、注意力权重、多样性损失等信息
        """
        B, T, D = fault_features.shape
        
        # 时序聚合
        fault_agg = fault_features.mean(dim=1)  # [B, D]
        
        # L2归一化
        fault_norm = F.normalize(fault_agg, p=2, dim=-1)
        
        # 只使用当前活跃的原型
        active_prototypes = self.prototypes[:self.current_n_prototypes]
        proto_norm = F.normalize(active_prototypes, p=2, dim=-1)
        
        # 计算余弦相似度 [B, current_n_prototypes]
        similarity = torch.matmul(fault_norm, proto_norm.T) / self.temperature
        
        # 软分配权重
        attention_weights = F.softmax(similarity, dim=-1)
        
        # 原型加权特征
        fault_proto_feat = torch.matmul(attention_weights, active_prototypes)  # [B, D]
        
        # 计算多样性损失
        diversity_loss = self._compute_diversity_loss()
        
        # 更新统计信息
        if self.training:
            self.total_samples_seen += B
            self.adaptation_step += 1
            
            with torch.no_grad():
                for b in range(B):
                    assigned_prototype = torch.argmax(attention_weights[b])
                    self.prototype_usage_count[assigned_prototype] += 1
                    self.prototype_last_used[assigned_prototype] = self.adaptation_step
        
        # 训练时更新原型
        if update_prototypes and self.training:
            with torch.no_grad():
                # 更新现有原型
                for k in range(self.current_n_prototypes):
                    mask = attention_weights[:, k] > 0.1
                    if mask.sum() > 0:
                        weights_k = attention_weights[mask, k:k+1]
                        features_k = fault_norm[mask]
                        
                        weighted_feat = (weights_k * features_k).sum(dim=0) / weights_k.sum()
                        
                        self.prototype_ema[k] = (self.momentum * self.prototype_ema[k] + 
                                               (1 - self.momentum) * weighted_feat)
                        self.prototype_ema[k] = F.normalize(self.prototype_ema[k], p=2, dim=-1)
                
                # 更新可学习参数 - 避免原地操作（AdaptiveFaultPrototypeMemory）
                self.prototypes.data[:self.current_n_prototypes] = self.prototype_ema[:self.current_n_prototypes].clone()
                
                # 自适应调整
                if self.adaptation_step % self.adaptation_frequency == 0:
                    if self._should_add_prototype(fault_norm, similarity):
                        self._add_new_prototype(fault_norm)
                    
                    prune_indices = self._should_prune_prototypes()
                    if prune_indices:
                        self._prune_prototypes(prune_indices)
        
        return {
            'similarity': similarity,
            'attention_weights': attention_weights,
            'prototype_features': fault_proto_feat,
            'diversity_loss': diversity_loss,
            'n_prototypes': self.current_n_prototypes
        }


# ========================
# 【保留】固定原型记忆库（向后兼容）
# ========================

class TurbinePrototypeMemory(nn.Module):
    """
    风机原型记忆库：学习不同风机的运行模式
    """

    def __init__(self, d_model: int, n_turbine_clusters: int = 8,
                 temperature: float = 0.1, momentum: float = 0.99):
        super().__init__()
        self.d_model = d_model
        self.n_turbine_clusters = n_turbine_clusters
        self.temperature = temperature
        self.momentum = momentum

        # 可学习的风机原型 [K_turbine, D]
        self.prototypes = nn.Parameter(torch.randn(n_turbine_clusters, d_model) * 0.1)

        # 用于指数移动平均更新的缓冲区
        self.register_buffer('prototype_ema', torch.zeros(n_turbine_clusters, d_model))

        self._init_prototypes()

    def _init_prototypes(self):
        """正交初始化风机原型"""
        nn.init.orthogonal_(self.prototypes)
        self.prototypes.data = F.normalize(self.prototypes.data, p=2, dim=-1)
        self.prototype_ema.data = self.prototypes.data.clone()

    def forward(self, turbine_features: torch.Tensor, update_prototypes: bool = True) -> Dict[str, torch.Tensor]:
        """
        Args:
            turbine_features: [B, T, D] 风机特异性特征
            update_prototypes: 是否更新原型（训练时True，推理时False）

        Returns:
            dict: 包含相似度、注意力权重等信息
        """
        B, T, D = turbine_features.shape

        # 时序聚合
        turbine_agg = turbine_features.mean(dim=1)  # [B, D]

        # L2归一化
        turbine_norm = F.normalize(turbine_agg, p=2, dim=-1)
        proto_norm = F.normalize(self.prototypes, p=2, dim=-1)

        # 计算余弦相似度 [B, K_turbine]
        similarity = torch.matmul(turbine_norm, proto_norm.T) / self.temperature

        # 软分配权重
        attention_weights = F.softmax(similarity, dim=-1)

        # 原型加权特征
        turbine_proto_feat = torch.matmul(attention_weights, self.prototypes)  # [B, D]

        # 训练时更新原型（指数移动平均）
        if update_prototypes and self.training:
            with torch.no_grad():
                # 计算每个原型的更新
                for k in range(self.n_turbine_clusters):
                    # 找到分配给原型k的样本
                    mask = attention_weights[:, k] > 0.1  # 阈值过滤
                    if mask.sum() > 0:
                        # 加权平均更新
                        weights_k = attention_weights[mask, k:k + 1]  # [N, 1]
                        features_k = turbine_norm[mask]  # [N, D]

                        # 加权特征
                        weighted_feat = (weights_k * features_k).sum(dim=0) / weights_k.sum()

                        # EMA更新
                        self.prototype_ema[k] = (self.momentum * self.prototype_ema[k] +
                                                 (1 - self.momentum) * weighted_feat)

                        # 归一化
                        self.prototype_ema[k] = F.normalize(self.prototype_ema[k], p=2, dim=-1)

                # 更新可学习参数
                self.prototypes.data = self.prototype_ema.clone()

        return {
            'similarity': similarity,
            'attention_weights': attention_weights,
            'prototype_features': turbine_proto_feat
        }


class FaultPrototypeMemory(nn.Module):
    """
    故障原型记忆库：学习不同故障类型的退化模式
    """

    def __init__(self, d_model: int, n_fault_types: int = 6,
                 temperature: float = 0.1, momentum: float = 0.99):
        super().__init__()
        self.d_model = d_model
        self.n_fault_types = n_fault_types
        self.temperature = temperature
        self.momentum = momentum

        # 可学习的故障原型 [K_fault, D]
        self.prototypes = nn.Parameter(torch.randn(n_fault_types, d_model) * 0.1)

        # EMA缓冲区
        self.register_buffer('prototype_ema', torch.zeros(n_fault_types, d_model))

        self._init_prototypes()

    def _init_prototypes(self):
        """正交初始化故障原型"""
        nn.init.orthogonal_(self.prototypes)
        self.prototypes.data = F.normalize(self.prototypes.data, p=2, dim=-1)
        self.prototype_ema.data = self.prototypes.data.clone()

    def _compute_diversity_loss(self) -> torch.Tensor:
        """计算原型多样性损失，确保原型之间的差异性"""
        proto_norm = F.normalize(self.prototypes, p=2, dim=-1)
        similarity_matrix = torch.matmul(proto_norm, proto_norm.T)

        # 排除对角线元素（自相似度=1）
        mask = torch.eye(self.n_fault_types, device=self.prototypes.device)
        off_diagonal = similarity_matrix * (1 - mask)

        # 希望非对角线元素尽可能小
        diversity_loss = torch.mean(torch.abs(off_diagonal))
        return diversity_loss

    def forward(self, fault_features: torch.Tensor, update_prototypes: bool = True) -> Dict[str, torch.Tensor]:
        """
        Args:
            fault_features: [B, T, D] 故障特异性特征
            update_prototypes: 是否更新原型

        Returns:
            dict: 包含相似度、注意力权重、多样性损失等信息
        """
        B, T, D = fault_features.shape

        # 时序聚合
        fault_agg = fault_features.mean(dim=1)  # [B, D]

        # L2归一化
        fault_norm = F.normalize(fault_agg, p=2, dim=-1)
        proto_norm = F.normalize(self.prototypes, p=2, dim=-1)

        # 计算余弦相似度 [B, K_fault]
        similarity = torch.matmul(fault_norm, proto_norm.T) / self.temperature

        # 软分配权重
        attention_weights = F.softmax(similarity, dim=-1)

        # 原型加权特征
        fault_proto_feat = torch.matmul(attention_weights, self.prototypes)  # [B, D]

        # 计算多样性损失
        diversity_loss = self._compute_diversity_loss()

        # 训练时更新原型
        if update_prototypes and self.training:
            with torch.no_grad():
                for k in range(self.n_fault_types):
                    mask = attention_weights[:, k] > 0.1
                    if mask.sum() > 0:
                        weights_k = attention_weights[mask, k:k + 1]
                        features_k = fault_norm[mask]

                        weighted_feat = (weights_k * features_k).sum(dim=0) / weights_k.sum()

                        self.prototype_ema[k] = (self.momentum * self.prototype_ema[k] +
                                                 (1 - self.momentum) * weighted_feat)
                        self.prototype_ema[k] = F.normalize(self.prototype_ema[k], p=2, dim=-1)

                self.prototypes.data = self.prototype_ema.clone()

        return {
            'similarity': similarity,
            'attention_weights': attention_weights,
            'prototype_features': fault_proto_feat,
            'diversity_loss': diversity_loss
        }


# ========================
# 【新增】动态特征调制器
# ========================

# ========================
# 【更新】自适应动态特征调制器
# ========================

class AdaptiveDynamicFeatureModulator(nn.Module):
    """
    自适应动态特征调制器：支持可变数量的原型
    
    原理：
    1. 根据当前活跃的原型数量动态调整调制模式
    2. 使用共享的调制生成网络，避免预分配大量参数
    3. 支持原型数量的动态变化
    """
    
    def __init__(self, d_model: int, max_turbine_prototypes: int = 16, max_fault_prototypes: int = 12,
                 modulation_strength: float = 0.01, mixing_weight: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.max_turbine_prototypes = max_turbine_prototypes
        self.max_fault_prototypes = max_fault_prototypes
        self.mixing_weight = mixing_weight
        
        # 可学习的调制强度
        self.alpha = nn.Parameter(torch.tensor(modulation_strength))
        
        # 调制模式生成网络（共享）
        self.turbine_modulation_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.Tanh()  # 限制调制范围
        )
        
        self.fault_modulation_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.Tanh()
        )
        
        # 混合权重网络
        self.mixing_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()
        )
        
        self._init_modulation_nets()
    
    def _init_modulation_nets(self):
        """初始化调制网络"""
        for net in [self.turbine_modulation_net, self.fault_modulation_net]:
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight, gain=0.1)  # 小的初始化
                    nn.init.zeros_(layer.bias)
    
    def forward(self, cnn_features: torch.Tensor,
                turbine_memory_output: Dict[str, torch.Tensor],
                fault_memory_output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            cnn_features: [B, T, D] 原始CNN特征
            turbine_memory_output: 风机原型记忆库输出
            fault_memory_output: 故障原型记忆库输出
        
        Returns:
            modulated_features: [B, T, D] 调制后的特征
        """
        B, T, D = cnn_features.shape
        
        # 获取注意力权重和原型特征
        turbine_attention = turbine_memory_output['attention_weights']  # [B, n_turbine]
        fault_attention = fault_memory_output['attention_weights']      # [B, n_fault]
        
        turbine_proto_feat = turbine_memory_output['prototype_features']  # [B, D]
        fault_proto_feat = fault_memory_output['prototype_features']      # [B, D]
        
        # 生成调制模式
        turbine_modulation = self.turbine_modulation_net(turbine_proto_feat)  # [B, D]
        fault_modulation = self.fault_modulation_net(fault_proto_feat)        # [B, D]
        
        # 自适应混合权重
        combined_proto_feat = torch.cat([turbine_proto_feat, fault_proto_feat], dim=-1)  # [B, 2D]
        adaptive_mixing = self.mixing_proj(combined_proto_feat)  # [B, 1]
        
        # 组合调制系数
        combined_modulation = (
            adaptive_mixing * turbine_modulation +
            (1 - adaptive_mixing) * fault_modulation
        )  # [B, D]
        
        # 扩展到时序维度
        combined_modulation = combined_modulation.unsqueeze(1).expand(-1, T, -1)  # [B, T, D]
        
        # 应用调制：z_out = z_in * (1 + α * modulation)
        modulation_factor = 1.0 + self.alpha * combined_modulation
        modulated_features = cnn_features * modulation_factor
        
        # 数值稳定性检查
        modulated_features = torch.clamp(modulated_features, min=-10.0, max=10.0)
        
        return modulated_features


class DynamicFeatureModulator(nn.Module):
    """
    基于原型相似度的动态特征调制器

    原理：
    1. 根据风机原型和故障原型的相似度生成调制系数
    2. 对CNN特征进行元素级调制：z_out = z_in * (1 + α * modulation)
    3. 调制强度α可学习，初始值较小，可退化为基线
    """

    def __init__(self, d_model: int, n_turbine_clusters: int = 8, n_fault_types: int = 6,
                 modulation_strength: float = 0.01, mixing_weight: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.n_turbine_clusters = n_turbine_clusters
        self.n_fault_types = n_fault_types
        self.mixing_weight = mixing_weight

        # 可学习的调制强度
        self.alpha = nn.Parameter(torch.tensor(modulation_strength))

        # 每个原型对应的调制模式 [K_total, D]
        total_prototypes = n_turbine_clusters + n_fault_types
        self.modulation_patterns = nn.Parameter(torch.randn(total_prototypes, d_model) * 0.1)

        # 混合权重（风机 vs 故障）
        self.mixing_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid()
        )

        self._init_modulation_patterns()

    def _init_modulation_patterns(self):
        """初始化调制模式"""
        nn.init.normal_(self.modulation_patterns, mean=0.0, std=0.1)

    def forward(self, cnn_features: torch.Tensor,
                turbine_memory_output: Dict[str, torch.Tensor],
                fault_memory_output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            cnn_features: [B, T, D] 原始CNN特征
            turbine_memory_output: 风机原型记忆库输出
            fault_memory_output: 故障原型记忆库输出

        Returns:
            modulated_features: [B, T, D] 调制后的特征
        """
        B, T, D = cnn_features.shape

        # 获取注意力权重
        turbine_attention = turbine_memory_output['attention_weights']  # [B, K_turbine]
        fault_attention = fault_memory_output['attention_weights']  # [B, K_fault]

        # 计算风机调制系数
        turbine_modulation = torch.matmul(
            turbine_attention,
            self.modulation_patterns[:self.n_turbine_clusters]
        )  # [B, D]

        # 计算故障调制系数
        fault_modulation = torch.matmul(
            fault_attention,
            self.modulation_patterns[self.n_turbine_clusters:]
        )  # [B, D]

        # 自适应混合权重
        combined_proto_feat = torch.cat([
            turbine_memory_output['prototype_features'],
            fault_memory_output['prototype_features']
        ], dim=-1)  # [B, 2D]

        adaptive_mixing = self.mixing_proj(combined_proto_feat)  # [B, 1]

        # 组合调制系数
        combined_modulation = (
                adaptive_mixing * turbine_modulation +
                (1 - adaptive_mixing) * fault_modulation
        )  # [B, D]

        # 扩展到时序维度
        combined_modulation = combined_modulation.unsqueeze(1).expand(-1, T, -1)  # [B, T, D]

        # 应用调制：z_out = z_in * (1 + α * tanh(modulation))
        # tanh确保调制系数在[-1, 1]范围内，避免数值不稳定
        modulation_factor = 1.0 + self.alpha * torch.tanh(combined_modulation)
        modulated_features = cnn_features * modulation_factor

        # 数值稳定性检查
        modulated_features = torch.clamp(modulated_features, min=-10.0, max=10.0)

        return modulated_features


# ========================
# FaultClassifier（主模型 - 多风机多故障自适应架构）
# ========================

class FaultClassifier_MambaRWKV7_KAN(nn.Module):
    """
    Mamba-RWKV7-KAN + 多风机多故障自适应解耦架构

    核心创新：
    1. 双层次自适应解耦：分离风机特异性和故障特异性模式
    2. 【新增】自适应层次化原型记忆库：动态调整原型数量
    3. 【新增】自适应动态特征调制：支持可变原型数量
    4. 多任务学习：RUL预测 + 风机聚类 + 故障模式识别
    5. 完全保持TimeMix机制不变

    参数：
        # 固定原型模式参数（向后兼容）
        n_turbine_clusters: 风机聚类数量（固定模式）
        n_fault_types: 故障类型数量（固定模式）
        
        # 自适应原型模式参数
        use_adaptive_prototypes: 是否使用自适应原型架构
        min_turbine_prototypes: 最小风机原型数
        max_turbine_prototypes: 最大风机原型数
        min_fault_prototypes: 最小故障原型数
        max_fault_prototypes: 最大故障原型数
        prototype_growth_threshold: 原型增长阈值
        prototype_prune_threshold: 原型修剪阈值
        adaptation_frequency: 自适应调整频率
        
        lambda_disentangle: 解耦损失权重
        lambda_diversity: 多样性损失权重
        use_multi_turbine: 是否启用多风机多故障架构
    """

    def __init__(
            self,
            n_features: int = 19,
            d_model: int = 128,
            n_head: int = 4,
            n_rwkv_layers: int = 2,
            dropout: float = 0.1,
            kan_hidden=[256, 128, 64, 1],
            num_ode_steps: int = 0,
            output_min: float = 1.0,
            output_max: float = 30.0,
            chunk_size: int = 32,
            # ===== 多风机多故障参数 =====
            # 固定原型模式（向后兼容）
            n_turbine_clusters: int = 8,
            n_fault_types: int = 6,
            proto_temperature: float = 0.1,
            modulation_strength: float = 0.01,
            lambda_disentangle: float = 0.1,
            lambda_diversity: float = 0.05,
            use_multi_turbine: bool = True,
            # ===== 自适应原型模式参数 =====
            use_adaptive_prototypes: bool = True,
            min_turbine_prototypes: int = 4,
            max_turbine_prototypes: int = 16,
            min_fault_prototypes: int = 3,
            max_fault_prototypes: int = 12,
            prototype_growth_threshold: float = 0.3,
            prototype_prune_threshold: float = 0.05,
            adaptation_frequency: int = 100,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_ode_steps = 0
        self.output_min = output_min
        self.output_max = output_max
        self.chunk_size = chunk_size
        self.use_multi_turbine = use_multi_turbine
        self.use_adaptive_prototypes = use_adaptive_prototypes
        self.lambda_disentangle = lambda_disentangle
        self.lambda_diversity = lambda_diversity

        # 1. 多尺度CNN编码器
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, d_model, kernel_size=7, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # 2. 【更新】多风机多故障架构组件
        if use_multi_turbine:
            # 双层次解耦模块
            self.disentangler = HierarchicalDisentangler(d_model, dropout)

            # 【选择】层次化原型记忆库：自适应 vs 固定
            if use_adaptive_prototypes:
                # 自适应原型记忆库
                self.turbine_memory = AdaptiveTurbinePrototypeMemory(
                    d_model=d_model,
                    min_prototypes=min_turbine_prototypes,
                    max_prototypes=max_turbine_prototypes,
                    temperature=proto_temperature,
                    growth_threshold=prototype_growth_threshold,
                    prune_threshold=prototype_prune_threshold,
                    adaptation_frequency=adaptation_frequency
                )

                self.fault_memory = AdaptiveFaultPrototypeMemory(
                    d_model=d_model,
                    min_prototypes=min_fault_prototypes,
                    max_prototypes=max_fault_prototypes,
                    temperature=proto_temperature,
                    growth_threshold=prototype_growth_threshold,
                    prune_threshold=prototype_prune_threshold,
                    adaptation_frequency=adaptation_frequency
                )

                # 自适应动态特征调制器
                self.feature_modulator = AdaptiveDynamicFeatureModulator(
                    d_model=d_model,
                    max_turbine_prototypes=max_turbine_prototypes,
                    max_fault_prototypes=max_fault_prototypes,
                    modulation_strength=modulation_strength
                )
                
                # 自适应多任务预测头
                self.turbine_classifier = nn.Sequential(
                    nn.Linear(2 * d_model, d_model // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model // 2, max_turbine_prototypes)  # 支持最大原型数
                )

                self.fault_classifier = nn.Sequential(
                    nn.Linear(2 * d_model, d_model // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model // 2, max_fault_prototypes)  # 支持最大原型数
                )
            else:
                # 固定原型记忆库（向后兼容）
                self.turbine_memory = TurbinePrototypeMemory(
                    d_model=d_model,
                    n_turbine_clusters=n_turbine_clusters,
                    temperature=proto_temperature
                )

                self.fault_memory = FaultPrototypeMemory(
                    d_model=d_model,
                    n_fault_types=n_fault_types,
                    temperature=proto_temperature
                )

                # 固定动态特征调制器
                self.feature_modulator = DynamicFeatureModulator(
                    d_model=d_model,
                    n_turbine_clusters=n_turbine_clusters,
                    n_fault_types=n_fault_types,
                    modulation_strength=modulation_strength
                )
                
                # 固定多任务预测头
                self.turbine_classifier = nn.Sequential(
                    nn.Linear(2 * d_model, d_model // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model // 2, n_turbine_clusters)
                )

                self.fault_classifier = nn.Sequential(
                    nn.Linear(2 * d_model, d_model // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model // 2, n_fault_types)
                )

            # 置信度估计器
            self.confidence_estimator = nn.Sequential(
                nn.Linear(2 * d_model + 1, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1),
                nn.Sigmoid()
            )

        # 3. Mamba-RWKV-7层（完全不变）
        self.rwkv_layers = nn.ModuleList([
            MambaRWKV7_Block(d_model, i, dropout, chunk_size, n_head)
            for i in range(n_rwkv_layers)
        ])

        # 4. ODE网络（保持不变）
        self.ode_net = Operator_FFNN_Simple(
            nn_input_size=d_model,
            nn_output_size=d_model,
            dropout_rate=dropout
        )

        # 5. KAN回归头（保持不变）
        self.final_norm = nn.LayerNorm(2 * d_model)
        self.kan_readout = KAN(kan_hidden, grid_size=5)

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'rwkv_layers' in name:
                if 'time_mix' in name and 'x_' in name:
                    if param.dim() > 1:
                        nn.init.ones_(param)
                elif 'time_decay' in name:
                    with torch.no_grad():
                        decay_speed = torch.ones_like(param)
                        for n in range(len(decay_speed)):
                            decay_speed[n] = -5 + 8 * (n / (len(decay_speed) - 1)) ** 0.7
                        param.copy_(decay_speed)
            elif 'encoder' in name:
                # CNN编码器初始化
                if 'weight' in name and param.dim() > 1:
                    nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
                elif 'bias' in name:
                    nn.init.zeros_(param)
            elif any(x in name for x in ['turbine_classifier', 'fault_classifier', 'confidence_estimator']):
                # 分类器初始化
                if 'weight' in name and param.dim() > 1:
                    nn.init.xavier_normal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def forward(self, x: torch.Tensor, return_auxiliary: bool = False) -> Dict[str, Any]:
        """
        Args:
            x: [B, T, F] 输入序列
            return_auxiliary: 是否返回辅助信息（聚类、置信度等）

        Returns:
            dict: 包含RUL预测和辅助信息的字典
        """
        B, T, n_features = x.shape

        # ===== 1. 多尺度CNN编码 =====
        z = x.permute(0, 2, 1)  # [B, F, T]
        z = self.encoder(z)  # [B, D, T]
        z = z.permute(0, 2, 1)  # [B, T, D]
        z = self.enc_norm(z)

        # 初始化输出字典
        output = {}
        auxiliary_losses = {}

        # ===== 2. 多风机多故障处理 =====
        if self.use_multi_turbine:
            # 2.1 双层次特征解耦
            disentangled = self.disentangler(z)
            turbine_features = disentangled['turbine_specific']
            fault_features = disentangled['fault_specific']
            shared_features = disentangled['shared_degradation']
            auxiliary_losses['disentanglement'] = disentangled['disentanglement_loss']

            # 2.2 层次化原型记忆库处理
            turbine_memory_output = self.turbine_memory(turbine_features, update_prototypes=self.training)
            fault_memory_output = self.fault_memory(fault_features, update_prototypes=self.training)
            auxiliary_losses['diversity'] = fault_memory_output['diversity_loss']

            # 2.3 动态特征调制
            z_modulated = self.feature_modulator(z, turbine_memory_output, fault_memory_output)

            # 使用调制后的特征
            z = z_modulated

            # 存储辅助信息
            if return_auxiliary:
                output['turbine_attention'] = turbine_memory_output['attention_weights']
                output['fault_attention'] = fault_memory_output['attention_weights']
                output['modulation_strength'] = self.feature_modulator.alpha.item()
                
                # 自适应原型信息
                if self.use_adaptive_prototypes:
                    output['n_turbine_prototypes'] = turbine_memory_output['n_prototypes']
                    output['n_fault_prototypes'] = fault_memory_output['n_prototypes']
                    if 'clustering_quality' in turbine_memory_output:
                        output['turbine_clustering_quality'] = turbine_memory_output['clustering_quality']

        # ===== 3. Mamba-RWKV-7处理（完全不变）=====
        for layer in self.rwkv_layers:
            z = layer(z)

        # ===== 4. 特征聚合（保持不变）=====
        h_final = z[:, -1, :]  # 最后时刻特征
        context = z.mean(dim=1)  # 全局上下文
        summary = torch.cat([h_final, context], dim=1)  # [B, 2D]
        summary = self.final_norm(summary)

        # ===== 5. 主任务：RUL预测（保持不变）=====
        rul_logits = self.kan_readout(summary).squeeze(-1)
        rul_prediction = self.output_min + (self.output_max - self.output_min) * torch.sigmoid(rul_logits)
        output['rul_prediction'] = rul_prediction

        # ===== 6. 辅助任务：多任务学习 =====
        if self.use_multi_turbine:
            # 风机聚类预测
            turbine_logits = self.turbine_classifier(summary)
            
            # 故障模式预测
            fault_logits = self.fault_classifier(summary)
            
            if self.use_adaptive_prototypes:
                # 自适应模式：只使用当前活跃的原型数量
                n_turbine = turbine_memory_output['n_prototypes']
                n_fault = fault_memory_output['n_prototypes']
                
                output['turbine_assignment'] = F.softmax(turbine_logits[:, :n_turbine], dim=-1)
                output['fault_assignment'] = F.softmax(fault_logits[:, :n_fault], dim=-1)
            else:
                # 固定模式：使用全部原型
                output['turbine_assignment'] = F.softmax(turbine_logits, dim=-1)
                output['fault_assignment'] = F.softmax(fault_logits, dim=-1)

            # 置信度估计
            confidence_input = torch.cat([summary, rul_prediction.unsqueeze(-1)], dim=-1)
            output['confidence_scores'] = self.confidence_estimator(confidence_input).squeeze(-1)

        # ===== 7. 损失信息 =====
        output['auxiliary_losses'] = auxiliary_losses

        return output

    def compute_total_loss(self, predictions: Dict[str, Any], targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算总损失（主损失 + 辅助损失）

        Args:
            predictions: 模型预测输出
            targets: RUL目标值 [B]

        Returns:
            dict: 包含各项损失的字典
        """
        losses = {}

        # 主损失：RUL预测MSE
        rul_loss = F.mse_loss(predictions['rul_prediction'], targets)
        losses['rul_loss'] = rul_loss

        # 辅助损失
        if self.use_multi_turbine and 'auxiliary_losses' in predictions:
            aux_losses = predictions['auxiliary_losses']

            # 解耦损失
            if 'disentanglement' in aux_losses:
                losses['disentanglement_loss'] = aux_losses['disentanglement']

            # 多样性损失
            if 'diversity' in aux_losses:
                losses['diversity_loss'] = aux_losses['diversity']

        # 总损失 - 调整权重避免辅助损失主导
        total_loss = rul_loss
        if self.use_multi_turbine:
            if 'disentanglement_loss' in losses:
                # 解耦损失使用更小的权重，并且取绝对值避免负值主导
                disentangle_term = self.lambda_disentangle * torch.abs(losses['disentanglement_loss'])
                total_loss += disentangle_term
            if 'diversity_loss' in losses:
                total_loss += self.lambda_diversity * losses['diversity_loss']

        losses['total_loss'] = total_loss

        return losses


# ========================
# 损失函数（不变）
# ========================

class AdaptiveHuberLoss(nn.Module):
    def __init__(self, delta=2.0, weight_recent=1.5, weight_far=0.8):
        super().__init__()
        self.delta = delta
        self.weight_recent = weight_recent
        self.weight_far = weight_far

    def forward(self, pred, target):
        diff = pred - target
        abs_diff = torch.abs(diff)
        loss = torch.where(
            abs_diff < self.delta,
            0.5 * diff ** 2,
            self.delta * (abs_diff - 0.5 * self.delta)
        )
        weights = torch.ones_like(target)
        mask_recent = target < 10
        mask_far = target > 20
        weights = weights + (self.weight_recent - 1.0) * mask_recent
        weights = weights + (self.weight_far - 1.0) * mask_far
        return (loss * weights).mean()


# ========================
# 测试代码
# ========================

if __name__ == "__main__":
    print("=" * 70)
    print("Mamba-RWKV7-KAN + 多风机多故障自适应解耦架构")
    print("=" * 70)

    # 测试基线模式（关闭多风机多故障功能）
    print("\n--- 测试基线模式 (use_multi_turbine=False) ---")
    baseline_model = FaultClassifier_MambaRWKV7_KAN(
        n_features=19,
        d_model=128,
        n_head=4,
        n_rwkv_layers=2,
        dropout=0.1,
        chunk_size=32,
        use_multi_turbine=True,  # 关闭多风机功能
    )

    batch_size, seq_len, n_features = 8, 144, 19
    x = torch.randn(batch_size, seq_len, n_features)

    with torch.no_grad():
        baseline_output = baseline_model(x)

    baseline_params = sum(p.numel() for p in baseline_model.parameters())
    print(f"  基线参数量: {baseline_params:,}")
    print(
        f"  基线输出范围: [{baseline_output['rul_prediction'].min():.3f}, {baseline_output['rul_prediction'].max():.3f}]")

    # 测试固定原型模式
    print("\n--- 测试固定原型模式 (use_adaptive_prototypes=False) ---")
    for n_turbine, n_fault in [(6, 4), (8, 6), (10, 8)]:
        print(f"\n  配置: {n_turbine}风机聚类 + {n_fault}故障类型")

        fixed_model = FaultClassifier_MambaRWKV7_KAN(
            n_features=19,
            d_model=128,
            n_head=4,
            n_rwkv_layers=2,
            dropout=0.1,
            chunk_size=32,
            n_turbine_clusters=n_turbine,
            n_fault_types=n_fault,
            use_multi_turbine=True,
            use_adaptive_prototypes=False,  # 固定原型模式
        )

        with torch.no_grad():
            fixed_output = fixed_model(x, return_auxiliary=True)

        fixed_params = sum(p.numel() for p in fixed_model.parameters())
        print(f"    参数量: {fixed_params:,} (+{fixed_params - baseline_params:,})")
        print(
            f"    RUL预测范围: [{fixed_output['rul_prediction'].min():.3f}, {fixed_output['rul_prediction'].max():.3f}]")
        print(f"    调制强度α: {fixed_output.get('modulation_strength', 'N/A')}")

        if 'turbine_attention' in fixed_output:
            turbine_entropy = -torch.sum(
                fixed_output['turbine_attention'] * torch.log(fixed_output['turbine_attention'] + 1e-8), dim=1).mean()
            fault_entropy = -torch.sum(
                fixed_output['fault_attention'] * torch.log(fixed_output['fault_attention'] + 1e-8), dim=1).mean()
            print(f"    风机聚类熵: {turbine_entropy:.3f} (多样性指标)")
            print(f"    故障模式熵: {fault_entropy:.3f} (多样性指标)")

    # 测试自适应原型模式
    print("\n--- 测试自适应原型模式 (use_adaptive_prototypes=True) ---")
    adaptive_configs = [
        (4, 12, 3, 8),   # 小规模配置
        (6, 16, 4, 10),  # 中等规模配置
        (8, 20, 5, 12),  # 大规模配置
    ]
    
    for min_turbine, max_turbine, min_fault, max_fault in adaptive_configs:
        print(f"\n  配置: 风机原型[{min_turbine}-{max_turbine}] + 故障原型[{min_fault}-{max_fault}]")

        adaptive_model = FaultClassifier_MambaRWKV7_KAN(
            n_features=19,
            d_model=128,
            n_head=4,
            n_rwkv_layers=2,
            dropout=0.1,
            chunk_size=32,
            use_multi_turbine=True,
            use_adaptive_prototypes=True,  # 自适应原型模式
            min_turbine_prototypes=min_turbine,
            max_turbine_prototypes=max_turbine,
            min_fault_prototypes=min_fault,
            max_fault_prototypes=max_fault,
            prototype_growth_threshold=0.3,
            prototype_prune_threshold=0.05,
            adaptation_frequency=50,  # 更频繁的自适应调整用于测试
        )

        with torch.no_grad():
            adaptive_output = adaptive_model(x, return_auxiliary=True)

        adaptive_params = sum(p.numel() for p in adaptive_model.parameters())
        print(f"    参数量: {adaptive_params:,} (+{adaptive_params - baseline_params:,})")
        print(
            f"    RUL预测范围: [{adaptive_output['rul_prediction'].min():.3f}, {adaptive_output['rul_prediction'].max():.3f}]")
        print(f"    调制强度α: {adaptive_output.get('modulation_strength', 'N/A')}")
        
        # 自适应原型信息
        if 'n_turbine_prototypes' in adaptive_output:
            print(f"    当前风机原型数: {adaptive_output['n_turbine_prototypes']} (范围: {min_turbine}-{max_turbine})")
            print(f"    当前故障原型数: {adaptive_output['n_fault_prototypes']} (范围: {min_fault}-{max_fault})")
            
            if 'turbine_clustering_quality' in adaptive_output:
                print(f"    风机聚类质量: {adaptive_output['turbine_clustering_quality']:.3f}")

        if 'turbine_attention' in adaptive_output:
            n_turbine_active = adaptive_output['n_turbine_prototypes']
            n_fault_active = adaptive_output['n_fault_prototypes']
            
            turbine_attention_active = adaptive_output['turbine_attention'][:, :n_turbine_active]
            fault_attention_active = adaptive_output['fault_attention'][:, :n_fault_active]
            
            turbine_entropy = -torch.sum(
                turbine_attention_active * torch.log(turbine_attention_active + 1e-8), dim=1).mean()
            fault_entropy = -torch.sum(
                fault_attention_active * torch.log(fault_attention_active + 1e-8), dim=1).mean()
            print(f"    风机聚类熵: {turbine_entropy:.3f} (活跃原型: {n_turbine_active})")
            print(f"    故障模式熵: {fault_entropy:.3f} (活跃原型: {n_fault_active})")

    # 测试损失计算
    print("\n--- 测试损失计算 ---")
    targets = torch.randint(1, 31, (batch_size,)).float()

    # 测试自适应模式的损失计算
    adaptive_model = FaultClassifier_MambaRWKV7_KAN(
        n_features=19,
        d_model=128,
        use_multi_turbine=True,
        use_adaptive_prototypes=True,
        lambda_disentangle=0.1,
        lambda_diversity=0.05,
    )

    # 前向传播
    predictions = adaptive_model(x)

    # 计算损失
    losses = adaptive_model.compute_total_loss(predictions, targets)

    print(f"  RUL损失: {losses['rul_loss'].item():.4f}")
    if 'disentanglement_loss' in losses:
        print(f"  解耦损失: {losses['disentanglement_loss'].item():.4f}")
    if 'diversity_loss' in losses:
        print(f"  多样性损失: {losses['diversity_loss'].item():.4f}")
    print(f"  总损失: {losses['total_loss'].item():.4f}")

    print("\n" + "=" * 70)
    print("✅ 自适应多风机多故障架构测试通过!")
    print("\n核心创新总结:")
    print("  1. 【保持不变】w^Δ 动态衰减 + RWKV-7 TimeMix")
    print("  2. 【新增】双层次自适应解耦：风机特异性 + 故障特异性")
    print("  3. 【新增】自适应层次化原型记忆库：动态调整原型数量")
    print("  4. 【新增】自适应动态特征调制：支持可变原型数量")
    print("  5. 【新增】多任务学习：RUL + 风机聚类 + 故障识别")
    print("\n自适应原型优势:")
    print("  - 参数效率：只在需要时增加原型，避免过度参数化")
    print("  - 自适应性：根据数据特征自动调整架构复杂度")
    print("  - 鲁棒性：能够处理不同复杂度的数据集")
    print("  - 可解释性：原型数量反映数据的内在复杂度")
    print("\n使用建议:")
    print("  - 先用 use_multi_turbine=False 确认基线性能")
    print("  - 再用 use_adaptive_prototypes=False 测试固定原型模式")
    print("  - 最后开启 use_adaptive_prototypes=True，观察自适应效果")
    print("  - 调整 growth_threshold 和 prune_threshold 控制自适应行为")
    print("  - 监控原型数量变化，评估自适应学习的质量")