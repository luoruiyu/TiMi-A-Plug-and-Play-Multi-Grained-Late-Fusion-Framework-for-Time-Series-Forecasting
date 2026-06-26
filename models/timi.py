"""
TiMi Stable Baseline: RevIN + Static Text Injector + Noisy TMoE + Pooled SMoE
预备添加：带门控的原型重编程模块
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class SemanticAlignmentGate(nn.Module):
    def __init__(self, d_model, text_dim, temperature=0.1,init_bias=-2.0):
        super().__init__()
        # 将文本特征投影到时间序列的维度空间，以便对齐计算
        self.text_proj = nn.Linear(text_dim, d_model)
        # 温度系数：非常关键！用于打破梯度饱和，让 Sigmoid 输出更靠近 0 或 1 (硬门控)
        self.temperature = temperature
        self.bias = nn.Parameter(torch.tensor([init_bias]))
    def forward(self, ts_features, text_emb):
        """
        ts_features: [batch_size, seq_len, d_model]
        text_emb: [batch_size, text_dim]
        """
        # 1. 文本映射到 d_model 空间: [batch_size, d_model]
        text_proj = self.text_proj(text_emb)
        
        # 2. 将时间序列在序列长度维度上做平均池化，提取全局上下文: [batch_size, d_model]
        ts_pooled = ts_features.mean(dim=1)
        
        # 3. 计算两者在批次维度上的余弦相似度: [batch_size]
        # 相似度范围在 [-1, 1] 之间。无关文本通常正交趋近于 0，负面文本趋近于负数。
        cos_sim = F.cosine_similarity(text_proj, ts_pooled, dim=-1)
        self.last_cos_sim = cos_sim.detach().cpu().float()
        hard_mask = (cos_sim > 0.0).float().detach()
        # 4. 通过带有温度调节的 Sigmoid 激活函数，将其转换为 [0, 1] 的门控权重
        # 如果相似度低，除以 temperature(0.1) 会变成一个很大的负数，Sigmoid 就会死死压在 0 上！
        gate_logits = (cos_sim / self.temperature) + self.bias
        gate = torch.sigmoid(gate_logits)
        gate = gate * hard_mask
        # 调整形状为 [batch_size, 1, 1]，方便后续与三维张量直接广播相乘
        return gate.unsqueeze(1).unsqueeze(2)

# ══════════════════════════════════════════════════════════════════════════════
# RevIN
# ══════════════════════════════════════════════════════════════════════════════
class RevIN(nn.Module):
    def __init__(self, num_features=1, eps=1e-5, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        dim = tuple(range(1, x.ndim - 1)) if x.ndim == 3 else (1,)
        self.mean = torch.mean(x, dim=dim, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        # 🚀 强制统计量对齐输入 x 的数据类型 (Float16 或 Float32)
        x = (x - self.mean.to(x.dtype)) / self.stdev.to(x.dtype)
        if self.affine:
            w = self.affine_weight.to(x.device)
            b = self.affine_bias.to(x.device)
            x = x * w + b
        return x

    def _denormalize(self, x):
        if self.affine:
            w = self.affine_weight.to(x.device)
            b = self.affine_bias.to(x.device)
            x = (x - b) / (w + self.eps*self.eps)
        # 🚀 强制统计量对齐输出 x 的数据类型
        x = x * self.stdev.to(x.dtype) + self.mean.to(x.dtype)
        
        return x


# ══════════════════════════════════════════════════════════════════════════════
# Patch Embedding
# ══════════════════════════════════════════════════════════════════════════════
class PatchEmbed(nn.Module):
    def __init__(self, patch_len=16, stride=8, d_model=256, dropout=0.1, in_channels=1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        # 展平后的维度：每个 patch 长度 * 通道数
        self.proj = nn.Linear(patch_len * in_channels, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (B, L, C)
        # 必须在 dim=1 (时间维度) 上进行 unfold -> (B, N, C, patch_len)
        x = x.unfold(1, self.patch_len, self.stride)
        # 将通道数和 patch_len 融合 -> (B, N, C * patch_len)
        x = x.reshape(x.size(0), x.size(1), -1)
        return self.drop(self.proj(x))

# ══════════════════════════════════════════════════════════════════════════════
# Expert (FFN)
# ══════════════════════════════════════════════════════════════════════════════
class Expert(nn.Module):
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
# TMoE (单门控 + 噪声，带空专家选项)
# ══════════════════════════════════════════════════════════════════════════════
class TMoE(nn.Module):
    def __init__(self, d_model, text_dim=512, n_experts=4, d_ff=None,
                 dropout=0.1, noise_std=0.1, use_null_expert=False):
        super().__init__()
        self.use_null_expert = use_null_expert
        # 如果启用空专家，则增加一个专家（总数为 n_experts+1），最后一个专家输出零
        self.n_experts = n_experts + 1 if use_null_expert else n_experts
        self.gate = nn.Linear(text_dim, self.n_experts, bias=False)
        self.noise_std = noise_std
        self.experts = nn.ModuleList([Expert(d_model, d_ff, dropout) for _ in range(self.n_experts)])
        self.drop = nn.Dropout(dropout)
        # 空专家不需要学习，但保留以统一索引

    def forward(self, x, h_txt):
        clean_logits = self.gate(h_txt)
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(clean_logits) * self.noise_std
            logits = clean_logits + noise
        else:
            logits = clean_logits
        gw = F.softmax(logits, dim=-1).to(x.dtype)
        # 计算专家输出（空专家输出零，若存在）
        expert_outs = []
        for i in range(self.n_experts):
            if self.use_null_expert and i == self.n_experts - 1:
                expert_outs.append(torch.zeros_like(x))  # 空专家输出零
            else:
                expert_outs.append(self.experts[i](x))
        expert_outs = torch.stack(expert_outs, dim=1)  # (B, E, N, D)
        out = torch.einsum('be,bend->bnd', gw, expert_outs)
        return self.drop(out)


# ══════════════════════════════════════════════════════════════════════════════
# SMoE (池化路由)
# ══════════════════════════════════════════════════════════════════════════════
class SMoE(nn.Module):
    def __init__(self, d_model, n_experts=4, d_ff=None, dropout=0.1):
        super().__init__()
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, d_ff, dropout) for _ in range(n_experts)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        g_input = x.mean(dim=1)  # (B, D)
        gw = F.softmax(self.gate(g_input), dim=-1).to(x.dtype)
        expert_outs = torch.stack([e(x) for e in self.experts], dim=1)
        out = torch.einsum('be,bend->bnd', gw, expert_outs)
        return self.drop(out)


# ══════════════════════════════════════════════════════════════════════════════
# Self-Attention
# ══════════════════════════════════════════════════════════════════════════════
class MHA(nn.Module):
    def __init__(self, d_model, n_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = F.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dk), dim=-1)
        a = a.to(v.dtype)
        a = self.drop(a)
        return self.out((a @ v).transpose(1, 2).contiguous().view(B, N, D))


# ══════════════════════════════════════════════════════════════════════════════
# 原型重编程 (带门控，暂不启用)
# ══════════════════════════════════════════════════════════════════════════════
class GatedPrototypeReprogramming(nn.Module):
    def __init__(self, d_model, d_text=1024, n_heads=8, num_prototypes=32, dropout=0.1):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, d_model) * 0.02)
        self.text_proj = nn.Linear(d_text, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        # 门控网络：输入时序全局表示 + 文本嵌入
        self.gate = nn.Sequential(
            nn.Linear(d_model + d_text, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        # 零初始化
        nn.init.zeros_(self.text_proj.weight)
        nn.init.zeros_(self.text_proj.bias)
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, text_emb=None):
        B, N, D = x.shape
        proto = self.prototypes.unsqueeze(0).expand(B, -1, -1)  # (B, P, D)
        if text_emb is not None:
            text_emb = text_emb.to(x.dtype)
            text_bias = self.text_proj(text_emb).unsqueeze(1)   # (B, 1, D)
            proto = proto + text_bias
        out, _ = self.cross_attn(x, proto, proto)
        # 门控
        if text_emb is not None:
            x_mean = x.mean(dim=1)  # (B, D)
            gate_input = torch.cat([x_mean, text_emb], dim=-1)
            gate_val = self.gate(gate_input)  # (B, 1)
            out = gate_val.unsqueeze(1) * out
        return self.drop(out)



# ══════════════════════════════════════════════════════════════════════════════
# TiMi Encoder Layer (完美版：实装 ReZero 护盾)
# ══════════════════════════════════════════════════════════════════════════════
class TiMiLayer(nn.Module):
    def __init__(self, d_model, n_heads=8, text_dim=1024, n_experts=4,
                 dropout=0.1, noise_std=0.1, use_injector=True,
                 use_reprogramming=False, num_prototypes=32,use_smoe=True):
        super().__init__()
        self.use_injector = use_injector
        self.use_reprogramming = use_reprogramming

        self.attn = MHA(d_model, n_heads, dropout)
        self.tmoe = TMoE(d_model, text_dim, n_experts, d_ff=4*d_model, dropout=dropout, noise_std=noise_std)
        self.smoe = SMoE(d_model, n_experts, d_ff=4*d_model, dropout=dropout)
        if use_smoe:
            self.smoe = SMoE(d_model, n_experts, d_ff=4*d_model, dropout=dropout)
        else:
            # 这里的 Expert 就是您前面定义的，等价于 PatchTST 里的 FFN
            self.smoe = Expert(d_model, d_ff=4*d_model, dropout=dropout)

        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        # 🚀 占坑：定义两个可学习的“音量旋钮”，初始全部设为 0
        # 🚀 给一个微小的正向初始值，打破 ReLU 的梯度死亡屏障
        self.tmoe_alpha = nn.Parameter(torch.tensor(0.1))
        self.reprog_alpha = nn.Parameter(torch.tensor(0.1))
        self.inj_alpha = nn.Parameter(torch.tensor(0.1))

        self.semantic_gate = SemanticAlignmentGate(d_model, text_dim, temperature=0.1)

        #self.text_alpha = nn.Parameter(torch.tensor(0.1))

        if use_injector:
            self.text_injector = nn.Sequential(
                nn.Linear(text_dim, 256), nn.GELU(), nn.Linear(256, d_model)
            )
            # Injector 最后一层零初始化，本身就是一种防爆手段
            nn.init.zeros_(self.text_injector[-1].weight)
            nn.init.zeros_(self.text_injector[-1].bias)

        if use_reprogramming:
            self.reprogramming = GatedPrototypeReprogramming(
                d_model, d_text=text_dim, n_heads=n_heads,
                num_prototypes=num_prototypes, dropout=dropout
            )


    def forward(self, x, text_emb=None):
        x = x + self.drop(self.attn(self.n1(x)))
        nx = self.n2(x)

        # 兜底的主干分支（PatchTST 等价部分）
        mmoe = self.smoe(nx)
        self.last_gate = None
        # 文本注入
        if text_emb is not None:
            dynamic_gate = self.semantic_gate(nx, text_emb)
            self.last_gate = dynamic_gate
            if self.use_injector:
                text_bias = self.text_injector(text_emb.to(nx.dtype)).unsqueeze(1)
                text_contribution = dynamic_gate * text_bias
                mmoe = mmoe + self.inj_alpha*text_contribution

        # 🚀 门控重编程：乘上 reprog_alpha 护盾
            if self.use_reprogramming and hasattr(self, 'reprogramming'):
                nx_rep = self.reprogramming(nx, text_emb)
                text_contribution = dynamic_gate * nx_rep
                mmoe = mmoe + self.reprog_alpha*text_contribution

            
            mmoe = mmoe + self.tmoe_alpha * dynamic_gate * self.tmoe(nx, text_emb.to(nx.dtype))

        return x + self.drop(mmoe)
    

# ══════════════════════════════════════════════════════════════════════════════
# TiMi (full model)
# ══════════════════════════════════════════════════════════════════════════════
class TiMi(nn.Module):
    def __init__(self, L, H, text_dim=1024, d_model=256, n_heads=8, n_layers=2,
                 n_experts=4, dropout=0.1, noise_std=0.1,use_injector=False,
                 use_reprogramming=False, num_prototypes=32, use_revin=True,use_smoe=True):
        super().__init__()
        self.use_revin = use_revin
        if use_revin:
            self.revin = RevIN(num_features=1, affine=False)

        pl, st = min(16, max(2, L // 2)), min(8, max(1, L // 4))
        self.patch = PatchEmbed(pl, st, d_model, dropout, in_channels=7)
        N = (L - pl) // st + 1
        self.pe = nn.Parameter(torch.randn(1, N, d_model) * 0.02)

        self.layers = nn.ModuleList([
            TiMiLayer(d_model=d_model, n_heads=n_heads, text_dim=text_dim,
                      n_experts=n_experts, dropout=dropout, noise_std=noise_std,
                      use_injector=use_injector,
                      use_reprogramming=use_reprogramming,
                      num_prototypes=num_prototypes,
                      use_smoe=use_smoe)
            for _ in range(n_layers)
        ])


        self.norm_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(N * d_model, H)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, text_emb=None):
        if self.use_revin:
            x_val = x[:, :, 0:1]  # 仅提取目标数值 (B, L, 1)
            x_time = x[:, :, 1:]  # 提取 6 个时间特征 (B, L, 6)
            
            x_val = self.revin(x_val, 'norm') # 仅归一化数值！
            x = torch.cat([x_val, x_time], dim=-1) # 拼回 (B, L, 7) 喂给 Patch

        x = self.patch(x) + self.pe[:, :x.size(1)].to(x.dtype)

        for l in self.layers:
            x = l(x, text_emb)
        out = self.head(self.norm_final(x).flatten(start_dim=1))
    

        if self.use_revin:
            out = out.unsqueeze(-1)
            out = self.revin(out, 'denorm')
            out = out.squeeze(-1)
        return out



# ══════════════════════════════════════════════════════════════════════════════
# PatchTST
# ══════════════════════════════════════════════════════════════════════════════
class PatchTST(nn.Module):
    def __init__(self, L, H, d_model=256, n_heads=8, n_layers=2, dropout=0.1, use_revin=True):
        super().__init__()
        self.use_revin = use_revin
        if use_revin:
            self.revin = RevIN(num_features=1, affine=False)

        pl, st = min(16, max(2, L // 2)), min(8, max(1, L // 4))
        self.patch = PatchEmbed(pl, st, d_model, dropout, in_channels=1)
        N = (L - pl) // st + 1
        self.pe = nn.Parameter(torch.randn(1, N, d_model) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": MHA(d_model, n_heads, dropout),
                "ffn": nn.Sequential(
                    nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(4*d_model, d_model)),
                "n1": nn.LayerNorm(d_model), "n2": nn.LayerNorm(d_model),
                "drop": nn.Dropout(dropout),
            }) for _ in range(n_layers)
        ])
        self.norm_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(N * d_model, H)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (B, L, 1) 单通道
        if self.use_revin:
            x = self.revin(x, 'norm')

        x = self.patch(x) + self.pe[:, :x.size(1)].to(x.dtype)
        for l in self.layers:
            x = x + l["drop"](l["attn"](l["n1"](x)))
            x = x + l["drop"](l["ffn"](l["n2"](x)))

        out = self.head(self.norm_final(x).flatten(start_dim=1))  # (B, H)
        if self.use_revin:
            out = out.unsqueeze(-1)
            out = self.revin(out, 'denorm')
            out = out.squeeze(-1)
        return out
    
