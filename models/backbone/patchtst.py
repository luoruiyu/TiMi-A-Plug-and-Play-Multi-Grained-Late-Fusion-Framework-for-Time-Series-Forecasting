import math
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self.proj = nn.Linear(patch_len * in_channels, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x.unfold(1, self.patch_len, self.stride)
        x = x.reshape(x.size(0), x.size(1), -1)
        return self.drop(self.proj(x))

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
# 标准化基座：PatchTST Backbone
# ══════════════════════════════════════════════════════════════════════════════
class PatchTSTBackbone(nn.Module):
    def __init__(self, L, H, d_model=256, n_heads=8, n_layers=2, dropout=0.1, use_revin=True, in_channels=7):
        super().__init__()
        self.use_revin = use_revin
        self.in_channels = in_channels
        
        if use_revin:
            self.revin = RevIN(num_features=1, affine=False)

        pl, st = min(16, max(2, L // 2)), min(8, max(1, L // 4))
        self.patch = PatchEmbed(pl, st, d_model, dropout, in_channels=in_channels)
        N = (L - pl) // st + 1
        self.pe = nn.Parameter(torch.randn(1, N, d_model) * 0.02)
        
        # 使用普通的 MHA 和 FFN 作为基座的 Encoder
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

    def forward_features(self, x):
        """
        x: (B, L, in_channels)
        返回: (B, N_patches, d_model) 融合前的深层时序特征
        """
        if self.use_revin:
            x_val = x[:, :, 0:1]  # 仅提取目标数值并归一化 (B, L, 1)
            x_val = self.revin(x_val, 'norm')
            if self.in_channels > 1:
                x_time = x[:, :, 1:]  # 提取时间特征 (B, L, C-1)
                x = torch.cat([x_val, x_time], dim=-1) # 拼回用于 Patch
            else:
                x = x_val

        x = self.patch(x) + self.pe[:, :x.size(1)].to(x.dtype)
        
        for l in self.layers:
            x = x + l["drop"](l["attn"](l["n1"](x)))
            x = x + l["drop"](l["ffn"](l["n2"](x)))

        return self.norm_final(x)

    
    def forward_head(self, features):
        """
        features: (B, N_patches, d_model) 融合多模态后的特征
        返回: (B, H) 最终预测结果
        """
        out = self.head(features.flatten(start_dim=1))
        
        if self.use_revin:
            out = out.unsqueeze(-1)
            # 这里会自动调用 forward_features 时存下的 mean 和 stdev
            out = self.revin(out, 'denorm')
            out = out.squeeze(-1)
            
        return out

    
    def forward(self, x):
        features = self.forward_features(x)
        return self.forward_head(features)