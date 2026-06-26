import torch
import torch.nn as nn
from models.layers.Transformer_EncDec import Encoder, EncoderLayer
from models.layers.SelfAttention_Family import FullAttention, AttentionLayer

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
    
class iTransformerBackbone(nn.Module):
    def __init__(self, L, H, d_model=512, n_heads=8, e_layers=3, dropout=0.1, in_channels=7, use_revin=True):
        super().__init__()
        self.use_revin = use_revin
        self.in_channels = in_channels
        if use_revin:
            self.revin = RevIN(num_features=in_channels, affine=False)
            
        # iTransformer 核心：将 L 长度的时间序列通过线性层映射为 d_model
        self.enc_embedding = nn.Sequential(
            nn.Linear(L, d_model),
            nn.Dropout(dropout)
        )
        
        # 原始的 Transformer Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, attention_dropout=dropout, output_attention=False), 
                        d_model, n_heads),
                    d_model, 4 * d_model, dropout, activation="gelu"
                ) for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model)
        )
        
        # 预测头：把 d_model 映射回 Horizon H
        self.project = nn.Linear(d_model, H, bias=True)

    def forward_features(self, x):
        """
        x: [B, L, C]
        iTransformer 会把 C 当作 Token 数量
        返回: [B, C, d_model] 的深层特征
        """
        if self.use_revin:
            x = self.revin(x, 'norm')
            
        # 转置：把 C 放到前面 -> [B, C, L]
        x_inv = x.permute(0, 2, 1) 
        
        # Embedding: [B, C, L] -> [B, C, d_model]
        x_enc = self.enc_embedding(x_inv)
        
        # Encoder 提取特征
        features, _ = self.encoder(x_enc, attn_mask=None)
        return features # [B, in_channels, d_model]

    def forward_head(self, features):
        """
        features: [B, C, d_model] 融合了多模态后的特征
        """
        # 预测：[B, C, d_model] -> [B, C, H]
        dec_out = self.project(features)
        
        # 转置回原来的形状: [B, H, C]
        dec_out = dec_out.permute(0, 2, 1)
        
        if self.use_revin:
            dec_out = self.revin(dec_out, 'denorm')
            
        return dec_out[:, :, -1]
    
    def forward(self, x):
        features = self.forward_features(x)
        return self.forward_head(features)