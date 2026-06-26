import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from models.layers.Autoformer_EncDec import series_decomp, Encoder, EncoderLayer, Decoder, DecoderLayer,my_Layernorm
from models.layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer 

class TokenEmbedding(nn.Module):
    """提取自原版 embed.py 的简易版 Embedding，无需 x_mark"""
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        # PyTorch 1.5.0+ padding
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=1, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        # x: [B, L, C] -> permute -> Conv1d -> permute back
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x

class AutoformerBackbone(nn.Module):
    def __init__(self, L, H, d_model=512, in_channels=7, out_channels=1, 
                 n_heads=8, e_layers=2, d_layers=1, moving_avg=25, dropout=0.1):
        super().__init__()
        self.L = L
        self.H = H
        self.out_channels = out_channels
        self.label_len = L // 2  # Decoder 所需的历史参照长度

        # 1. 序列分解模块
        self.decomp = series_decomp(moving_avg)
        
        # 2. 简化的 Embedding (抛弃 x_mark，直接将输入特征映射到 d_model)
        self.enc_embedding = TokenEmbedding(c_in=in_channels, d_model=d_model)
        self.dec_embedding = TokenEmbedding(c_in=in_channels, d_model=d_model)
        
        # 3. 构建 Encoder
        # 这里用占位符指代注意力机制
        self.encoder = Encoder(
            [
                EncoderLayer(
                    # 替换为您源码中的 AutoCorrelationLayer
                    attention=nn.MultiheadAttention(d_model, n_heads, batch_first=True), 
                    d_model=d_model,
                    d_ff=4*d_model,
                    moving_avg=moving_avg,
                    dropout=dropout,
                    activation="gelu"
                ) for _ in range(e_layers)
            ],
            norm_layer=my_Layernorm(d_model)
        )
        
        # 4. 构建 Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    self_attention=nn.MultiheadAttention(d_model, n_heads, batch_first=True),
                    cross_attention=nn.MultiheadAttention(d_model, n_heads, batch_first=True),
                    d_model=d_model,
                    c_out=out_channels, # Decoder 会直接将趋势项投射为 out_channels
                    d_ff=4*d_model,
                    moving_avg=moving_avg,
                    dropout=dropout,
                    activation="gelu",
                ) for _ in range(d_layers)
            ],
            norm_layer=my_Layernorm(d_model),
            projection=nn.Linear(d_model, out_channels, bias=True)
        )

    def forward_features(self, x):
        """
        x: [B, L, C] 
        """
        # 1. 提取出季节项和趋势项
        seasonal_init, trend_init = self.decomp(x)
        
        self.x_cache = x
        self.seasonal_init = seasonal_init
        self.trend_init = trend_init

        # 2. 对原始输入进行 Embedding 并送入 Encoder
        enc_emb = self.enc_embedding(x)
        
        # 3. 获取 Encoder 深层特征
        # Autoformer Encoder 返回两个值：(输出, attention矩阵)
        features, _ = self.encoder(enc_emb, attn_mask=None)
        
        # 返回深层特征交给 TiMiWrapper 注入文本
        return features # [B, L, d_model]

    def forward_head(self, features):
        """
        features: [B, L, d_model] 此时已经融合了文本残差！
        """
        B = features.size(0)
        
        trend_past = self.trend_init[:, -self.label_len:, 0:self.out_channels]
        seasonal_past = self.seasonal_init[:, -self.label_len:, :]
        
        
        trend_mean = torch.mean(self.x_cache[:, :, 0:self.out_channels], dim=1, keepdim=True).repeat(1, self.H, 1)
        trend_future = trend_mean
        seasonal_future = torch.zeros(B, self.H, self.seasonal_init.size(-1)).to(features.device)
        
       
        dec_trend = torch.cat([trend_past, trend_future], dim=1) # [B, label_len + H, out_channels]
        dec_seasonal = torch.cat([seasonal_past, seasonal_future], dim=1) # [B, label_len + H, in_channels]
        
        dec_emb = self.dec_embedding(dec_seasonal)
        
       
        dec_out, trend_part = self.decoder(dec_emb, cross=features, trend=dec_trend)
        
       
        final_out = dec_out[:, -self.H:, :] + trend_part[:, -self.H:, :]
        
        return final_out.squeeze(-1) # [B, H]
    
    def forward(self, x):
        features = self.forward_features(x)
        return self.forward_head(features)