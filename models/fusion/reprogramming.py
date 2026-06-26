import torch
import torch.nn as nn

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
