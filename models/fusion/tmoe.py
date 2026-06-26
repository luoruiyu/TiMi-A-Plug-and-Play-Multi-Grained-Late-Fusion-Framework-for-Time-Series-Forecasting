import torch
import torch.nn as nn
import torch.nn.functional as F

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

class TMoE(nn.Module):
    def __init__(self, d_model, text_dim=1024, n_experts=4, d_ff=None,
                 dropout=0.1, noise_std=0.1, use_null_expert=False):
        super().__init__()
        self.use_null_expert = use_null_expert
        self.n_experts = n_experts + 1 if use_null_expert else n_experts
        # 注意：这里的门控是文本特征驱动的
        self.gate = nn.Linear(text_dim, self.n_experts, bias=False)
        self.noise_std = noise_std
        self.experts = nn.ModuleList([Expert(d_model, d_ff, dropout) for _ in range(self.n_experts)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, h_txt):
        """
        x: [B, Seq_len, d_model] 时序特征
        h_txt: [B, text_dim] 文本特征
        """
        clean_logits = self.gate(h_txt)
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(clean_logits) * self.noise_std
            logits = clean_logits + noise
        else:
            logits = clean_logits
            
        gw = F.softmax(logits, dim=-1).to(x.dtype)
        
        expert_outs = []
        for i in range(self.n_experts):
            if self.use_null_expert and i == self.n_experts - 1:
                expert_outs.append(torch.zeros_like(x))  # 空专家输出零
            else:
                expert_outs.append(self.experts[i](x))
                
        expert_outs = torch.stack(expert_outs, dim=1)  # (B, E, N, D)
        out = torch.einsum('be,bend->bnd', gw, expert_outs)
        return self.drop(out)