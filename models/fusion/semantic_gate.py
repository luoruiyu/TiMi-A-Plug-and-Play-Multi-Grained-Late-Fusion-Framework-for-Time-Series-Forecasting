import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticAlignmentGate(nn.Module):
    def __init__(self, d_model, text_dim, temperature=0.1, noise_margin=0.0):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, d_model)
        self.temperature = temperature
        # 🚀 坚不可摧的 0.1 噪声死区
        self.noise_margin = noise_margin 
        self.bias = nn.Parameter(torch.zeros(1))
        self.last_cos_sim = None

    def forward(self, ts_features, text_emb):
        """
        ts_features: [Batch, Seq_len, d_model] 基座编码器输出的深层特征
        text_emb: [Batch, text_dim] 原始文本向量
        """
        # 1. 维度对齐
        text_proj = self.text_proj(text_emb) 
        
        # 2. 时序特征池化用于相似度计算
        ts_pooled = ts_features.mean(dim=1) 
        
        # 3. 计算余弦相似度并保存记录
        cos_sim = F.cosine_similarity(text_proj, ts_pooled, dim=-1)
        self.last_cos_sim = cos_sim.detach()

        # 4. 物理硬截断 (Noise Margin)
        hard_mask = (cos_sim > self.noise_margin).float().detach()

        # 5. 计算门控值
        gate_logits = (cos_sim / self.temperature) + self.bias
        gate = torch.sigmoid(gate_logits) * hard_mask

        return gate.unsqueeze(1).unsqueeze(2), text_proj