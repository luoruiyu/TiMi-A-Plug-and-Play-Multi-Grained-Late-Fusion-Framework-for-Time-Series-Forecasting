import torch
import torch.nn as nn
from .fusion.semantic_gate import SemanticAlignmentGate
from .fusion.reprogramming import GatedPrototypeReprogramming
from .fusion.tmoe import TMoE

class TiMiWrapper(nn.Module):
    def __init__(self, backbone, text_dim=1024, d_model=64, n_experts=4, dropout=0.1, noise_std=0.1,
                 use_tmoe=True, use_injector=True, use_reprogramming=True, noise_margin=0.1):
        super().__init__()
        # 1. 挂载任意基座 (例如 PatchTSTBackbone)
        self.backbone = backbone
        
        self.use_tmoe = use_tmoe
        self.use_injector = use_injector
        self.use_reprogramming = use_reprogramming
        
        # 2. 智能门控 (含 >0.1 的硬截断)
        self.semantic_gate = SemanticAlignmentGate(d_model, text_dim, temperature=0.1, noise_margin=noise_margin)
        
        # ==========================================
        # 3. 三路融合通道的武器库 & 独立音量旋钮
        # ==========================================
        
        # 通道 0：TMoE (文本路由专家)
        if self.use_tmoe:
            self.tmoe = TMoE(d_model, text_dim, n_experts, d_ff=4*d_model, dropout=dropout, noise_std=noise_std)
            self.tmoe_alpha = nn.Parameter(torch.tensor([0.1]))

        # 通道 1：Injector (轻量级宏观注入)
        if self.use_injector:
            self.text_injector = nn.Sequential(
                nn.Linear(text_dim, 256), nn.GELU(), nn.Linear(256, d_model)
            )
            nn.init.zeros_(self.text_injector[-1].weight)
            nn.init.zeros_(self.text_injector[-1].bias)
            self.inj_alpha = nn.Parameter(torch.tensor([0.1])) 
            
        # 通道 2：Reprogramming (原型重编程)
        if self.use_reprogramming:
            self.reprogramming = GatedPrototypeReprogramming(
                d_model, d_text=text_dim, n_heads=8, num_prototypes=32, dropout=dropout
            )
            self.reprog_alpha = nn.Parameter(torch.tensor([0.1]))

    def forward(self, x, text_emb=None):
        # Step 1: 提取纯时序深层特征 (无论什么基座，都返回 [B, N, D])
        features = self.backbone.forward_features(x)
        
        # Step 2: 多模态晚期融合 (Late Fusion)
        if text_emb is not None:
            # text_emb 需对齐精度
            text_emb = text_emb.to(features.dtype)
            
            # 计算全局门控与降维文本特征
            dynamic_gate, text_proj = self.semantic_gate(features, text_emb)
            self.last_gate = dynamic_gate 
            
            fusion_residual = 0.0
            
            # 【通道 0】: TMoE
            if self.use_tmoe:
                # TMoE 使用原始 text_emb 算门控，对 features 进行处理
                fusion_residual = fusion_residual + self.tmoe_alpha * dynamic_gate * self.tmoe(features, text_emb)
            
            # 【通道 1】: 轻量级偏置注入 (inj)
            if self.use_injector:
                # 注入经过投影的特征
                text_bias = self.text_injector(text_emb).unsqueeze(1)
                fusion_residual = fusion_residual + self.inj_alpha * dynamic_gate * text_bias
                
            # 【通道 2】: 深层微观重塑 (reprog)
            if self.use_reprogramming:
                rep_features = self.reprogramming(features, text_emb)
                fusion_residual = fusion_residual + self.reprog_alpha * dynamic_gate * rep_features
                
            # 物理叠加：基座特征 + 多通道混合残差
            features = features + fusion_residual

        # Step 3: 运行预测头输出最终结果
        out = self.backbone.forward_head(features)
        return out