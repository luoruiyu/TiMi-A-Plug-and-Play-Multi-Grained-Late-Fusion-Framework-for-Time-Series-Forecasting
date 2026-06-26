#!/usr/bin/env python3
"""Full TiMi Macro Late-Fusion Experiment Pipeline"""

import csv, json, os, sys, time, copy
import torch, numpy as np
from collections import defaultdict
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataloader import TiMiDataset, PatchTSTDataset


from models.backbone.patchtst import PatchTSTBackbone
from models.backbone.autoformer import AutoformerBackbone
from models.backbone.itransformer import iTransformerBackbone 
from models.timi_wrapper import TiMiWrapper

SEED = 42
TEXT_DIM = 1024

FREQ = {"Agriculture":"monthly","Climate":"monthly","Economy":"monthly",
        "Energy":"weekly","Health_US":"weekly","Environment":"daily",
        "Security":"monthly","SocialGood":"monthly","Traffic":"monthly"}
LOOKBACK = {"monthly":8, "weekly":24, "daily":96}
HORIZONS = {
    "Agriculture": [6,8,10,12], "Climate": [6,8,10,12], "Economy": [6,8,10,12],
    "Energy": [12,24,36,48], "Environment": [48,96,192,336],
    "Health_US": [12,24,36,48], "Security": [6,8,10,12],
    "SocialGood": [6,8,10,12], "Traffic": [6,8,10,12],
}


def get_model(L, H, d_model, backbone_name, fusion_strategy):
    """🚀 核心工厂模式：动态组装基座与融合器"""
    
    
    in_channels = 1 if fusion_strategy == "baseline" else 7
    
    # 1. 实例化基座
    if backbone_name == "patchtst":
        backbone = PatchTSTBackbone(L, H, d_model=d_model, in_channels=in_channels)
    elif backbone_name == "autoformer":
        backbone = AutoformerBackbone(L, H, d_model=d_model, in_channels=in_channels)
    elif backbone_name == "itransformer":
        backbone = iTransformerBackbone(L, H, d_model=d_model, in_channels=in_channels)
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    # 2. 如果是基线模型，直接返回纯基座
    if fusion_strategy == "baseline":
        return backbone

    # 3. 组装 TiMiWrapper
    use_inj = fusion_strategy in ["timi_inj", "timi_hybrid"]
    use_rep = fusion_strategy in ["timi_reprog", "timi_hybrid"]
    
    
    model = TiMiWrapper(backbone, text_dim=TEXT_DIM, d_model=d_model,
                        use_injector=use_inj, use_reprogramming=use_rep,
                        use_tmoe=False, # 如果你想开TMoE可以设为True
                        noise_margin=0.1) 
    return model

def train_model(ds, H, backbone_name, fusion_strategy, cfg, epochs=30, patience=8):
    L = LOOKBACK[FREQ[ds]]
    d_model = cfg["d_model"]
    bs = cfg["bs"] 
    
    is_timi = (fusion_strategy != "baseline")
    torch.manual_seed(SEED); np.random.seed(SEED)

    # 动态加载数据
    if is_timi:
        tr = DataLoader(TiMiDataset("./data", ds, H, "train"), bs, shuffle=True, num_workers=4, pin_memory=True)
        va = DataLoader(TiMiDataset("./data", ds, H, "val"), bs, shuffle=False, num_workers=4, pin_memory=True)
        te = DataLoader(TiMiDataset("./data", ds, H, "test"), bs, shuffle=False, num_workers=4, pin_memory=True)
    else:
        tr = DataLoader(PatchTSTDataset("./data", ds, H, "train"), bs, shuffle=True, num_workers=4, pin_memory=True)
        va = DataLoader(PatchTSTDataset("./data", ds, H, "val"), bs, shuffle=False, num_workers=4, pin_memory=True)
        te = DataLoader(PatchTSTDataset("./data", ds, H, "test"), bs, shuffle=False, num_workers=4, pin_memory=True)

    # 获取组装好的模型
    model = get_model(L, H, d_model, backbone_name, fusion_strategy).cuda()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda')
    crit = nn.MSELoss()
    
    best_val_mse, wait = float("inf"), 0
    best_model_state = None

    for ep in range(epochs):
        model.train()
        for batch in tr:
            opt.zero_grad()
            if is_timi:
                x_g, y_g, emb = [b.cuda() for b in batch]
                with torch.amp.autocast('cuda'):
                    pred = model(x_g, emb)
                    loss = crit(pred.float(), y_g.float())
            else:
                x_g, y_g = [b.cuda() for b in batch[:2]]
                with torch.amp.autocast('cuda'):
                    pred = model(x_g)
                    loss = crit(pred.float(), y_g.float())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        scheduler.step()

        # 验证阶段
        model.eval()
        val_mse = 0.0
        with torch.no_grad():
            for batch in va:
                if is_timi:
                    x_g, y_g, emb = [b.cuda() for b in batch]
                    with torch.amp.autocast('cuda'):
                        pred_g = model(x_g, emb)
                else:
                    x_g, y_g = [b.cuda() for b in batch[:2]]
                    with torch.amp.autocast('cuda'):
                        pred_g = model(x_g)
                val_mse += crit(pred_g, y_g).item()
        val_mse /= len(va)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            wait = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    # 测试与保存阶段
    model.load_state_dict(best_model_state)
    model.eval()
    test_mse, test_mae = 0.0, 0.0
    
    with torch.no_grad():
        for batch in te:
            if is_timi:
                x_g, y_g, emb = [b.cuda() for b in batch]
                with torch.amp.autocast('cuda'):
                    pred_g = model(x_g, emb)
            else:
                x_g, y_g = [b.cuda() for b in batch[:2]]
                with torch.amp.autocast('cuda'):
                    pred_g = model(x_g)
            test_mse += crit(pred_g, y_g).item()
            test_mae += torch.abs(pred_g - y_g).mean().item()
            
    test_mse /= len(te)
    test_mae /= len(te)

    
    out_dir = f"./outputs/checkpoints/{ds}_{H}"
    os.makedirs(out_dir, exist_ok=True)
    exp_name = f"{backbone_name}_{fusion_strategy}"
    
    # 存模型权重
    torch.save(best_model_state, f"{out_dir}/{exp_name}.pth")
    
    # 存自适应 Alpha 权重（论文画图必备）
    if is_timi:
        alphas = {}
        if hasattr(model, 'inj_alpha'): alphas['inj_alpha'] = model.inj_alpha.item()
        if hasattr(model, 'reprog_alpha'): alphas['reprog_alpha'] = model.reprog_alpha.item()
        if hasattr(model, 'tmoe_alpha'): alphas['tmoe_alpha'] = model.tmoe_alpha.item()
        with open(f"{out_dir}/{exp_name}_alphas.json", "w") as f:
            json.dump(alphas, f, indent=4)

    del model, opt, scaler, crit, best_model_state
    torch.cuda.empty_cache()
    return test_mse, test_mae


def main():
    torch.backends.cudnn.benchmark = True
    
   
    backbones = ["patchtst", 'autoformer', 'itransformer'] 
    fusion_strategies = ["baseline", "timi_inj", "timi_reprog", "timi_hybrid"]
    
    csv_file = "./outputs/full_experiment.csv"
    os.makedirs("./outputs/checkpoints", exist_ok=True)
    
    
    completed_runs = set()
    if os.path.exists(csv_file):
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 记录已完成的组合
                completed_runs.add((row["dataset"], int(row["horizon"]), row["backbone"], row["fusion"]))
        # 以追加模式打开
        f_csv = open(csv_file, "a", newline="")
        writer = csv.DictWriter(f_csv, fieldnames=["dataset", "horizon", "backbone", "fusion", "mse", "mae", "d_model", "bs"])
    else:
        # 新建文件并写表头
        f_csv = open(csv_file, "w", newline="")
        writer = csv.DictWriter(f_csv, fieldnames=["dataset", "horizon", "backbone", "fusion", "mse", "mae", "d_model", "bs"])
        writer.writeheader()

    t0 = time.time()
    total = sum(len(HORIZONS[d]) for d in HORIZONS) * len(backbones) * len(fusion_strategies)
    count = 0

    for ds in HORIZONS:
        cfg_path = f"./outputs/best_hyperparams/{ds}.json"
        if not os.path.exists(cfg_path): continue
        cfg = json.load(open(cfg_path))
        
        for H in HORIZONS[ds]:
            for bb in backbones:
                for fs in fusion_strategies:
                    count += 1
                    label = f"[{count}/{total}] {ds} H={H} | {bb} + {fs}"
                    
                    
                    if (ds, H, bb, fs) in completed_runs:
                        print(f"  {label:<50} ... [SKIPPED (Already done)]")
                        continue
                        
                    print(f"  {label:<50} ... ", end="", flush=True)
                    try:
                        mse, mae = train_model(ds, H, bb, fs, cfg, epochs=30, patience=8)
                        writer.writerow({
                            "dataset": ds, "horizon": H, "backbone": bb, "fusion": fs,
                            "mse": round(mse, 6), "mae": round(mae, 6),
                            "d_model": cfg["d_model"], "bs": cfg["bs"]
                        })
                        f_csv.flush() 
                        print(f"MSE={mse:.4f} MAE={mae:.4f}")
                    except Exception as e:
                        print(f"FAIL: {e}")

    f_csv.close()
    elapsed = (time.time() - t0) / 60
    print(f"\nDone in {elapsed:.1f} min")

if __name__ == "__main__":
    main()