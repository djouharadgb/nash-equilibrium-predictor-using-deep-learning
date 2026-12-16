# =====================================================================
# Cells to paste into notebooks/02_training.ipynb  (GPU-ready training)
# Each "# %%" block = one notebook cell.
# =====================================================================

# %% 1) Imports + GPU detection
import sys, time, json, os
sys.path.insert(0, "..")                       # notebook is in notebooks/, code is at the root
import torch
from part2_nn.dataset import make_loaders, to_device
from part2_nn.model import EquivariantNashNet, FlatMLP, count_parameters
from part2_nn.losses import compute_loss, evaluate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU only")
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True   # faster matmuls on RTX 30xx/40xx, no visible precision loss
    torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(0)

# %% 2) Data  (pin_memory=True automatically when a GPU is there -> faster CPU->GPU copies)
loaders = make_loaders("../data", batch_size=256, num_workers=0)   # num_workers=0: safest on Windows/Jupyter
# For the MLP baseline: make_loaders("../data", batch_size=256, pad_to=(6, 6), augment=True)

# %% 3) Training function
def train(model, loaders, loss_kind="combined", lam=1.0, epochs=30, lr=1e-3,
          use_amp=False, save_path=None):
    model = model.to(device)                                       # weights on the GPU
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # Mixed precision (optional): bfloat16 autocast, no GradScaler needed.
    amp_ok = use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    history, best = [], float("inf")
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); run = {"loss": 0, "dist": 0, "gap": 0}; nb = 0
        for batch in loaders["train"]:
            batch = to_device(batch, device)                      # whole batch to the GPU
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                x, y = model(batch["G"], batch["row_mask"], batch["col_mask"])
            # loss computed in float32 for stable regrets
            loss, info = compute_loss(x.float(), y.float(), batch, kind=loss_kind, lam=lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k in run: run[k] += info[k]
            nb += 1
        sched.step()
        val = evaluate(model, loaders["val"], device)
        row = {"epoch": ep, **{f"train_{k}": v / nb for k, v in run.items()},
               "val_gap": val["mean_gap"], "val_dist": val["mean_dist_l1"],
               "val_eps@0.05": val["eps_nash@0.05"], "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(row)
        if save_path and val["mean_gap"] < best:                  # keep the best model on val
            best = val["mean_gap"]
            torch.save(model.state_dict(), save_path)
    return history

# %% 4) Example run (equivariant model, combined loss)
os.makedirs("../models", exist_ok=True)
model = EquivariantNashNet(d=64, n_layers=5)
print("parameters:", count_parameters(model))
hist = train(model, loaders, loss_kind="combined", epochs=30, save_path="../models/equiv_combined.pt")
json.dump(hist, open("../models/equiv_combined_history.json", "w"), indent=1)

# %% 5) Reload later (works on a CPU-only machine too thanks to map_location)
# model = EquivariantNashNet(d=64, n_layers=5)
# model.load_state_dict(torch.load("../models/equiv_combined.pt", map_location=device))
# model.to(device).eval()
