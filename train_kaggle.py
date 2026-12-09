import struct
import time
import numpy as np
import torch
import torch.nn as nn

# ============================================================================
# 1. CONFIGURATION (Matches engine.cpp line-for-line — DO NOT CHANGE CONSTANTS)
# ============================================================================
DATA_PATH = "/kaggle/input/datasets/ipuhcrack/chess-nnue/combined_data.txt"
OUT_PATH = "/kaggle/working/model.nnue"

HIDDEN = 256
QA = 255
QB = 64
SCALE = 400.0
MAGIC = 0x4E4E5545

BATCH_SIZE = 4096
EPOCHS = 24
LR = 2e-3
WDL_BLEND = 0.0  # 0.0 = pure teacher cp scale (use 0.10-0.15 only on pure BCRB_v2.1 data)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {DEVICE}")

# ============================================================================
# 2. FAST FEN PARSER -> WHITE & BLACK PERSPECTIVE FEATURES
# ============================================================================
PIECE_MAP = {
    'P': (0, 0), 'N': (0, 1), 'B': (0, 2), 'R': (0, 3), 'Q': (0, 4), 'K': (0, 5),
    'p': (1, 0), 'n': (1, 1), 'b': (1, 2), 'r': (1, 3), 'q': (1, 4), 'k': (1, 5),
}

def fen_to_features(fen: str):
    parts = fen.split()
    rows = parts[0].split('/')
    side = 0 if parts[1] == 'w' else 1

    w_feats = []
    b_feats = []
    r = 7
    for row in rows:
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                col, pt = PIECE_MAP[ch]
                sq = r * 8 + f
                w_feats.append((pt if col == 0 else pt + 6) * 64 + sq)
                b_feats.append((pt if col == 1 else pt + 6) * 64 + (sq ^ 56))
                f += 1
        r -= 1

    w_arr = np.full(32, 768, dtype=np.int32)
    b_arr = np.full(32, 768, dtype=np.int32)
    w_arr[:len(w_feats)] = w_feats
    b_arr[:len(b_feats)] = b_feats

    if side == 0:
        return w_arr, b_arr, 1.0
    else:
        return b_arr, w_arr, -1.0

def load_dataset_to_device(path: str, device: torch.device):
    t0 = time.time()
    stm_list, nstm_list, cp_list, wdl_list = [], [], [], []
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) != 3:
                continue
            fen = parts[0].strip()
            w_cp = float(parts[1].strip())
            w_wdl = float(parts[2].strip())

            stm, nstm, sign = fen_to_features(fen)
            stm_cp = w_cp * sign
            stm_wdl = w_wdl if sign > 0 else (1.0 - w_wdl)

            stm_list.append(stm)
            nstm_list.append(nstm)
            cp_list.append(stm_cp)
            wdl_list.append(stm_wdl)

    stm_t = torch.tensor(np.array(stm_list), dtype=torch.long, device=device)
    nstm_t = torch.tensor(np.array(nstm_list), dtype=torch.long, device=device)
    cp_t = torch.tensor(np.array(cp_list), dtype=torch.float32, device=device)
    wdl_t = torch.tensor(np.array(wdl_list), dtype=torch.float32, device=device)
    print(f"Loaded {len(cp_t):,} positions to {device} in {time.time() - t0:.1f}s")
    return stm_t, nstm_t, cp_t, wdl_t

# ============================================================================
# 3. SCReLU NNUE MODEL: (768 -> 256)x2 -> 1
# ============================================================================
class SCReLUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ft = nn.Embedding(769, HIDDEN, padding_idx=768)
        self.ft_bias = nn.Parameter(torch.zeros(HIDDEN))
        self.out = nn.Linear(HIDDEN * 2, 1)

        nn.init.normal_(self.ft.weight[:768], mean=0.0, std=0.05)
        with torch.no_grad():
            self.ft.weight[768].zero_()
        nn.init.normal_(self.out.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.out.bias)

    def forward(self, stm_idx, nstm_idx):
        stm_acc = self.ft(stm_idx).sum(dim=1) + self.ft_bias
        nstm_acc = self.ft(nstm_idx).sum(dim=1) + self.ft_bias

        stm_act = torch.clamp(stm_acc, 0.0, 1.0) ** 2
        nstm_act = torch.clamp(nstm_acc, 0.0, 1.0) ** 2

        hidden = torch.cat([stm_act, nstm_act], dim=1)
        return self.out(hidden).squeeze(-1) * SCALE

# ============================================================================
# 4. FAST GPU TRAINING LOOP
# ============================================================================
stm_all, nstm_all, cp_all, wdl_all = load_dataset_to_device(DATA_PATH, DEVICE)
num_samples = len(cp_all)

model = SCReLUNet().to(DEVICE)

optimizer = torch.optim.AdamW([
    {"params": [model.ft.weight, model.ft_bias], "weight_decay": 1e-4},
    {"params": model.out.parameters(), "weight_decay": 1e-4},
], lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-4)

for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(num_samples, device=DEVICE)
    total_loss = 0.0

    for start in range(0, num_samples, BATCH_SIZE):
        idx = perm[start:start + BATCH_SIZE]
        stm, nstm, cp, wdl = stm_all[idx], nstm_all[idx], cp_all[idx], wdl_all[idx]

        pred_cp = model(stm, nstm)
        pred_wdl = torch.sigmoid(pred_cp / SCALE)
        target_cp_wdl = torch.sigmoid(cp / SCALE)
        target_blend = (1.0 - WDL_BLEND) * target_cp_wdl + WDL_BLEND * wdl

        loss = torch.mean((pred_wdl - target_blend) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            model.ft.weight[:768].clamp_(-1.98, 1.98)
            model.ft.weight[768].zero_()
            model.ft_bias.clamp_(-1.98, 1.98)
            model.out.weight.clamp_(-1.98, 1.98)

        total_loss += loss.item() * len(cp)

    scheduler.step()
    print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {total_loss / num_samples:.6f} | LR: {scheduler.get_last_lr()[0]:.6f}")

# ============================================================================
# 5. EXPORT QUANTIZED NNUE & VERIFY FLOAT VS. INT16 PARITY
# ============================================================================
model.eval().cpu()
with torch.no_grad():
    ft_w_q = torch.round(model.ft.weight[:768] * QA).to(torch.int16).numpy()
    ft_b_q = torch.round(model.ft_bias * QA).to(torch.int16).numpy()
    out_w_q = torch.round(model.out.weight[0] * QB).to(torch.int16).numpy()
    out_b_q = int(torch.round(model.out.bias[0] * QA * QB).item())

with open(OUT_PATH, "wb") as f:
    f.write(struct.pack("<III", MAGIC, 1, HIDDEN))
    f.write(ft_w_q.tobytes())
    f.write(ft_b_q.tobytes())
    f.write(out_w_q.tobytes())
    f.write(struct.pack("<i", out_b_q))

print(f"\nExported {OUT_PATH} ({(12 + ft_w_q.nbytes + ft_b_q.nbytes + out_w_q.nbytes + 4) / 1024:.1f} KB)")

def eval_quantized(stm_arr, nstm_arr):
    stm_acc = ft_b_q.astype(np.int32).copy()
    nstm_acc = ft_b_q.astype(np.int32).copy()
    for idx in stm_arr:
        if idx < 768:
            stm_acc += ft_w_q[idx].astype(np.int32)
    for idx in nstm_arr:
        if idx < 768:
            nstm_acc += ft_w_q[idx].astype(np.int32)

    stm_act = np.clip(stm_acc, 0, QA) ** 2
    nstm_act = np.clip(nstm_acc, 0, QA) ** 2
    hidden = np.concatenate([stm_act, nstm_act])
    raw = int(np.dot(hidden, out_w_q.astype(np.int32))) + out_b_q * QA
    return (raw * SCALE) / (QA * QA * QB)

def test_fen(label, fen):
    stm, nstm, _ = fen_to_features(fen)
    with torch.no_grad():
        cp_float = model(torch.from_numpy(stm).unsqueeze(0), torch.from_numpy(nstm).unsqueeze(0)).item()
    cp_quant = eval_quantized(stm, nstm)
    print(f"  {label:<18}: float {cp_float:+7.1f} cp | quant {cp_quant:+7.1f} cp")

print("\n[Sanity Check]")
test_fen("Startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
test_fen("White +Rook", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
test_fen("Black +Rook", "r3k3/8/8/8/8/8/8/4K3 w - - 0 1")