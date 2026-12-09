import struct

with open("model.nnue", "rb") as f:
    magic, ver, hid = struct.unpack("<III", f.read(12))
    ft_w = struct.unpack(f"<{768 * hid}h", f.read(768 * hid * 2))
    ft_b = struct.unpack(f"<{hid}h", f.read(hid * 2))
    out_w = struct.unpack(f"<{hid * 2}h", f.read(hid * 2 * 2))
    out_b = struct.unpack("<i", f.read(4))[0]

PM = {"P":(0,0),"N":(0,1),"B":(0,2),"R":(0,3),"Q":(0,4),"K":(0,5),
      "p":(1,0),"n":(1,1),"b":(1,2),"r":(1,3),"q":(1,4),"k":(1,5)}

def eval_fen(fen):
    p = fen.split()
    wf, bf, r = [], [], 7
    for row in p[0].split("/"):
        fl = 0
        for c in row:
            if c.isdigit():
                fl += int(c)
            else:
                col, pt = PM[c]
                sq = r * 8 + fl
                wf.append((pt if col == 0 else pt + 6) * 64 + sq)
                bf.append((pt if col == 1 else pt + 6) * 64 + (sq ^ 56))
                fl += 1
        r -= 1
    stm, nstm = (wf, bf) if p[1] == "w" else (bf, wf)
    raw = out_b * 255
    for j in range(hid):
        sa = max(0, min(255, ft_b[j] + sum(ft_w[i * hid + j] for i in stm)))
        na = max(0, min(255, ft_b[j] + sum(ft_w[i * hid + j] for i in nstm)))
        raw += (sa * sa) * out_w[j] + (na * na) * out_w[hid + j]
    return raw * 400.0 / (255 * 255 * 64)

print(f"Header -> Magic: {hex(magic)} | Version: {ver} | Hidden: {hid}")
for label, fen in [
    ("Startpos",     "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("White +Pawn",  "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"),
    ("White +Rook",  "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"),
    ("Black +Rook",  "r3k3/8/8/8/8/8/8/4K3 w - - 0 1"),
    ("White +Queen", "4k3/8/8/8/8/8/8/3QK3 w - - 0 1"),
]:
    print(f"  {label:<14}: {eval_fen(fen):+7.1f} cp")

cps = []
with open("combined_data.txt") as f:
    for i, line in enumerate(f):
        if i >= 50000:
            break
        parts = line.split("|")
        if len(parts) == 3:
            cps.append(abs(float(parts[1])))
print(f"\nDataset (50k) -> Mean |cp|: {sum(cps)/len(cps):.1f} cp | Max |cp|: {max(cps):.1f} cp")
