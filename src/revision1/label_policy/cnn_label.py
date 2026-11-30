"""RA3: knock CNN refitted without label-policy recordings, on the ten fruit partitions (outer folds) and leave-one-batch-out.

Architecture, normalisation, augmentation, optimiser, schedule, seed and RNG stream are those of src/nested_selection/cnn_part.py
(outer folds; the script behind the shipped ten-partition GPU fits intermediate_v14/cnn/) and of src/common_label/cnn_common.py
lobo:<batch> (the M0 networks behind CDR-RO; shipped fits were made on CPU). The only change is the exclusion list.

usage (in a directory holding mels.npy, features_sound_knocks.parquet, rec2_meta.parquet, partitions.csv, file_label_common.csv and
lists/<variant>.txt as written by prepare_lists.py):
    python cnn_label.py OUTDIR '<variant>|<partition>:outer:<k>' '<variant>|lobo:<batch>' ...
Recordings in lists/<variant>.txt are never trained on; every knock of the test fold / held-out batch is predicted.
Writes OUTDIR/<variant>/cnn_<partition>_outer_<k>.npy and OUTDIR/<variant>/cnn_lobo_<batch>.npy (knocks x 3, NaN outside the test set).
CNN_SEED (default 42 = the seed of every fit of the paper and of RA3) sets the seed of initialisation, shuffling and augmentation. It is used
only by the seed diagnostic of the batch-held-out networks (addition E in DEVIATIONS.md), with a separate OUTDIR per seed; with the
default the fits are bit-identical to those made before the switch existed (cnn_seed_check.json).
"""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
torch.set_num_threads(int(os.environ.get("CNN_THREADS", "1")))
EPOCHS = 20; SEED = int(os.environ.get("CNN_SEED", "42"))
MELS = np.load("mels.npy")
knock = pd.read_parquet("features_sound_knocks.parquet")
rec2 = pd.read_parquet("rec2_meta.parquet")
part = pd.read_csv("partitions.csv").set_index("fruit_id")
assert len(knock) == len(MELS)


class Net(nn.Module):
    def __init__(s, nc=3):
        super().__init__()
        ch = [1, 16, 32, 64, 96]
        s.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]), nn.ReLU(),
                                                nn.Conv2d(ch[i+1], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]), nn.ReLU(),
                                                nn.MaxPool2d(2)) for i in range(4)])
        s.drop = nn.Dropout(0.3); s.fc = nn.Linear(ch[-1], nc)

    def forward(s, x):
        for b in s.blocks: x = b(x)
        return s.fc(s.drop(x.mean((2, 3))))


def augment(xb):
    sh = np.random.randint(-3, 4); xb = torch.roll(xb, sh, dims=3)
    f0 = np.random.randint(0, 56); w = np.random.randint(0, 9)
    xb = xb.clone(); xb[:, :, f0:f0+w, :] = 0
    return xb


def run_fit(tr, te):
    torch.manual_seed(SEED); np.random.seed(SEED)
    mu, sd = MELS[tr].mean(), MELS[tr].std()
    Xtr = torch.tensor((MELS[tr] - mu) / sd).unsqueeze(1).to(DEV); ytr = torch.tensor(yk[tr]).to(DEV)
    Xte = torch.tensor((MELS[te] - mu) / sd).unsqueeze(1).to(DEV)
    cw = torch.tensor(len(ytr) / (3 * np.bincount(yk[tr], minlength=3)), dtype=torch.float32).to(DEV)
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EPOCHS * ((len(tr) + 127) // 128))
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(len(tr)).to(DEV)
        for i in range(0, len(tr), 128):
            idx = perm[i:i+128]
            loss = F.cross_entropy(net(augment(Xtr[idx])), ytr[idx], weight=cw, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(te), 512): P.append(F.softmax(net(Xte[i:i+512]), 1).cpu().numpy())
    return np.concatenate(P)


_fy = pd.read_csv("file_label_common.csv").set_index("file").iloc[:, 0]
_new = knock.file.map(_fy)
yk = np.where(_new.notna(), _new.fillna(-1).values, knock.y.values).astype(int)
fid = knock.file.map(rec2.set_index("file")["fruit_id"]).astype(float).astype(int).values
batch_k = knock.Maturity_Stage.values
out = sys.argv[1]
print("device", DEV, "torch", torch.__version__, "seed", SEED, "knock labels changed", int((yk != knock.y.values).sum()), flush=True)
_keep = {}
for spec in sys.argv[2:]:
    variant, job = spec.split("|"); f = job.split(":")
    fn = f"{out}/{variant}/cnn_{'_'.join(f)}.npy"
    if os.path.exists(fn): continue
    if variant not in _keep: _keep[variant] = ~knock.file.isin(set(open(f"lists/{variant}.txt").read().split())).values
    keep = _keep[variant]
    if f[0] == "lobo":
        trm = (batch_k != f[1]) & keep; tem = batch_k == f[1]
    else:
        kf = part[f[0]].reindex(fid).values; assert f[1] == "outer" and not np.isnan(kf[keep]).any()
        trm = ~np.isin(kf, [int(f[2])]) & keep; tem = np.isin(kf, [int(f[2])])
    tr, te = np.flatnonzero(trm), np.flatnonzero(tem); t = time.time()
    Pp = np.full((len(yk), 3), np.nan, np.float32); Pp[te] = run_fit(tr, te)
    os.makedirs(os.path.dirname(fn), exist_ok=True); np.save(fn + ".tmp.npy", Pp); os.replace(fn + ".tmp.npy", fn)
    print(f"{spec}: train {len(tr)} test {len(te)} knock acc {(Pp[te].argmax(1) == yk[te]).mean():.3f} {time.time()-t:.0f}s", flush=True)
print("DONE", flush=True)
