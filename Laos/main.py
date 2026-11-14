"""
Bad BOMB - detectie nesupervizata de anomalii.

Utilizare:
    pip install torch torchvision pillow numpy scikit-learn matplotlib
    python main.py "images-20261114T154416Z-1-001"

Argumentul poate fi:
  - folderul descarcat din Drive (cauta singur subfolderul cu .png)
  - un fisier .zip
  - omis -> cauta in directorul curent
Rezultat: test-output.txt (28 linii, ex: images/image_0412.png)
          preview_top40.png (verificare vizuala)
"""
import os, sys, glob, zipfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

N_ANOMALIES = 28
dev = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- 1. gaseste imaginile ----------
def find_images(src):
    if src and src.lower().endswith(".zip"):
        out = "_unzipped"
        with zipfile.ZipFile(src) as z:
            z.extractall(out)
        src = out
    root = src or "."
    files = glob.glob(os.path.join(root, "**", "*.png"), recursive=True)
    files = [f for f in files if "preview" not in os.path.basename(f)]
    files.sort(key=lambda p: os.path.basename(p))
    return files


src = sys.argv[1] if len(sys.argv) > 1 else None
files = find_images(src)
print(f"Imagini gasite: {len(files)}")
assert len(files) > 0, "Nu am gasit imagini .png"


# ---------- 2. model de trasaturi ----------
def load_model():
    try:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        print("Model: DINOv2 ViT-S/14")
        return m.to(dev).eval(), "dino"
    except Exception as e:
        print("DINOv2 indisponibil, folosesc ResNet50:", e)
        import torchvision
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        m.fc = torch.nn.Identity()
        return m.to(dev).eval(), "resnet"


model, kind = load_model()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def to_tensor(path, size):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0


@torch.no_grad()
def embed(batch):
    x = (batch.to(dev) - mean) / std
    if kind == "dino":
        d = model.forward_features(x)
        cls = d["x_norm_clstoken"]
        pat = d["x_norm_patchtokens"].mean(1)
        return torch.cat([cls, pat], 1)
    return model(x)


def extract(size):
    feats = []
    BS = 4  # batch mic ca sa nu depaseasca RAM-ul
    for i in range(0, len(files), BS):
        b = torch.stack([to_tensor(p, size) for p in files[i:i + BS]])
        feats.append(embed(b).cpu())
        print(f"  {min(i + BS, len(files))}/{len(files)}", end="\r")
    print()
    return torch.cat(feats).numpy()


# trasaturi la doua rezolutii (defectele pot fi fine)
sizes = [224, 448] if kind == "dino" else [224, 384]
X = np.concatenate([extract(s) for s in sizes], axis=1)
X = (X - X.mean(0)) / (X.std(0) + 1e-8)
Xp = PCA(n_components=min(64, len(files) - 1), whiten=True, random_state=0).fit_transform(X)


# ---------- 3. scoruri de anomalie ----------
# a) kNN (distanta medie la cei mai apropiati k vecini)
Xt = torch.from_numpy(Xp).float()
D = torch.cdist(Xt, Xt)
D.fill_diagonal_(float("inf"))
knn = D.topk(5, largest=False).values.mean(1).numpy()

# b) Isolation Forest
iso = -IsolationForest(n_estimators=500, random_state=0).fit(Xp).score_samples(Xp)

# c) Mahalanobis
mu = Xp.mean(0)
cov = np.cov(Xp, rowvar=False) + 1e-3 * np.eye(Xp.shape[1])
diff = Xp - mu
maha = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff)

# ensemble pe baza de ranguri
score = sum(rankdata(s) for s in (knn, iso, maha)) / 3.0
order = np.argsort(-score)
top = order[:N_ANOMALIES]


# ---------- 4. scrie rezultatul ----------
with open("test-output.txt", "w") as f:
    f.write("\n".join("images/" + os.path.basename(files[i]) for i in top))
print(f"Scris test-output.txt cu {len(top)} imagini")


# ---------- 5. previzualizare (optional) ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = order[:40]
    fig, ax = plt.subplots(5, 8, figsize=(24, 15))
    for a, i in zip(ax.ravel(), show):
        a.imshow(Image.open(files[i]).convert("RGB"))
        rank = list(order).index(i) + 1
        a.set_title(f"#{rank} {os.path.basename(files[i])}", fontsize=9)
        a.axis("off")
    plt.tight_layout()
    plt.savefig("preview_top40.png", dpi=70)
    print("Salvat preview_top40.png")
except Exception as e:
    print("Preview sarit:", e)