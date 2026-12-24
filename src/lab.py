"""GenAI Quality Lab (MVTec AD 'bottle') : split -> gan -> diffusion -> train."""
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUN, SYN = Path("runs"), Path("synthetic")
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([.485, .456, .406], [.229, .224, .225])])
AUG = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                 T.RandomRotation(180, fill=255), T.ColorJitter(.1, .1)])

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def split(data, seed=42):
    """Découpage stratifié 60/20/20, figé AVANT toute génération."""
    data, rng, groups, rows = Path(data), random.Random(seed), {}, []
    for p in sorted(data.glob("*/*/*.png")):
        if p.parts[-3] in ("train", "test"):
            groups.setdefault(p.parent.name, []).append(p)
    assert "good" in groups and len(groups) > 1, f"Dossier MVTec bottle invalide : {data}"
    for kind, files in sorted(groups.items()):
        rng.shuffle(files); a, b = round(.6 * len(files)), round(.8 * len(files))
        for i, p in enumerate(files):
            mask = "" if kind == "good" else data / "ground_truth" / kind / f"{p.stem}_mask.png"
            rows.append(dict(path=p, mask=mask, type=kind, label=int(kind != "good"),
                             split="train" if i < a else "val" if i < b else "test"))
    RUN.mkdir(exist_ok=True)
    with open(RUN / "split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for s in ("train", "val", "test"):
        print(s, {k: sum(r["split"] == s and r["type"] == k for r in rows) for k in groups})

def read(name):
    with open(RUN / "split.csv") as f:
        return [r for r in csv.DictReader(f) if r["split"] == name]

def placements(n, seed):
    """Paires (image normale, masque de défaut) du TRAIN seul ; rotation = symétrie de la bouteille."""
    rng, tr = random.Random(seed), read("train")
    good, bad = [r for r in tr if r["label"] == "0"], [r for r in tr if r["label"] == "1"]
    for i in range(n):
        g, d, angle = rng.choice(good), rng.choice(bad), rng.uniform(0, 360)
        img = Image.open(g["path"]).convert("RGB")
        mask = Image.open(d["mask"]).convert("L").resize(img.size).rotate(angle)
        yield i, img, mask, d["type"]

def composite(img, patch, box, mask):
    layer = img.copy(); layer.paste(patch.resize((box[2]-box[0], box[3]-box[1])), box[:2])
    return Image.composite(layer, img, mask.filter(ImageFilter.GaussianBlur(3)))

def gan(n, epochs):
    """DCGAN 64x64 sur les zones défectueuses du train, réinsérées dans des images normales."""
    seed_all(0)
    crops = []
    for r in read("train"):
        if r["label"] == "1":
            im = Image.open(r["path"]).convert("RGB")
            box = Image.open(r["mask"]).convert("L").resize(im.size).getbbox()
            crops.append(im.crop(box).resize((72, 72)))
    aug = T.Compose([T.RandomCrop(64), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                     T.ToTensor(), T.Normalize([.5]*3, [.5]*3)])
    def up(i, o, s=2, p=1):
        return [nn.ConvTranspose2d(i, o, 4, s, p, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    def down(i, o):
        return [nn.utils.spectral_norm(nn.Conv2d(i, o, 4, 2, 1)), nn.LeakyReLU(.2)]
    G = nn.Sequential(*up(100, 512, 1, 0), *up(512, 256), *up(256, 128), *up(128, 64),
                      nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh()).to(DEV)
    D = nn.Sequential(*down(3, 64), *down(64, 128), *down(128, 256), *down(256, 512),
                      nn.Conv2d(512, 1, 4)).to(DEV)
    og = torch.optim.Adam(G.parameters(), 2e-4, (.5, .999))
    od = torch.optim.Adam(D.parameters(), 2e-4, (.5, .999))
    loss, t0 = nn.BCEWithLogitsLoss(), time.time()
    for e in range(epochs):
        real = torch.stack([aug(c) for c in random.choices(crops, k=64)]).to(DEV)
        fake = G(torch.randn(64, 100, 1, 1, device=DEV))
        dr, df = D(real), D(fake.detach())
        ld = loss(dr, torch.full_like(dr, .9)) + loss(df, torch.zeros_like(df))
        od.zero_grad(); ld.backward(); od.step()
        out = D(fake); lg = loss(out, torch.ones_like(out))
        og.zero_grad(); lg.backward(); og.step()
        if e % 200 == 0: print(f"iter {e} D={ld.item():.2f} G={lg.item():.2f}")
    out = SYN / "gan"; out.mkdir(parents=True, exist_ok=True)
    G.eval()
    for i, img, mask, _ in placements(n, 1):
        with torch.no_grad(): x = G(torch.randn(1, 100, 1, 1, device=DEV))[0]
        patch = T.ToPILImage()((x * .5 + .5).cpu())
        composite(img, patch, mask.getbbox(), mask).save(out / f"{i:04d}.png")
    (out / "params.json").write_text(json.dumps(dict(model="DCGAN", iterations=epochs,
        n=n, train_crops=len(crops), seconds=round(time.time() - t0), device=DEV)))

def diffusion(n, steps, model):
    """Inpainting Stable Diffusion pré-entraîné, guidé par masque et texte."""
    from diffusers import StableDiffusionInpaintPipeline as P
    assert DEV == "cuda", "La diffusion demande un GPU (ex. Google Colab, runtime T4)."
    pipe = P.from_pretrained(model, torch_dtype=torch.float16).to(DEV)
    prompts = {
        "broken_large": "large broken glass, missing shard on a bottle rim, top view macro photo",
        "broken_small": "small chip and crack in the glass bottle rim, top view macro photo",
        "contamination": "dirt and foreign particles inside a glass bottle, top view macro photo"}
    out = SYN / "diffusion"; out.mkdir(parents=True, exist_ok=True)
    gen, t0 = torch.Generator(DEV).manual_seed(0), time.time()
    for i, img, mask, kind in placements(n, 2):
        x0, y0, x1, y1 = mask.getbbox()
        s = min(max(x1-x0, y1-y0) * 2, *img.size)
        x = int(min(max((x0+x1-s)/2, 0), img.width-s)); y = int(min(max((y0+y1-s)/2, 0), img.height-s))
        box = (x, y, x+s, y+s)
        res = pipe(prompt=prompts.get(kind, "defect on a glass bottle"),
                   image=img.crop(box).resize((512, 512)), mask_image=mask.crop(box).resize((512, 512)),
                   num_inference_steps=steps, generator=gen).images[0]
        composite(img, res, box, mask).save(out / f"{i:04d}.png")
    (out / "params.json").write_text(json.dumps(dict(model=model, steps=steps, n=n,
        prompts=prompts, seed=0, seconds=round(time.time() - t0))))

class Images(Dataset):
    def __init__(self, items, train=False): self.items, self.train = items, train
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        path, y = self.items[i]
        im = Image.open(path).convert("RGB").resize((256, 256))
        return TF(AUG(im) if self.train else im), y

def build(weights=None):
    m = models.resnet18(weights=weights); m.fc = nn.Linear(512, 1)
    return m.to(DEV)

@torch.no_grad()
def scores(m, items):
    m.eval()
    return np.concatenate([torch.sigmoid(m(x.to(DEV))).cpu().numpy().ravel()
                           for x, _ in DataLoader(Images(items), 32)])

def train(iters, seeds, weights):
    real = {s: [(r["path"], int(r["label"])) for r in read(s)] for s in ("train", "val", "test")}
    y = {s: np.array([l for _, l in v]) for s, v in real.items()}
    scen = {"A_reel": []}
    for g in ("gan", "diffusion"):
        files = sorted((SYN / g).glob("*.png"))
        if files: scen[f"B_{g}"] = [(str(p), 1) for p in files]
        else: print(f"ATTENTION : aucune image {g}, scénario ignoré")
    results = {}
    for name, extra in scen.items():
        items, runs = real["train"] + extra, []
        labels = [l for _, l in items]
        w = [1 / labels.count(l) for l in labels]   # classes équilibrées dans chaque scénario
        for seed in range(seeds):
            seed_all(seed)
            m = build(None if weights == "none" else "IMAGENET1K_V1")
            opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=.01)
            loader = DataLoader(Images(items, True), 32,
                                sampler=WeightedRandomSampler(w, 32 * iters))
            if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
            best, t0 = -1, time.time()
            for step, (x, t) in enumerate(loader, 1):   # même budget d'itérations pour tous
                m.train()
                l = nn.functional.binary_cross_entropy_with_logits(m(x.to(DEV))[:, 0], t.float().to(DEV))
                opt.zero_grad(); l.backward(); opt.step()
                if step % 50 == 0 or step == iters:
                    pv = scores(m, real["val"]); auc = roc_auc_score(y["val"], pv)
                    if auc > best:
                        best, best_pv = auc, pv
                        state = {k: v.cpu().clone() for k, v in m.state_dict().items()}
            seconds = time.time() - t0
            m.load_state_dict(state)
            thr = max(np.unique(best_pv), key=lambda h: precision_recall_fscore_support(
                y["val"], best_pv >= h, average="binary", zero_division=0)[2])
            scores(m, real["test"][:1])                 # préchauffage
            t1 = time.time(); pt = scores(m, real["test"])
            ms = (time.time() - t1) * 1000 / len(pt)
            P, R, F, _ = precision_recall_fscore_support(y["test"], pt >= thr,
                                                         average="binary", zero_division=0)
            runs.append(dict(precision=P, recall=R, f1=F, auroc=roc_auc_score(y["test"], pt),
                train_s=seconds, infer_ms=ms,
                gpu_mo=torch.cuda.max_memory_allocated() / 1e6 if DEV == "cuda" else 0))
            if seed == 0:
                torch.save(dict(state=state, threshold=float(thr), val_auroc=float(best)), RUN / f"{name}.pt")
        results[name] = dict(n_synthetic=len(extra), **{k: [float(np.mean([r[k] for r in runs])),
                             float(np.std([r[k] for r in runs]))] for k in runs[0]})
        print(name, {k: results[name][k] for k in ("f1", "auroc")})
    meta = dict(device=DEV, iterations=iters, seeds=seeds, weights=weights,
                n_test=len(y["test"]), n_test_defects=int(y["test"].sum()))
    (RUN / "results.json").write_text(json.dumps(dict(meta=meta, scenarios=results), indent=2))

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["split", "gan", "diffusion", "train"])
    a.add_argument("--data", default="data/bottle"); a.add_argument("--n", type=int, default=150)
    a.add_argument("--gan-iters", type=int, default=3000); a.add_argument("--steps", type=int, default=30)
    a.add_argument("--sd", default="stable-diffusion-v1-5/stable-diffusion-inpainting")
    a.add_argument("--iters", type=int, default=300); a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    o = a.parse_args()
    if o.cmd == "split": split(o.data)
    elif o.cmd == "gan": gan(o.n, o.gan_iters)
    elif o.cmd == "diffusion": diffusion(o.n, o.steps, o.sd)
    else: train(o.iters, o.seeds, o.weights)
