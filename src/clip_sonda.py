"""Faza M9b — rjesenje za generalizaciju: opste osobine iz CLIP-a + linearni klasifikator.

Problem (M3, M8): CNN detektor uci tragove KONKRETNE metode, pa na
metodi koju nije vidio pada prema nasumicnom (AUC 0,35–0,72).

Ideja (Ojha i sar., CVPR 2023): ne uciti osobine iz nasih lazih slika,
nego koristiti osobine velikog modela koji je vidio 400 miliona slika
(CLIP ViT-L/14) i NIKAD nije treniran da razlikuje stvarno od laznog.
Na te osobine stavimo samo linearni klasifikator (logisticka regresija).
Kako klasifikator ne moze nauciti sitne tragove jedne metode, ocekuje
se da bolje prenosi znanje na nove metode.

Koraci:
    1. osobine: CLIP ViT-L/14, isjecak 224x224 iz sredine slike BEZ
       smanjivanja (kao Ojha i sar., da se ne izbrisu tragovi), vektor
       duzine 768, normiran. Cuvaju se u MPVI_CKPT/clip_osobine.npz.
    2. sonda: logisticka regresija, jacina regularizacije C bira se na
       validaciji (samo metode iz treninga).
    3. test: svaka metoda posebno, kao u M3 (stvarne + ta metoda), plus
       GAN test (FFHQ + StyleGAN).

Trening scenariji (iste stvarne slike u svakom):
    jedna metoda (insight / inpainting / text2img)  -> poredjenje s M3
    bez jedne metode (druge dvije u treningu)        -> poredjenje s M4 i M9a
    sve tri nase metode                              -> poredjenje s finalnim modelom i M8
    samo StyleGAN                                    -> obrnut smjer: GAN -> nase metode

Tezine CLIP-a: openai/clip-vit-large-patch14 (Hugging Face), u
MPVI_CKPT/clip-vit-large-patch14/ (config.json + model.safetensors).

Izlaz:  results/m9_clip.json, m9_clip.md, m9_clip_matrica.png
Pokretanje:  python -m src.clip_sonda
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .config import CKPT_DIR, DEVICE, RESULTS_DIR, postavi_sjeme
from .podaci import (LAZNI_DIJELOVI, PAKETI, SkupLica, izaberi, izaberi_gan,
                     ucitaj_gan_indeks, ucitaj_indeks, zagrij_kes)

CLIP_DIR = CKPT_DIR / "clip-vit-large-patch14"
OSOBINE = CKPT_DIR / "clip_osobine.npz"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
N_TRENING, N_VALIDACIJA = 6000, 1500        # po dijelu skupa
SEED = 42

TESTOVI = LAZNI_DIJELOVI + ["stylegan"]
SCENARIJI = {
    "insight": ["insight"],
    "inpainting": ["inpainting"],
    "text2img": ["text2img"],
    "bez insight": ["inpainting", "text2img"],
    "bez inpainting": ["insight", "text2img"],
    "bez text2img": ["insight", "inpainting"],
    "sve tri nase": LAZNI_DIJELOVI,
    "samo StyleGAN": ["stylegan"],
}


def _uzorak(df, n, seed):
    return df if len(df) <= n else df.sample(n, random_state=seed)


def skupovi():
    """Svi redovi za koje treba izracunati osobine (kolona 'uloga')."""
    dff, gan = ucitaj_indeks(), ucitaj_gan_indeks()
    dijelovi = []
    for split, n in (("trening", N_TRENING), ("validacija", N_VALIDACIJA), ("test", None)):
        for dio in ["wiki"] + LAZNI_DIJELOVI:
            d = dff[(dff["split"] == split) & (dff["dio"] == dio)]
            dijelovi.append(d if n is None else _uzorak(d, n, SEED))
        g = izaberi_gan(gan, split, n_po_klasi=n, seed=SEED)
        dijelovi.append(g)
    sve = pd.concat(dijelovi, ignore_index=True)
    return sve[["skup", "red", "putanja", "dio", "oznaka", "split"]]


@torch.no_grad()
def izracunaj_osobine(redovi, batch=48, radnika=3):
    from transformers import CLIPVisionModelWithProjection
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_DIR).to(DEVICE).eval()
    mean = torch.tensor(CLIP_MEAN, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=DEVICE).view(1, 3, 1, 1)
    t = T.Compose([T.CenterCrop(224), T.ToTensor()])          # bez smanjivanja
    dl = DataLoader(SkupLica(redovi, t), batch_size=batch, shuffle=False,
                    num_workers=radnika, pin_memory=True)
    izlaz, t0 = [], time.time()
    for i, (x, _) in enumerate(dl):
        x = (x.to(DEVICE, non_blocking=True) - mean) / std
        e = model(pixel_values=x).image_embeds
        izlaz.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy().astype(np.float32))
        if i % 100 == 0:
            print(f"  osobine {i * batch}/{len(redovi)}  ({time.time() - t0:.0f} s)", flush=True)
    return np.concatenate(izlaz)


def _maska(redovi, split, metode):
    """Stvarne + izabrane lazne metode iz jednog skupa podjele.
    Za nase metode stvarne su wiki, za StyleGAN stvarne su FFHQ."""
    s = redovi["split"].to_numpy() == split
    d = redovi["dio"].to_numpy()
    m = np.isin(d, metode)
    if any(x in LAZNI_DIJELOVI for x in metode):
        m |= d == "wiki"
    if "stylegan" in metode:
        m |= d == "ffhq"
    return s & m


def main():
    postavi_sjeme(SEED)
    redovi = skupovi()
    if OSOBINE.exists() and len(np.load(OSOBINE)["X"]) == len(redovi):
        X = np.load(OSOBINE)["X"]
        print(f"osobine ucitane iz {OSOBINE.name}")
    else:
        zagrij_kes()
        zagrij_kes(paket=PAKETI["gan"][0])
        print(f"racunam CLIP osobine za {len(redovi)} slika")
        t0 = time.time()
        X = izracunaj_osobine(redovi)
        print(f"gotovo za {time.time() - t0:.0f} s")
        np.savez_compressed(OSOBINE, X=X)
    y = redovi["oznaka"].to_numpy()

    rezultati = {}
    for scenarij, metode in SCENARIJI.items():
        tr, val = _maska(redovi, "trening", metode), _maska(redovi, "validacija", metode)
        najbolji = None
        for C in (0.1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            auc = roc_auc_score(y[val], clf.decision_function(X[val]))
            if najbolji is None or auc > najbolji[0]:
                najbolji = (auc, C, clf)
        auc_val, C, clf = najbolji
        test = {}
        for metoda in TESTOVI:
            m = _maska(redovi, "test", [metoda])
            test[metoda] = float(roc_auc_score(y[m], clf.decision_function(X[m])))
        rezultati[scenarij] = {"trening": metode, "C": C, "auc_validacija": float(auc_val),
                               "test": test, "n_trening": int(tr.sum())}
        print(f"{scenarij:14s} C={C:<6} " + "  ".join(f"{k} {v:.3f}" for k, v in test.items()),
              flush=True)

    (RESULTS_DIR / "m9_clip.json").write_text(
        json.dumps(rezultati, indent=2, ensure_ascii=False), encoding="utf-8")
    zaglavlje = "| Trening \\ test | " + " | ".join(TESTOVI) + " |"
    redovi_md = [zaglavlje, "|---|" + "---:|" * len(TESTOVI)]
    for scenarij, r in rezultati.items():
        celije = [(f"**{r['test'][t]:.3f}**" if t in r["trening"] else f"{r['test'][t]:.3f}")
                  for t in TESTOVI]
        redovi_md.append(f"| {scenarij} | " + " | ".join(celije) + " |")
    (RESULTS_DIR / "m9_clip.md").write_text(
        "CLIP ViT-L/14 + logisticka regresija, ROC-AUC na testu "
        "(podebljano = metoda vidjena u treningu)\n\n" + "\n".join(redovi_md) + "\n",
        encoding="utf-8")

    # matrica u istom obliku kao m3_matrica.png, da se mogu porediti
    M = np.array([[rezultati[s]["test"][t] for t in TESTOVI] for s in SCENARIJI])
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    slika = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")  # iste boje kao M3
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            vidjena = TESTOVI[j] in SCENARIJI[list(SCENARIJI)[i]]
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    fontweight="bold" if vidjena else "normal")
    ax.set_xticks(range(len(TESTOVI)), ["zamjena lica\n(insight)", "inpainting",
                                        "generisano\n(text2img)", "GAN\n(StyleGAN)"], fontsize=8)
    ax.set_yticks(range(len(SCENARIJI)), list(SCENARIJI), fontsize=8)
    ax.set_xlabel("testirano na")
    ax.set_ylabel("trenirano na")
    ax.set_title("CLIP ViT-L/14 + linearni klasifikator (ROC-AUC na testu)", fontsize=10)
    fig.colorbar(slika, ax=ax, fraction=0.046, label="ROC-AUC  (0,5 = nasumicno)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "m9_clip_matrica.png", dpi=150)
    plt.close(fig)
    print("upisano: results/m9_clip.json, m9_clip.md, m9_clip_matrica.png")


if __name__ == "__main__":
    main()
