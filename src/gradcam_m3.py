"""Faza M5: gledaju li detektori izmijenjeni dio slike? Provjera hipoteza H1 i H2.

Za insight i inpainting znamo IZVORNU fotografiju:
    inpainting  -> stvarna fotografija iste osobe
    insight     -> stvarna fotografija osobe-pozadine (pronadjena dHash-om u M1)
Obje su pripremljene istim putem (razvuceno na 512, pa 256), pa su poravnate
piksel na piksel. Razlika lazne i izvorne slike pokazuje TACNO koji dio slike
je izmijenjen (maska) — bez detektora lica.

Mjera:  udio Grad-CAM paznje unutar maske / udio povrsine maske
        (maska = izmijenjeni dio + rub od 8 piksela)
        > 1  detektor gleda izmijenjeni dio
        ~ 1  gleda svuda podjednako
        < 1  gleda pretezno IZVAN izmijenjenog dijela

H1  inpainting detektor gleda cijelu sliku (trag dekodera je svuda)   -> omjer ~ 1
H2  insight detektor gleda zalijepljeno lice i njegov rub              -> omjer > 1

Dodatno (bez modela): prosjecna razlika lazne i izvorne slike IZVAN maske.
Ako je kod inpaintinga znatno veca nego kod insighta, inpainting je
promijenio i ostatak slike — sto ide u prilog H1.

Izlaz:  results/m5_gradcam_m3.png, m5_paznja.md, m5_paznja.json
Pokretanje:  python -m src.gradcam_m3 [--n 300]
"""
import argparse
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import CKPT_DIR, DEVICE, RESULTS_DIR
from .gradcam import GradCAM, preklopi
from .model import napravi_model
from .podaci import KORIJEN, PAKET, POMACI, transformacije, ucitaj_indeks

DETEKTORI = {"m3_insight": "insight", "m3_inpainting": "inpainting",
             "m3_text2img": "text2img", "final_efficientnet_b0": "sve tri"}
ARH = {"final_efficientnet_b0": "efficientnet_b0"}          # ostali su ResNet-18
PRAG = 0.08          # razlika piksela (opseg 0-1) iznad koje je piksel "izmijenjen"


class Citac:
    """Cita sliku po redu iz indeksa — iz paketa ako postoji."""

    def __init__(self):
        self.paket = PAKET.exists() and POMACI.exists()
        if self.paket:
            self.pomaci = np.load(POMACI)
            self.mm = np.memmap(PAKET, dtype=np.uint8, mode="r")
        self.t = transformacije(224, trening=False)

    def __call__(self, red):
        if self.paket:
            poc, duz = self.pomaci[red["red"]]
            im = Image.open(io.BytesIO(self.mm[poc:poc + duz].tobytes()))
        else:
            im = Image.open(KORIJEN / red["putanja"])
        return self.t(im.convert("RGB"))                  # (3, 224, 224) u [0, 1]


def maska_izmjene(lazna, izvorna):
    """Gdje se lazna slika razlikuje od izvorne (zamucena razlika iznad praga),
    prosirena za 8 piksela da obuhvati i rub zalijepljenog lica.

    Vraca (maska, prosjecna razlika IZVAN maske). Ta razlika mjeri koliko je
    ostatak slike promijenjen — za H1 (prolazi li cijela slika kroz dekoder)."""
    r = (lazna - izvorna).abs().mean(0, keepdim=True)[None]    # (1, 1, H, W)
    g = F.avg_pool2d(r, 9, stride=1, padding=4)
    m = F.max_pool2d((g > PRAG).float(), 17, stride=1, padding=8)[0, 0] > 0
    izvan = float(r[0, 0][~m].mean()) if (~m).any() else float("nan")
    return m.numpy(), izvan


def parovi(indeks, dio, n, rng):
    """(lazna, izvorna) parovi iz testa za insight ili inpainting."""
    test = indeks[indeks["split"] == "test"]
    wiki = test[test["dio"] == "wiki"].set_index("osoba")
    lazne = test[test["dio"] == dio]
    kljuc = "pozadina_osoba" if dio == "insight" else "osoba"
    lazne = lazne[lazne[kljuc].isin(wiki.index)]
    izbor = lazne.iloc[rng.choice(len(lazne), min(n, len(lazne)), replace=False)]
    return [(r, wiki.loc[r[kljuc]]) for _, r in izbor.iterrows()]


def main(n=300):
    indeks = ucitaj_indeks()
    rng = np.random.default_rng(11)
    citaj = Citac()
    uzorci = {d: parovi(indeks, d, n, rng) for d in ["insight", "inpainting"]}

    # maske se racunaju jednom
    podaci, razlika_izvan_maske = {}, {}
    for d, lista in uzorci.items():
        podaci[d], izvan = [], []
        for lazna_red, izv_red in lista:
            x, x0 = citaj(lazna_red), citaj(izv_red)
            m, razlika_izvan = maska_izmjene(x, x0)
            if 0.03 < m.mean() < 0.8:                 # premalo lice ili promasaj poravnanja
                podaci[d].append((x, m))
                izvan.append(razlika_izvan)
        razlika_izvan_maske[d] = float(np.mean(izvan) * 255)
        print(f"{d}: {len(podaci[d])} parova, prosjecna povrsina maske "
              f"{np.mean([m.mean() for _, m in podaci[d]]):.1%}, prosjecna razlika izvan "
              f"maske {razlika_izvan_maske[d]:.2f} (od 255)", flush=True)

    rez, primjeri = {}, {}
    for ime, opis in DETEKTORI.items():
        put = CKPT_DIR / f"{ime}.pt"
        if not put.exists():
            print(f"nema {ime}, preskacem")
            continue
        arh = ARH.get(ime, "resnet18")
        model = napravi_model(arh, pretreniran=False)
        model.load_state_dict(torch.load(put, map_location=DEVICE))
        model = model.to(DEVICE).eval()
        cam = GradCAM(model, arh)
        rez[ime] = {}
        for d, lista in podaci.items():
            omjeri, udjeli, p_svi = [], [], []
            for k, (x, m) in enumerate(lista):
                mapa, p = cam(x.unsqueeze(0).to(DEVICE))
                p_svi.append(p)
                if k < 2:
                    primjeri[(ime, d, k)] = (mapa, p)
                if mapa.sum() == 0:              # nista ne gura prema "lazno"
                    continue
                udio = float((mapa * m).sum() / mapa.sum())
                udjeli.append(udio)
                omjeri.append(udio / m.mean())
            rez[ime][d] = {"udio_paznje_u_maski": float(np.mean(udjeli)),
                           "povrsina_maske": float(np.mean([m.mean() for _, m in lista])),
                           "omjer": float(np.median(omjeri)),
                           "p_lazno_prosjek": float(np.mean(p_svi)), "n": len(udjeli)}
            print(f"{ime:16s} {d:10s} paznja u izmijenjenom {rez[ime][d]['udio_paznje_u_maski']:.1%}"
                  f"  (povrsina {rez[ime][d]['povrsina_maske']:.1%})  omjer {rez[ime][d]['omjer']:.2f}"
                  f"  p(lazno) {rez[ime][d]['p_lazno_prosjek']:.2f}", flush=True)
        cam.ukloni()
        del model
        torch.cuda.empty_cache()

    # --- slika: 2 primjera po vrsti x (original, maska, CAM svakog detektora) ---
    imena = [i for i in DETEKTORI if i in rez]
    redovi = [(d, k) for d in podaci for k in range(2)]
    fig, ose = plt.subplots(len(redovi), 2 + len(imena), figsize=(2.6 * (2 + len(imena)),
                                                                  2.7 * len(redovi)))
    for r, (d, k) in enumerate(redovi):
        x, m = podaci[d][k]
        slika = x.permute(1, 2, 0).numpy()
        ose[r, 0].imshow(slika)
        ose[r, 0].set_title(f"{d}", fontsize=10)
        ose[r, 1].imshow(slika)
        ose[r, 1].contour(m, levels=[0.5], colors="yellow", linewidths=1.5)
        ose[r, 1].set_title("izmijenjeni dio", fontsize=10)
        for c, ime in enumerate(imena):
            mapa, p = primjeri[(ime, d, k)]
            ax = ose[r, 2 + c]
            ax.imshow(preklopi(slika, mapa))
            ax.contour(m, levels=[0.5], colors="white", linewidths=0.8)
            ax.set_title(f"detektor: {DETEKTORI[ime]}\np(lazno) {p:.2f}", fontsize=9)
    for ax in ose.flat:
        ax.axis("off")
    fig.suptitle("Grad-CAM detektora iz M3 (ResNet-18) i finalnog modela (EfficientNet-B0). "
                 "Bijela kontura = stvarno izmijenjeni dio slike", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "m5_gradcam_m3.png", dpi=120)
    plt.close(fig)

    t = ["| detektor (trening) | test slike | pažnja u izmijenjenom dijelu | površina dijela | omjer (medijan) | prosječno p(lažno) |",
         "|---|---|---:|---:|---:|---:|"]
    for ime in imena:
        for d in podaci:
            r = rez[ime][d]
            t.append(f"| {DETEKTORI[ime]} | {d} | {r['udio_paznje_u_maski']:.1%} | "
                     f"{r['povrsina_maske']:.1%} | {r['omjer']:.2f} | {r['p_lazno_prosjek']:.2f} |")
    t += ["", "Prosječna razlika piksela IZVAN izmijenjenog dijela (0-255): " +
          ", ".join(f"{d} {v:.2f}" for d, v in razlika_izvan_maske.items())]
    rez["razlika_izvan_maske"] = razlika_izvan_maske
    rez["broj_parova"] = {d: len(lista) for d, lista in podaci.items()}
    (RESULTS_DIR / "m5_paznja.md").write_text("\n".join(t) + "\n", encoding="utf-8")
    (RESULTS_DIR / "m5_paznja.json").write_text(json.dumps(rez, indent=2), encoding="utf-8")
    print("\n".join(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    main(p.parse_args().n)
