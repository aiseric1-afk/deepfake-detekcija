"""Zavrsna evaluacija finalnih modela na test skupu.

Izlaz (results/):
    eval_roc.png           ROC krive po metodi, oba modela
    eval_konfuzija.png     matrice konfuzije finalnog modela, prag 0,5
    eval_gradcam.png       Grad-CAM: stvarna fotografija i njene tri lazne verzije
    eval_metrike.md/json   tabela svih metrika

Pokretanje:  python -m src.evaluacija
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve

from .config import CKPT_DIR, DEVICE, RESULTS_DIR
from .gradcam import GradCAM, preklopi
from .metrike import izracunaj
from .model import napravi_model
from .petlja import predvidi
from .podaci import LAZNI_DIJELOVI, SkupLica, izaberi, loader, transformacije, ucitaj_indeks

MODELI = {"final_resnet18": "resnet18", "final_efficientnet_b0": "efficientnet_b0"}
NAZIV = {"insight": "zamjena lica (insight)", "inpainting": "inpainting",
         "text2img": "generisano (text2img)"}


def ucitaj_model(ime, arh):
    p = CKPT_DIR / f"{ime}.pt"
    if not p.exists():
        return None
    m = napravi_model(arh, pretreniran=False)
    m.load_state_dict(torch.load(p, map_location=DEVICE))
    return m.to(DEVICE).eval()


def main():
    indeks = ucitaj_indeks()
    test = izaberi(indeks, "test", LAZNI_DIJELOVI)
    dio = test["dio"].to_numpy()

    predvidjanja, metrike = {}, {}
    for ime, arh in MODELI.items():
        m = ucitaj_model(ime, arh)
        if m is None:
            print(f"nema tezina za {ime}, preskacem")
            continue
        p, y = predvidi(m, loader(test, 224, False, 32), DEVICE, f"test {ime}")
        predvidjanja[ime] = (p, y)
        metrike[ime] = {}
        for d in LAZNI_DIJELOVI:
            maska = (dio == "wiki") | (dio == d)
            metrike[ime][d] = izracunaj(p[maska], y[maska])
        metrike[ime]["sve"] = izracunaj(p, y)
        del m
        torch.cuda.empty_cache()

    # --- ROC krive ---
    fig, ose = plt.subplots(1, 3, figsize=(13, 4.2))
    for k, d in enumerate(LAZNI_DIJELOVI):
        ax = ose[k]
        for ime, (p, y) in predvidjanja.items():
            maska = (dio == "wiki") | (dio == d)
            fpr, tpr, _ = roc_curve(y[maska], p[maska])
            auc = metrike[ime][d]["roc_auc"]
            ax.plot(fpr, tpr, lw=2, label=f"{MODELI[ime]}  AUC {auc:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.set_title(NAZIV[d])
        ax.set_xlabel("udio laznih uzbuna (FPR)")
        ax.set_ylabel("udio otkrivenih laznih (TPR)")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle("ROC krive na test skupu — trening na sve tri metode")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_roc.png", dpi=150)
    plt.close(fig)

    # --- matrice konfuzije finalnog modela ---
    # glavni model = najbolji na testu (EfficientNet-B0); ako ga nema, ResNet-18
    glavni = "final_efficientnet_b0" if "final_efficientnet_b0" in metrike else next(iter(metrike))
    fig, ose = plt.subplots(1, 3, figsize=(12, 3.8))
    for k, d in enumerate(LAZNI_DIJELOVI):
        r = metrike[glavni][d]
        M = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax = ose[k]
        ax.imshow(M, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=13,
                        color="white" if M[i, j] > M.max() / 2 else "black")
        ax.set_xticks([0, 1], ["stvarno", "lazno"])
        ax.set_yticks([0, 1], ["stvarno", "lazno"])
        ax.set_xlabel("predvidjeno")
        ax.set_ylabel("stvarna klasa")
        ax.set_title(f"{NAZIV[d]}\ntacnost {r['tacnost']:.3f}  F1 {r['f1']:.3f}")
    fig.suptitle(f"Matrice konfuzije — {MODELI[glavni]}, prag 0,5")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_konfuzija.png", dpi=150)
    plt.close(fig)

    # --- Grad-CAM: osobe sa sve cetiri verzije u testu ---
    m = ucitaj_model(glavni, MODELI[glavni])
    cam = GradCAM(m, MODELI[glavni])
    po_osobi = test.groupby("osoba")["dio"].nunique()
    osobe = po_osobi[po_osobi == 4].index.to_numpy()
    rng = np.random.default_rng(7)
    izabrane = rng.choice(osobe, size=4, replace=False)
    redoslijed = ["wiki"] + LAZNI_DIJELOVI
    t = transformacije(224, trening=False)

    fig, ose = plt.subplots(len(izabrane), 4, figsize=(12, 3.1 * len(izabrane)))
    for i, osoba in enumerate(izabrane):
        for j, d in enumerate(redoslijed):
            red = test[(test["osoba"] == osoba) & (test["dio"] == d)]
            x, y = SkupLica(red, t)[0]
            mapa, p_lazno = cam(x.unsqueeze(0).to(DEVICE))
            slika = x.permute(1, 2, 0).numpy()
            ax = ose[i, j]
            ax.imshow(preklopi(slika, mapa))
            ax.axis("off")
            tacno = (p_lazno >= 0.5) == bool(y)
            boja = "green" if tacno else "red"
            naslov = ("STVARNA" if d == "wiki" else NAZIV[d]) if i == 0 else ""
            ax.set_title(f"{naslov}\np(lazno) = {p_lazno:.2f}", fontsize=10, color=boja)
    cam.ukloni()
    fig.suptitle(f"Grad-CAM ({MODELI[glavni]}): crveno = dio slike koji najvise povecava "
                 "ocjenu 'lazno'\nzeleno = tacna odluka, crveno = pogresna", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eval_gradcam.png", dpi=130)
    plt.close(fig)

    # --- tabela ---
    red = ["| model | metoda | ROC-AUC | tačnost | F1 | preciznost | odziv |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for ime, po_dijelu in metrike.items():
        for d in LAZNI_DIJELOVI + ["sve"]:
            r = po_dijelu[d]
            red.append(f"| {MODELI[ime]} | {d} | {r['roc_auc']:.3f} | {r['tacnost']:.3f} | "
                       f"{r['f1']:.3f} | {r['preciznost']:.3f} | {r['odziv']:.3f} |")
    (RESULTS_DIR / "eval_metrike.md").write_text("\n".join(red) + "\n", encoding="utf-8")
    (RESULTS_DIR / "eval_metrike.json").write_text(
        json.dumps(metrike, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(red))
    print("\nupisano: eval_roc.png, eval_konfuzija.png, eval_gradcam.png, eval_metrike.md")


if __name__ == "__main__":
    main()
