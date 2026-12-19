"""Faza M8 — test na GAN licima: prepoznaje li detektor potpuno novu porodicu?

Svi modeli iz faza M2–M7 trenirani su na zamjeni lica (insight) i na
Stable Diffusionu (inpainting, text2img). Ovdje ih, BEZ ponovnog
treniranja, pustamo na GAN test: 10.000 stvarnih lica (FFHQ) i 10.000
lica iz StyleGAN-a (src/gan_priprema.py).

Za svaki model:
    AUC na GAN testu (FFHQ protiv StyleGAN-a)
    odziv na StyleGAN-u: koliko laznih prepozna kao lazne (prag 0,5)
    lazni alarmi na FFHQ: koliko stvarnih proglasi laznim (prag 0,5)
    za poredjenje: prosjecan AUC na metodama koje je model vidio u treningu

Izlaz:  results/m8_gan_test.json, m8_gan_test.md, m8_gan.png
Pokretanje:  python -m src.gan_test
             python -m src.gan_test --samo-graf    (samo ponovo nacrta graf)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import CKPT_DIR, DEVICE, RESULTS_DIR
from .metrike import izracunaj
from .model import napravi_model
from .petlja import predvidi
from .podaci import izaberi_gan, loader, ucitaj_gan_indeks, zagrij_kes, PAKETI

# modeli iz ranijih faza, redom kojim su nastajali
MODELI = [
    ("m2_mali_cnn", "M2 mali CNN"),
    ("m2_resnet18", "M2 ResNet-18"),
    ("m3_insight", "M3 samo insight"),
    ("m3_inpainting", "M3 samo inpainting"),
    ("m3_text2img", "M3 samo text2img"),
    ("m4_bez_insight", "M4 inpainting + text2img"),
    ("m4_bez_inpainting", "M4 insight + text2img"),
    ("m4_bez_text2img", "M4 insight + inpainting"),
    ("final_resnet18", "finalni ResNet-18"),
    ("final_efficientnet_b0", "finalni EfficientNet-B0"),
    ("m7_efficientnet_b0_obrada", "EfficientNet-B0 uz obradu (M7)"),
]

PLAVA, NARANDZASTA = "#257de0", "#f47230"     # poznate metode / StyleGAN


def _vidjene(izvj):
    """Prosjecan AUC na metodama koje je model vidio u treningu."""
    trening = izvj["argumenti"]["trening"]
    return float(np.mean([izvj["test"][d]["roc_auc"] for d in trening]))


def nacrtaj(rezultati):
    """Za svaki model: AUC na metodama koje je vidio i AUC na GAN licima."""
    nazivi = [r["naziv"] for r in rezultati.values()][::-1]
    vid = [r["auc_vidjene"] for r in rezultati.values()][::-1]
    gan = [r["auc_gan"] for r in rezultati.values()][::-1]
    yy = np.arange(len(nazivi))
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.barh(yy + 0.2, vid, 0.36, color=PLAVA, label="metode vidjene u treningu (prosjek)")
    ax.barh(yy - 0.2, gan, 0.36, color=NARANDZASTA, label="GAN lica (StyleGAN), nikad vidjena")
    for yi, v in zip(yy, gan):
        ax.text(max(v, 0.5) + 0.012, yi - 0.2, f"{v:.2f}", va="center", fontsize=8, color="#191919")
    ax.axvline(0.5, color="#666666", ls="--", lw=1)
    ax.set_yticks(yy, nazivi, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.5\nnasumično", "0.6", "0.8", "1.0"],
                  fontsize=8)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("Detektori iz M2–M7 na GAN licima, bez ponovnog treniranja", fontsize=10, loc="left")
    for st in ("top", "right"):
        ax.spines[st].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "m8_gan.png", dpi=150)
    plt.close(fig)


def main():
    zagrij_kes(paket=PAKETI["gan"][0])
    test = izaberi_gan(ucitaj_gan_indeks(), "test")
    y = test["oznaka"].to_numpy()
    print(f"GAN test: {len(test)} slika (FFHQ {int((y == 0).sum())}, StyleGAN {int((y == 1).sum())})")

    rezultati = {}
    for ime, naziv in MODELI:
        izvj = json.loads((RESULTS_DIR / f"{ime}.json").read_text(encoding="utf-8"))
        a = izvj["argumenti"]
        model = napravi_model(a["model"], pretreniran=False)
        model.load_state_dict(torch.load(CKPT_DIR / f"{ime}.pt", map_location=DEVICE))
        model.to(DEVICE)
        p, oznake = predvidi(model, loader(test, a["velicina"], False, 64, 3), DEVICE, ime)
        m = izracunaj(p, oznake)
        rezultati[ime] = {
            "naziv": naziv,
            "trening": a["trening"],
            "auc_gan": m["roc_auc"],
            "odziv_stylegan": m["odziv"],
            "lazni_alarmi_ffhq": m["fp"] / (m["fp"] + m["tn"]),
            "auc_vidjene": _vidjene(izvj),
            "metrike": m,
        }
        print(f"{naziv:32s} AUC GAN {m['roc_auc']:.3f}   odziv StyleGAN {m['odziv']:.3f}   "
              f"lazni alarmi FFHQ {rezultati[ime]['lazni_alarmi_ffhq']:.3f}   "
              f"(vidjene metode {rezultati[ime]['auc_vidjene']:.3f})", flush=True)
        del model
        torch.cuda.empty_cache()

    (RESULTS_DIR / "m8_gan_test.json").write_text(
        json.dumps(rezultati, indent=2, ensure_ascii=False), encoding="utf-8")

    redovi = ["| Model | Trening | AUC vidjene metode | AUC GAN | Odziv StyleGAN | Lazni alarmi FFHQ |",
              "|---|---|---:|---:|---:|---:|"]
    for r in rezultati.values():
        redovi.append(f"| {r['naziv']} | {', '.join(r['trening'])} | {r['auc_vidjene']:.3f} | "
                      f"**{r['auc_gan']:.3f}** | {r['odziv_stylegan']:.3f} | {r['lazni_alarmi_ffhq']:.3f} |")
    (RESULTS_DIR / "m8_gan_test.md").write_text("\n".join(redovi) + "\n", encoding="utf-8")

    nacrtaj(rezultati)
    print("upisano: results/m8_gan_test.json, m8_gan_test.md, m8_gan.png")


if __name__ == "__main__":
    import sys
    if "--samo-graf" in sys.argv:          # graf iz vec izracunatih rezultata
        nacrtaj(json.loads((RESULTS_DIR / "m8_gan_test.json").read_text(encoding="utf-8")))
    else:
        main()
