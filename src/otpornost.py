"""Test otpornosti: radi li detektor kad se slika obradi kao na drustvenoj mrezi?

Svaka postavljena slika na drustvenoj mrezi bude smanjena i ponovo
kompresovana. Tragovi manipulacije su cesto sitni i visokofrekventni,
pa ih upravo ta obrada moze izbrisati.

Uslovi (primjenjuju se na test slike, model se NE trenira ponovo):
    original
    JPEG kvalitet 75, 50, 30
    smanjenje na pola pa vracanje na 256
    smanjenje na pola + JPEG 50   (najblize stvarnoj drustvenoj mrezi)

Izlaz:  results/otpornost.png, otpornost.md, otpornost.json
Pokretanje:  python -m src.otpornost
"""
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms as T

from .config import CKPT_DIR, DEVICE, RESULTS_DIR
from .metrike import izracunaj
from .model import napravi_model
from .petlja import predvidi
from .podaci import LAZNI_DIJELOVI, SkupLica, izaberi, ucitaj_indeks
from torch.utils.data import DataLoader


class Degradacija:
    """Klasa (a ne lambda) da bi radila s vise procesa na Windowsu."""

    def __init__(self, kvalitet=None, faktor=1.0):
        self.kvalitet = kvalitet
        self.faktor = faktor

    def __call__(self, im):
        if self.faktor != 1.0:
            w, h = im.size
            im = im.resize((int(w * self.faktor), int(h * self.faktor)), Image.BICUBIC)
            im = im.resize((w, h), Image.BICUBIC)
        if self.kvalitet is not None:
            b = io.BytesIO()
            im.save(b, "JPEG", quality=self.kvalitet)
            b.seek(0)
            im = Image.open(b).convert("RGB")
        return im


USLOVI = {
    "original": Degradacija(),
    "JPEG 75": Degradacija(75),
    "JPEG 50": Degradacija(50),
    "JPEG 30": Degradacija(30),
    "pola velicine": Degradacija(None, 0.5),
    "pola + JPEG 50": Degradacija(50, 0.5),
}


# ime tezina -> (arhitektura, naziv u grafu i tabeli)
MODELI = {
    "final_efficientnet_b0": ("efficientnet_b0", "EfficientNet-B0"),
    "final_resnet18": ("resnet18", "ResNet-18"),
    "m7_efficientnet_b0_obrada": ("efficientnet_b0", "EfficientNet-B0 + obrada (M7)"),
}


def procijeni(ime, arh, naziv_modela, test):
    m = napravi_model(arh, pretreniran=False)
    m.load_state_dict(torch.load(CKPT_DIR / f"{ime}.pt", map_location=DEVICE))
    m = m.to(DEVICE).eval()
    dio = test["dio"].to_numpy()
    rez = {}
    for naziv, deg in USLOVI.items():
        t = T.Compose([deg, T.Resize(256), T.CenterCrop(224), T.ToTensor()])
        L = DataLoader(SkupLica(test, t), batch_size=32, num_workers=3,
                       pin_memory=True, persistent_workers=False)
        p, y = predvidi(m, L, DEVICE, naziv)
        rez[naziv] = {}
        for d in LAZNI_DIJELOVI:
            maska = (dio == "wiki") | (dio == d)
            rez[naziv][d] = izracunaj(p[maska], y[maska])["roc_auc"]
        print(f"{naziv_modela:30s} {naziv:15s} " +
              "  ".join(f"{d} {rez[naziv][d]:.3f}" for d in LAZNI_DIJELOVI), flush=True)
    del m
    torch.cuda.empty_cache()
    return rez


def main():
    test = izaberi(ucitaj_indeks(), "test", LAZNI_DIJELOVI)
    sve = {naziv: procijeni(ime, arh, naziv, test) for ime, (arh, naziv) in MODELI.items()
           if (CKPT_DIR / f"{ime}.pt").exists()}

    # graf: jedan panel po modelu
    x = list(USLOVI)
    fig, ose = plt.subplots(1, len(sve), figsize=(6.2 * len(sve), 4.4), squeeze=False)
    for ax, (arh, rez) in zip(ose[0], sve.items()):
        for d in LAZNI_DIJELOVI:
            ax.plot(x, [rez[u][d] for u in x], marker="o", lw=2, label=d)
        ax.axhline(0.5, ls="--", color="grey", lw=1, label="nasumicno")
        ax.set_ylim(0.4, 1.01)
        ax.set_ylabel("ROC-AUC")
        ax.set_title(arh)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", fontsize=9)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("Otpornost na obradu slike (test skup)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "otpornost.png", dpi=150)
    plt.close(fig)

    red = ["| model | uslov | " + " | ".join(LAZNI_DIJELOVI) + " |", "|---|---|" + "---:|" * 3]
    for arh, rez in sve.items():
        for u in x:
            red.append(f"| {arh} | {u} | " +
                       " | ".join(f"{rez[u][d]:.3f}" for d in LAZNI_DIJELOVI) + " |")
    (RESULTS_DIR / "otpornost.md").write_text("\n".join(red) + "\n", encoding="utf-8")
    (RESULTS_DIR / "otpornost.json").write_text(json.dumps(sve, indent=2), encoding="utf-8")
    print("\n".join(red))


if __name__ == "__main__":
    main()
