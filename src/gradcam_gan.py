"""Grad-CAM na GAN licima: gdje detektor gleda kad vidi novu porodicu?

Za nekoliko slika iz GAN testa (StyleGAN = lazne, FFHQ = stvarne)
crta mapu paznje dva modela:
    finalni EfficientNet-B0 — nikad nije vidio GAN
    isti model s GAN porodicom u treningu (M9)

Uz svaku mapu pise p(lazno). Mapa pokazuje GDJE model gleda, ne i
ZASTO odlucuje: ako oba modela gledaju isti dio lica, a ocjene su im
razlicite, razlika je u tome sta u tom dijelu prepoznaju.

Izlaz:  results/m8_gradcam_gan.png
Pokretanje:  python -m src.gradcam_gan    (poslije src.gan_test i M9 treninga)
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .config import CKPT_DIR, DEVICE, RESULTS_DIR
from .gradcam import GradCAM, preklopi
from .model import napravi_model
from .podaci import PAKETI, izaberi_gan, ucitaj_gan_indeks

MODELI = [("final_efficientnet_b0", "finalni model\nbez GAN-a u treningu"),
          ("m9_efficientnet_b0_gan", "isti model + GAN\nu treningu (M9)")]
N_LAZNIH, N_STVARNIH = 4, 2


def _slika(red, mm, pomaci):
    pocetak, duzina = pomaci[red]
    with Image.open(io.BytesIO(mm[pocetak:pocetak + duzina].tobytes())) as im:
        return im.convert("RGB")


def main():
    test = izaberi_gan(ucitaj_gan_indeks(), "test")
    izbor = [test[test["oznaka"] == 1].sample(N_LAZNIH, random_state=7),
             test[test["oznaka"] == 0].sample(N_STVARNIH, random_state=7)]
    redovi = [r for df in izbor for _, r in df.iterrows()]
    paket, pomaci_f = PAKETI["gan"]
    mm, pomaci = np.memmap(paket, dtype=np.uint8, mode="r"), np.load(pomaci_f)
    t = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])

    modeli = []
    for ime, naziv in MODELI:
        if not (CKPT_DIR / f"{ime}.pt").exists():
            print(f"nema tezina {ime}.pt — preskacem")
            continue
        m = napravi_model("efficientnet_b0", pretreniran=False)
        m.load_state_dict(torch.load(CKPT_DIR / f"{ime}.pt", map_location=DEVICE))
        modeli.append((naziv, GradCAM(m.to(DEVICE), "efficientnet_b0")))

    fig, osi = plt.subplots(len(redovi), 1 + len(modeli),
                            figsize=(2.3 * (1 + len(modeli)), 2.35 * len(redovi)))
    for i, r in enumerate(redovi):
        x = t(_slika(int(r["red"]), mm, pomaci)).unsqueeze(0)
        rgb = x[0].permute(1, 2, 0).numpy()
        osi[i, 0].imshow(rgb)
        osi[i, 0].set_title("StyleGAN (lažno)" if r["oznaka"] == 1 else "FFHQ (stvarno)", fontsize=9)
        for j, (naziv, cam) in enumerate(modeli, start=1):
            mapa, p = cam(x.to(DEVICE))
            osi[i, j].imshow(preklopi(rgb, mapa))
            osi[i, j].set_title((naziv + "\n" if i == 0 else "") + f"p(lažno) = {p:.2f}", fontsize=8)
    for a in osi.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "m8_gradcam_gan.png", dpi=130)
    plt.close(fig)
    print("upisano: results/m8_gradcam_gan.png")


if __name__ == "__main__":
    main()
