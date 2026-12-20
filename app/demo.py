"""Demo aplikacija: ucitaj sliku lica -> ocjena "stvarno / lazno" + Grad-CAM.

Pokretanje (iz foldera projekat/):
    python -m app.demo
pa otvoriti adresu koju ispise (obicno http://127.0.0.1:7860).

Primjeri u aplikaciji su iz TEST skupa — model ih nikad nije vidio.
"""
import shutil

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from src.config import CKPT_DIR, DEVICE, ROOT
from src.gradcam import GradCAM, preklopi
from src.model import napravi_model
from src.podaci import KORIJEN, ucitaj_indeks

IME, ARH = "final_efficientnet_b0", "efficientnet_b0"
PRIMJERI = ROOT / "app" / "primjeri"

PRIPREMA = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])


def pripremi_primjere():
    """Kopira po nekoliko slika iz test skupa, ako primjera jos nema."""
    PRIMJERI.mkdir(parents=True, exist_ok=True)
    if any(PRIMJERI.glob("*.jpg")):
        return sorted(PRIMJERI.glob("*.jpg"))
    test = ucitaj_indeks()
    test = test[test["split"] == "test"]
    rng = np.random.default_rng(3)
    for dio, n in [("wiki", 2), ("insight", 1), ("inpainting", 1), ("text2img", 1)]:
        red = test[test["dio"] == dio]
        for i in rng.choice(len(red), n, replace=False):
            src = KORIJEN / red.iloc[i]["putanja"]
            shutil.copy(src, PRIMJERI / f"{dio}_{i}.jpg")
    return sorted(PRIMJERI.glob("*.jpg"))


def ucitaj():
    m = napravi_model(ARH, pretreniran=False)
    m.load_state_dict(torch.load(CKPT_DIR / f"{IME}.pt", map_location=DEVICE))
    return m.to(DEVICE).eval()


MODEL = ucitaj()
CAM = GradCAM(MODEL, ARH)


def analiziraj(slika: Image.Image):
    if slika is None:
        return None, None, "Učitaj sliku."
    im = slika.convert("RGB")
    # isti put kao u pripremi podataka: razvuci na 512x512, pa 256x256
    im = im.resize((512, 512), Image.BICUBIC).resize((256, 256), Image.BICUBIC)
    x = PRIPREMA(im).unsqueeze(0).to(DEVICE)
    mapa, p = CAM(x)
    preklop = preklopi(x[0].permute(1, 2, 0).cpu().numpy(), mapa)

    if p >= 0.5:
        odluka = f"**LAŽNO** — model je {p:.0%} siguran da je slika izmijenjena ili generisana."
    else:
        odluka = f"**STVARNO** — model je {1 - p:.0%} siguran da je slika stvarna fotografija."
    tekst = (
        f"{odluka}\n\n"
        "Toplotna mapa pokazuje dijelove slike koji najviše povećavaju ocjenu *lažno*.\n\n"
        "> **Ograničenje:** model je treniran na tri metode lažiranja iz skupa DeepFakeFace "
        "(zamjena lica InsightFace, Stable Diffusion inpainting, Stable Diffusion 1.5). "
        "Naš eksperiment unakrsne generalizacije pokazao je da detektor na **nepoznatim** "
        "metodama lažiranja može pasti na nivo nasumičnog pogađanja, a od lica iz GAN-a "
        "(StyleGAN), porodice koju nije vidio, prepozna samo četvrtinu — ocjena za slike iz "
        "drugih generatora nije pouzdana."
    )
    return {"lažno": p, "stvarno": 1 - p}, (preklop * 255).astype(np.uint8), tekst


with gr.Blocks(title="Detekcija deepfake lica") as aplikacija:
    gr.Markdown(
        "# Detekcija deepfake lica\n"
        "EfficientNet-B0 treniran na skupu DeepFakeFace (zamjena lica, inpainting, potpuno "
        "generisana lica). Projekat iz predmeta *Metode i primjena vještačke "
        "inteligencije*, ETF Sarajevo."
    )
    primjeri = pripremi_primjere()
    with gr.Row():
        with gr.Column():
            # pri otvaranju je ucitan jedan primjer i odmah analiziran
            ulaz = gr.Image(value=str(primjeri[0]), type="pil", label="Slika lica")
            dugme = gr.Button("Analiziraj", variant="primary")
            gr.Examples([[str(p)] for p in primjeri], inputs=ulaz,
                        label="Primjeri iz test skupa (model ih nije vidio)")
        with gr.Column():
            ocjena = gr.Label(label="Ocjena", num_top_classes=2)
            mapa = gr.Image(label="Grad-CAM: na šta model gleda")
            opis = gr.Markdown()
    dugme.click(analiziraj, inputs=ulaz, outputs=[ocjena, mapa, opis])
    aplikacija.load(analiziraj, inputs=ulaz, outputs=[ocjena, mapa, opis])

if __name__ == "__main__":
    aplikacija.launch()
