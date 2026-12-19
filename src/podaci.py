"""Ucitavanje pripremljenih slika (256x256) prema indeksu iz faze M1.

Skup za jedan eksperiment = stvarne slike (wiki) + izabrani dijelovi
laznih slika, iz jednog skupa podjele (trening / validacija / test).
Koriste se samo redovi oznaceni kao 'zadrzano' — insight slike cija je
pozadina u drugom skupu su izbacene da ne bi bilo curenja.

Od faze M8 postoji i GAN skup (stvarne FFHQ + lazne StyleGAN, vidi
src/gan_priprema.py). Redovi oba skupa mogu se spojiti u jedan skup za
trening; kolona 'skup' kaze iz kojeg paketa se cita slika.
"""
import io
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .config import DATA_DIR

KORIJEN = DATA_DIR / "dff256"
PAKET = KORIJEN / "slike.bin"            # sve slike u jednom fajlu (src/pakovanje.py)
POMACI = KORIJEN / "pomaci.npy"
LAZNI_DIJELOVI = ["insight", "inpainting", "text2img"]

# M8: GAN skup (src/gan_priprema.py) — stvarne FFHQ, lazne StyleGAN
GAN_KORIJEN = DATA_DIR / "gan256"
GAN_DIJELOVI = ["ffhq", "stylegan"]
PAKETI = {"dff": (PAKET, POMACI),
          "gan": (GAN_KORIJEN / "slike.bin", GAN_KORIJEN / "pomaci.npy")}


def ucitaj_indeks() -> pd.DataFrame:
    df = pd.read_csv(KORIJEN / "indeks.csv",
                     dtype={"pozadina_osoba": str, "pozadina_udaljenost": str, "razlog": str})
    df["red"] = np.arange(len(df))       # pozicija zapisa u paketu
    df["skup"] = "dff"
    return df[df["zadrzano"] == 1].reset_index(drop=True)


def gan_postoji() -> bool:
    return (GAN_KORIJEN / "indeks.csv").exists()


def ucitaj_gan_indeks() -> pd.DataFrame:
    """Indeks GAN skupa; ista pravila kao nas: oznaka 0 = stvarno, 1 = lazno."""
    df = pd.read_csv(GAN_KORIJEN / "indeks.csv")
    df["red"] = np.arange(len(df))
    df["skup"] = "gan"
    return df


def izaberi_gan(gan_indeks, split, n_po_klasi=None, seed=0):
    """FFHQ (stvarne) + StyleGAN (lazne) iz jednog skupa podjele."""
    s = gan_indeks[gan_indeks["split"] == split]
    if n_po_klasi is not None:
        s = pd.concat([g.sample(min(len(g), n_po_klasi), random_state=seed)
                       for _, g in s.groupby("oznaka")])
    return s.reset_index(drop=True)


def zagrij_kes(blok=64 * 2**20, paket=PAKET):
    """Procita paket redom jednom, pa ga operativni sistem drzi u RAM-u.
    Na HDD-u je to razlika izmedju ~70 i nekoliko stotina slika u sekundi."""
    if not paket.exists():
        return
    with open(paket, "rb") as f:
        while f.read(blok):
            pass


def izaberi(indeks, split, lazni, n_po_klasi=None, seed=0):
    """Redovi za jedan skup: stvarne + izabrani lazni dijelovi.

    n_po_klasi: ako je zadano, svaka klasa se svede na tacno toliko slika,
    da bi eksperimenti s razlicitim metodama bili uporedivi.
    """
    s = indeks[indeks["split"] == split]
    stvarne = s[s["dio"] == "wiki"]
    lazne = s[s["dio"].isin(lazni)]
    if n_po_klasi is not None:
        rng = np.random.default_rng(seed)
        def svedi(df):
            if len(df) <= n_po_klasi:
                return df
            return df.iloc[rng.choice(len(df), n_po_klasi, replace=False)]
        stvarne, lazne = svedi(stvarne), svedi(lazne)
    return pd.concat([stvarne, lazne]).reset_index(drop=True)


class SkupLica(Dataset):
    """Cita iz paketa ako postoji, inace iz pojedinacnih fajlova.

    Redovi mogu biti iz vise skupova (kolona 'skup': 'dff' ili 'gan'),
    npr. kad se u trening (M9) dodaju GAN slike. GAN skup postoji samo
    kao paket."""

    def __init__(self, redovi: pd.DataFrame, transformacija):
        self.putanje = redovi["putanja"].tolist()
        self.oznake = redovi["oznaka"].astype(np.int64).tolist()
        self.skup = (redovi["skup"] if "skup" in redovi else pd.Series("dff", index=redovi.index)).tolist()
        self.t = transformacija
        self.paket = PAKET.exists() and POMACI.exists()
        self.pomaci = np.zeros((len(redovi), 2), dtype=np.int64)
        redovi_u_paketu = redovi["red"].to_numpy()
        for ime, (_, pomaci) in PAKETI.items():
            maska = np.array([s == ime for s in self.skup])
            if maska.any() and pomaci.exists():
                self.pomaci[maska] = np.load(pomaci)[redovi_u_paketu[maska]]
        self._mm = {}                    # otvara se posebno u svakom procesu

    def __len__(self):
        return len(self.oznake)

    def _bajtovi(self, i):
        skup = self.skup[i]
        if skup not in self._mm:
            self._mm[skup] = np.memmap(PAKETI[skup][0], dtype=np.uint8, mode="r")
        pocetak, duzina = self.pomaci[i]
        return self._mm[skup][pocetak:pocetak + duzina].tobytes()

    def __getitem__(self, i):
        if self.skup[i] == "dff" and not self.paket:
            izvor = KORIJEN / self.putanje[i]
        else:
            izvor = io.BytesIO(self._bajtovi(i))
        with Image.open(izvor) as im:
            x = self.t(im.convert("RGB"))
        return x, self.oznake[i]


class NasumicnaObrada:
    """Faza M7: obrada kao na drustvenoj mrezi, ali NASUMICNO i samo u treningu.

    Detektor iz M5 gubi tragove laziranja cim se slika smanji ili ponovo
    kompresuje. Ako u treningu dio slika prodje kroz istu obradu, model ne
    smije racunati na sitne tragove koje JPEG brise (Wang i sar., 2020).

        smanjivanje  vjerovatnoca 0.3, faktor 0.5-1.0, pa vracanje na velicinu
        JPEG         vjerovatnoca 0.5, kvalitet 30-95

    Klasa, a ne lambda, da bi radila s vise procesa na Windowsu. Modul
    'random' PyTorch posebno postavlja u svakom radniku, pa radnici ne
    ponavljaju iste obrade.
    """

    def __init__(self, p_smanji=0.3, faktor=(0.5, 1.0), p_jpeg=0.5, kvalitet=(30, 95)):
        self.p_smanji, self.faktor = p_smanji, faktor
        self.p_jpeg, self.kvalitet = p_jpeg, kvalitet

    def __call__(self, im):
        if random.random() < self.p_smanji:
            w, h = im.size
            f = random.uniform(*self.faktor)
            im = im.resize((int(w * f), int(h * f)), Image.BICUBIC).resize((w, h), Image.BICUBIC)
        if random.random() < self.p_jpeg:
            b = io.BytesIO()
            im.save(b, "JPEG", quality=random.randint(*self.kvalitet))
            b.seek(0)
            im = Image.open(b).convert("RGB")
        return im


def transformacije(velicina=224, trening=True, obrada=False):
    """Slike su sacuvane kao 256x256; uzima se isjecak velicine 'velicina'.
    obrada=True (samo u treningu): nasumicno smanjivanje i JPEG, faza M7."""
    skala = int(round(velicina * 256 / 224))
    if trening:
        return T.Compose([
            *([NasumicnaObrada()] if obrada else []),
            T.Resize(skala), T.RandomCrop(velicina),
            T.RandomHorizontalFlip(),          # lice ogledalno je i dalje lice
            T.ToTensor(),                       # [0, 1]; normalizacija je u modelu
        ])
    return T.Compose([T.Resize(skala), T.CenterCrop(velicina), T.ToTensor()])


def loader(redovi, velicina=224, trening=True, batch=64, radnika=3, obrada=False):
    return DataLoader(
        SkupLica(redovi, transformacije(velicina, trening, obrada)),
        batch_size=batch, shuffle=trening, num_workers=radnika,
        pin_memory=torch.cuda.is_available(), persistent_workers=radnika > 0,
        drop_last=trening,
    )
