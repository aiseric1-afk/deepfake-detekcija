"""Faza M8 — priprema GAN skupa (potpuno nova porodica laziranja).

Nase tri metode su zamjena lica (InsightFace) i dva difuziona modela
(Stable Diffusion). GAN je treca porodica koju detektor nikad nije
vidio, pa je to najtezi test generalizacije.

Skup: "140k Real and Fake Faces" (Hugging Face, TheKernel01/140k-Real-and-Fake-Faces)
    stvarne = FFHQ (Flickr-Faces-HQ, NVIDIA)
    lazne   = StyleGAN ("1 Million Fake Faces")
    sve slike 256x256 JPEG

Koristimo samo dva dijela skupa (ukupno 40.000 slika):
    test        (10.000 + 10.000)  ->  nas 'test'
    validation  (10.000 + 10.000)  ->  nas 'trening' (80 %) i 'validacija' (20 %)

Provjere prije upotrebe (kao u M1):
    - JPEG kvalitet i poduzorkovanje boja isti su za stvarne i lazne slike,
      pa model ne moze razlikovati klase po formatu (vidi results/m8_priprema.json)
    - nijedna slika se ne ponavlja izmedju testa i treninga (MD5 bajtova)

Slike su vec 256x256 JPEG, isto kao nase pripremljene slike, pa ih ne
mijenjamo: bajtovi idu direktno u paket (kao src/pakovanje.py).

Ulaz:   <MPVI_DATA>/gan140k/raw/{test,validation}-0000?-of-00002.parquet
Izlaz:  <MPVI_DATA>/gan256/slike.bin, pomaci.npy, indeks.csv
        results/m8_priprema.json

Pokretanje:  python -m src.gan_priprema
"""
import collections
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, JpegImagePlugin

from .config import DATA_DIR, RESULTS_DIR

IZVOR = DATA_DIR / "gan140k" / "raw"
CILJ = DATA_DIR / "gan256"
DIO = {0: "ffhq", 1: "stylegan"}         # oznaka skupa -> nas naziv dijela
UDIO_VALIDACIJE = 0.20
SEED = 42


def _citaj(dio_skupa):
    """Svi redovi jednog dijela skupa (test ili validation)."""
    redovi = []
    for f in sorted(IZVOR.glob(f"{dio_skupa}-*.parquet")):
        for r in pq.read_table(f, columns=["image", "label"]).to_pylist():
            redovi.append((r["label"], r["image"]["path"], r["image"]["bytes"]))
    return redovi


def main():
    CILJ.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    zapisi = []                            # (split, oznaka, ime, bajtovi)
    for r in _citaj("test"):
        zapisi.append(("test", *r))
    val = _citaj("validation")
    for oznaka in (0, 1):                  # podjela po klasi, da obje budu 80/20
        klasa = [r for r in val if r[0] == oznaka]
        izbor = set(rng.choice(len(klasa), int(len(klasa) * UDIO_VALIDACIJE), replace=False))
        for i, r in enumerate(klasa):
            zapisi.append(("validacija" if i in izbor else "trening", *r))

    # provjera formata po klasi i provjera ponavljanja
    kvalitet = collections.defaultdict(collections.Counter)
    bajtova = collections.defaultdict(list)
    hes_split = collections.defaultdict(set)
    for split, oznaka, ime, b in zapisi:
        im = Image.open(io.BytesIO(b))
        q = im.quantization
        kvalitet[DIO[oznaka]][f"{im.format} {im.size[0]}x{im.size[1]} "
                              f"q0={q[0][0]} tabela={len(q)} "
                              f"poduzork={JpegImagePlugin.get_sampling(im)}"] += 1
        bajtova[DIO[oznaka]].append(len(b))
        hes_split[hashlib.md5(b).hexdigest()].add(split)
    ponovljene = sum(1 for s in hes_split.values() if len(s) > 1)

    # paket + indeks; redoslijed zapisa = redoslijed redova u indeksu
    pomaci = np.zeros((len(zapisi), 2), dtype=np.int64)
    redovi, pozicija = [], 0
    with open(CILJ / "slike.bin", "wb") as izlaz:
        for i, (split, oznaka, ime, b) in enumerate(zapisi):
            izlaz.write(b)
            pomaci[i] = (pozicija, len(b))
            pozicija += len(b)
            redovi.append({"putanja": f"{DIO[oznaka]}/{split}/{ime}", "dio": DIO[oznaka],
                           "oznaka": oznaka, "split": split})
    np.save(CILJ / "pomaci.npy", pomaci)
    df = pd.DataFrame(redovi)
    df.to_csv(CILJ / "indeks.csv", index=False, encoding="utf-8")

    stat = {
        "skup": "TheKernel01/140k-Real-and-Fake-Faces (test + validation)",
        "slika": len(df),
        "po_splitu": {s: {d: int(n) for d, n in g["dio"].value_counts().items()}
                      for s, g in df.groupby("split")},
        "format_po_klasi": {k: dict(v) for k, v in kvalitet.items()},
        "prosjecno_bajtova": {k: int(np.mean(v)) for k, v in bajtova.items()},
        "ponovljene_izmedju_splitova": ponovljene,
        "paket_gb": round(pozicija / 1e9, 3),
    }
    (RESULTS_DIR / "m8_priprema.json").write_text(
        json.dumps(stat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stat, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
