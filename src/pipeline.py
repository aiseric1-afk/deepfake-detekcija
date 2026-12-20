"""Cijeli projekat kao jedan lanac (pipeline): problem -> test -> nalaz -> rjesenje.

Svaki korak odgovara na jedno pitanje. Nalaz jednog koraka je problem
koji rjesava sljedeci:

    1  podaci           skup ima skrivene precice              -> priprema ih uklanja
    2  model            koji model uzeti                         -> transfer learning
    3  generalizacija   radi li na metodi koju nije vidio        -> NE (glavni nalaz)
    4  vise metoda      pomaze li vise metoda u treningu         -> ne pomaze
    5  objasnjenje      na sta detektor gleda, je li otporan     -> gleda lice, ali JPEG ga rusi
    6  otpornost        rjesenje: obrada slika u treningu        -> otpornost popravljena
    7  GAN              nova porodica (StyleGAN)                 -> isti problem kao u koraku 3
    8  rjesenje         GAN u treningu, CLIP osobine             -> CLIP djelimicno, GAN u treningu ne
    9  demo             aplikacija za jednu sliku

Upotreba:
    python -m src.pipeline                 pregled: svaki korak, njegov nalaz iz results/
    python -m src.pipeline --korak 7       pokrene komande jednog koraka
    python -m src.pipeline --sve           pokrene sve korake redom (vise sati na GTX 1650 SUPER)
    python -m src.pipeline --komande       samo ispise komande, bez pokretanja
    python -m src.pipeline --dijagram      nacrta results/pipeline.png i m9_poredjenje.png

Podaci se prvo preuzimaju rucno (README, "Upotreba"): cetiri zipa
DeepFakeFace i dva dijela skupa 140k Real and Fake Faces.
"""
import argparse
import json
import subprocess
import sys

from .config import RESULTS_DIR


def _json(ime):
    p = RESULTS_DIR / f"{ime}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _auc(ime, metoda):
    r = _json(ime)
    return r["test"][metoda]["roc_auc"] if r and metoda in r["test"] else None


def _f(x):
    return "—" if x is None else f"{x:.3f}"


def _z(x):
    """dvije decimale s decimalnim zarezom, za slike"""
    return "—" if x is None else f"{x:.2f}".replace(".", ",")


METODE = ("insight", "inpainting", "text2img")


def _clip(scenarij, metoda):
    c = _json("m9_clip")
    return c[scenarij]["test"][metoda] if c and scenarij in c else None


# ---------------------------------------------------------------- nalazi
def nalaz_podaci():
    r = _json("m1_priprema")
    if not r:
        return None
    return (f"insight: {r['insight_s_pronadjenom_pozadinom']} od 30.000 slika ima pozadinu druge osobe "
            f"iz skupa; {r['insight_izbaceno_curenje']} izbaceno da ne bude curenja. "
            f"Sve slike razvucene na 512x512 pa 256x256, isti JPEG.")


def nalaz_model():
    return (f"mali CNN od nule: insight {_f(_auc('m2_mali_cnn', 'insight'))}, "
            f"ResNet-18 (ImageNet): insight {_f(_auc('m2_resnet18', 'insight'))} "
            f"-> dalje samo pretrenirane mreze")


def nalaz_generalizacija():
    m = {d: {t: _auc(f"m3_{d}", t) for t in ("insight", "inpainting", "text2img")}
         for d in ("insight", "inpainting", "text2img")}
    if any(v is None for r in m.values() for v in r.values()):
        return None
    van = [m[d][t] for d in m for t in m[d] if d != t and (d, t) != ("inpainting", "text2img")]
    dij = [m[d][d] for d in m]
    return (f"vidjena metoda {min(dij):.3f}–{max(dij):.3f}, nevidjena {min(van):.3f}–{max(van):.3f} "
            f"(osim inpainting -> text2img {m['inpainting']['text2img']:.3f}, oba Stable Diffusion)")


def nalaz_vise_metoda():
    parovi = [("m4_bez_insight", "insight"), ("m4_bez_inpainting", "inpainting"),
              ("m4_bez_text2img", "text2img")]
    v = [f"{t} {_f(_auc(i, t))}" for i, t in parovi]
    return "izostavljena metoda: " + ", ".join(v) + " -> nije bolje od najbolje pojedinacne"


def nalaz_objasnjenje():
    p, o = _json("m5_paznja"), _json("otpornost")
    if not p or not o:
        return None
    s = p.get("final_efficientnet_b0") or {}
    omjer = ", ".join(f"{k} {v['omjer']:.2f}x" for k, v in s.items())
    e = o["EfficientNet-B0"]
    return (f"paznja u izmijenjenom dijelu: {omjer}; "
            f"pola velicine + JPEG 50 rusi AUC na {min(e['pola + JPEG 50'].values()):.2f}–"
            f"{max(e['pola + JPEG 50'].values()):.2f}")


def nalaz_otpornost():
    o = _json("otpornost")
    if not o:
        return None
    k = [k for k in o if "obrad" in k.lower()]
    if not k:
        return None
    prije = o["EfficientNet-B0"]["pola + JPEG 50"]
    poslije = o[k[0]]["pola + JPEG 50"]
    return ("pola velicine + JPEG 50: " +
            ", ".join(f"{m} {prije[m]:.2f} -> {poslije[m]:.2f}" for m in prije))


def nalaz_gan():
    r = _json("m8_gan_test")
    if not r:
        return None
    f = r["final_efficientnet_b0"]
    sve = [x["auc_gan"] for x in r.values()]
    return (f"finalni EfficientNet-B0 na GAN licima: AUC {f['auc_gan']:.3f} "
            f"(na svojim metodama {f['auc_vidjene']:.3f}); svi modeli {min(sve):.3f}–{max(sve):.3f}")


def nalaz_rjesenje():
    dijelovi = []
    for ime, t in (("m9_bez_insight_gan", "insight"), ("m9_bez_inpainting_gan", "inpainting"),
                   ("m9_bez_text2img_gan", "text2img")):
        a, b = _auc(ime.replace("m9", "m4").replace("_gan", ""), t), _auc(ime, t)
        if b is not None:
            dijelovi.append(f"{t} {_f(a)} -> {_f(b)}")
    if dijelovi:
        dijelovi = ["GAN u treningu, izostavljena metoda: " + ", ".join(dijelovi)]
    if _json("m9_clip"):
        dijelovi.append("CLIP sonda, izostavljena metoda: " +
                        ", ".join(f"{t} {_f(_clip('bez ' + t, t))}" for t in METODE) +
                        f"; sve tri nase -> GAN {_f(_clip('sve tri nase', 'stylegan'))}")
    return "; ".join(dijelovi) or None


# ---------------------------------------------------------------- koraci
M = [sys.executable, "-m"]
KORACI = [
    {"broj": 1, "naziv": "Podaci (M1)",
     "problem": "Ima li skup prečice po kojima se lažne slike prepoznaju bez gledanja lica?",
     "komande": [M + ["src.analiza_m1"], M + ["src.priprema"], M + ["src.pakovanje"]],
     "nalaz": nalaz_podaci,
     "dalje": "Rješenje: ujednačena geometrija i format, podjela po osobi bez curenja."},
    {"broj": 2, "naziv": "Bazni model i transfer learning (M2)",
     "problem": "Može li mala mreža od nule, ili treba pretrenirana?",
     "komande": [M + ["src.eksperiment", "--ime", "m2_mali_cnn", "--model", "mali_cnn", "--velicina", "128",
                      "--epohe", "8", "--n-po-klasi", "21000", "--amp"],
                 M + ["src.eksperiment", "--ime", "m2_resnet18", "--model", "resnet18", "--epohe", "5",
                      "--n-po-klasi", "21000", "--amp"]],
     "nalaz": nalaz_model,
     "dalje": "Rješenje: ResNet-18 i EfficientNet-B0 s ImageNet težinama."},
    {"broj": 3, "naziv": "Unakrsna generalizacija (M3)",
     "problem": "Radi li detektor na metodi lažiranja koju nije vidio?",
     "komande": [M + ["src.eksperiment", "--ime", f"m3_{d}", "--trening", d, "--epohe", "6",
                      "--n-po-klasi", "16301"] for d in ("insight", "inpainting", "text2img")]
                + [M + ["src.matrica"]],
     "nalaz": nalaz_generalizacija,
     "dalje": "Problem: generalizacija ne radi. Korak 4 i 8 traže rješenje."},
    {"broj": 4, "naziv": "Više metoda u treningu (M4) i finalni modeli",
     "problem": "Pomaže li ako detektor u treningu vidi dvije metode?",
     "komande": [M + ["src.eksperiment", "--ime", f"m4_bez_{d}", "--trening", *o, "--epohe", "6",
                      "--n-po-klasi", "16301"]
                 for d, o in (("insight", ["inpainting", "text2img"]),
                              ("inpainting", ["insight", "text2img"]),
                              ("text2img", ["insight", "inpainting"]))]
                + [M + ["src.eksperiment", "--ime", "final_resnet18", "--model", "resnet18", "--epohe", "8",
                        "--n-po-klasi", "21000"],
                   M + ["src.eksperiment", "--ime", "final_efficientnet_b0", "--model", "efficientnet_b0",
                        "--epohe", "6", "--n-po-klasi", "21000", "--batch", "24"],
                   M + ["src.matrica"]],
     "nalaz": nalaz_vise_metoda,
     "dalje": "Prvi pokušaj rješenja nije uspio. Finalni model: EfficientNet-B0."},
    {"broj": 5, "naziv": "Grad-CAM i otpornost (M5)",
     "problem": "Gleda li detektor izmijenjeni dio lica? Preživljava li obradu kao na društvenoj mreži?",
     "komande": [M + ["src.evaluacija"], M + ["src.gradcam_m3"], M + ["src.otpornost"]],
     "nalaz": nalaz_objasnjenje,
     "dalje": "Problem: kompresija briše tragove. Korak 6 ga rješava."},
    {"broj": 6, "naziv": "Trening uz obradu slike (M7)",
     "problem": "Rješenje za otpornost: nasumična JPEG kompresija i smanjivanje u treningu.",
     "komande": [M + ["src.eksperiment", "--ime", "m7_efficientnet_b0_obrada", "--model", "efficientnet_b0",
                      "--epohe", "6", "--n-po-klasi", "21000", "--batch", "24", "--obrada"],
                 M + ["src.otpornost"]],
     "nalaz": nalaz_otpornost,
     "dalje": "Otpornost popravljena za obrade iz istog raspona kao u treningu."},
    {"broj": 7, "naziv": "Nova porodica: GAN lica (M8)",
     "problem": "Prepoznaje li detektor lica iz GAN-a (StyleGAN), porodice koju nikad nije vidio?",
     "komande": [M + ["src.gan_priprema"], M + ["src.gan_test"]],
     "nalaz": nalaz_gan,
     "dalje": "Problem 1 i na novoj porodici, i kod modela koji su vidjeli sve tri metode."},
    {"broj": 8, "naziv": "Rješenje za generalizaciju (M9)",
     "problem": "(a) pomaže li GAN porodica u treningu? (b) pomažu li opšte osobine iz CLIP-a?",
     "komande": [M + ["src.eksperiment", "--ime", f"m9_bez_{d}_gan", "--trening", *o, "--epohe", "6",
                      "--n-po-klasi", "16301", "--gan"]
                 for d, o in (("insight", ["inpainting", "text2img"]),
                              ("inpainting", ["insight", "text2img"]),
                              ("text2img", ["insight", "inpainting"]))]
                + [M + ["src.eksperiment", "--ime", "m9_efficientnet_b0_gan", "--model", "efficientnet_b0",
                        "--epohe", "6", "--n-po-klasi", "21000", "--batch", "24", "--gan"],
                   M + ["src.clip_sonda"]],
     "nalaz": nalaz_rjesenje,
     "dalje": "Problem 1 djelimično riješen: CLIP osobine prenose se na metode koje model nije "
              "vidio, GAN porodica u treningu ne. Detalji: README, Rezultati, korak 8."},
    {"broj": 9, "naziv": "Demo (M6)",
     "problem": "Ocjena jedne slike s Grad-CAM mapom i upozorenjem o ograničenjima.",
     "komande": [M + ["app.demo"]],
     "nalaz": lambda: "python -m app.demo, pa otvoriti http://127.0.0.1:7860",
     "dalje": ""},
]


def pregled():
    for k in KORACI:
        print(f"\n[{k['broj']}] {k['naziv']}")
        print(f"    problem:  {k['problem']}")
        n = k["nalaz"]()
        print(f"    nalaz:    {n if n else '(jos nije pokrenuto)'}")
        if k["dalje"]:
            print(f"    dalje:    {k['dalje']}")


def pokreni(k, samo_ispis=False):
    for c in k["komande"]:
        print("$ python " + " ".join(c[1:]), flush=True)
        if not samo_ispis and c[2] != "app.demo":
            subprocess.run(c, check=True)


# ---------------------------------------------------------------- dijagram
# (korak, kratak nalaz, ishod); ishod odredjuje oznaku desno
ISHOD = {"problem": ("nađen problem", "#f47230"), "rjesenje": ("rješenje", "#257de0"),
         "djelimicno": ("djelimično rješenje", "#257de0"),
         "bez": ("ne pomaže", "#8a8a8a"), "korak": ("", "#d0d0d0")}


def kratki_nalazi():
    g = _json("m8_gan_test") or {}
    fin = g.get("final_efficientnet_b0", {}).get("auc_gan")
    return {
        1: ("3 prečice u skupu (format, razvlačenje, dijeljene pozadine)",
            "ujednačene slike, podjela po osobi", "rjesenje"),
        2: ("mali CNN od nule 0,49–0,81; ResNet-18 s ImageNet 0,95–1,00",
            "dalje samo pretrenirane mreže", "korak"),
        3: ("na metodi koju nije vidio 0,35–0,72",
            "PROBLEM 1: generalizacija", "problem"),
        4: ("dvije metode u treningu: 0,61 / 0,64 / 0,95",
            "nije bolje od najbolje jedne", "bez"),
        5: ("gleda izmijenjeni dio; JPEG + smanjenje: 0,64–0,72",
            "PROBLEM 2: otpornost", "problem"),
        6: ("obrada u treningu: 0,64–0,72 → 0,83–0,99",
            "problem 2 riješen (za poznate obrade)", "rjesenje"),
        7: (f"GAN lica: finalni model {_f(fin).replace('.', ',')}, svi modeli 0,49–0,62",
            "problem 1 i na novoj porodici", "problem"),
    }


def kratki_m9():
    """(tekst nalaza, sta dalje, ishod) za korak 8, iz results/m9_*.json"""
    a = " / ".join(_z(_auc(f"m9_bez_{t}_gan", t)) for t in METODE)
    b = " / ".join(_z(_clip(f"bez {t}", t)) for t in METODE)
    g = _z(_clip("sve tri nase", "stylegan"))
    return (f"izostavljena metoda: GAN u treningu {a}; CLIP {b}; CLIP na GAN licima {g}",
            "problem 1 djelimično riješen: CLIP osobine da, GAN u treningu ne", "djelimicno")


def nacrtaj_dijagram(nalazi_m9=None, putanja=None):
    """results/pipeline.png: lanac koraka, svaki s nalazom i ishodom.
    nalazi_m9: (tekst nalaza, sta dalje, ishod) za korak 8; bez njega iz results/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    n = kratki_nalazi()
    n[8] = nalazi_m9 or kratki_m9()
    n[9] = ("ocjena jedne slike + Grad-CAM + upozorenje", "aplikacija", "korak")
    fig, ax = plt.subplots(figsize=(8.0, 9.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    visina, razmak = 8.6, 2.4
    for i, k in enumerate(KORACI):
        y = 100 - (i + 1) * (visina + razmak) + razmak
        tekst, dalje, ishod = n[k["broj"]]
        oznaka, boja = ISHOD[ishod]
        ax.add_patch(FancyBboxPatch((1, y), 98, visina, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#f6f6f6", ec="#c8c8c8", lw=0.8))
        ax.add_patch(FancyBboxPatch((1, y), 1.6, visina, boxstyle="square,pad=0", fc=boja, ec="none"))
        ax.text(4.5, y + visina - 2.2, f"{k['broj']}. {k['naziv']}", fontsize=9.5,
                fontweight="bold", va="center", color="#191919")
        ax.text(4.5, y + visina / 2 - 0.7, tekst, fontsize=8.3, va="center", color="#191919")
        ax.text(4.5, y + 1.9, "→ " + dalje, fontsize=8.3, va="center", color="#191919", style="italic")
        if oznaka:
            ax.text(97.5, y + visina - 2.2, oznaka, fontsize=8, va="center", ha="right",
                    color="#191919", fontweight="bold")
        if i < len(KORACI) - 1:
            ax.annotate("", xy=(10, y - razmak + 0.2), xytext=(10, y - 0.1),
                        arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=1))
    fig.tight_layout()
    fig.savefig(putanja or RESULTS_DIR / "pipeline.png", dpi=150)
    plt.close(fig)


def nacrtaj_poredjenje(putanja=None):
    """results/m9_poredjenje.png: metoda koju model nije vidio u treningu,
    prije rjesenja (CNN) i poslije (GAN u treningu, CLIP osobine)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = (_json("m8_gan_test") or {}).get("final_efficientnet_b0", {}).get("auc_gan")
    redovi = list(METODE) + ["stylegan"]
    nazivi = ["zamjena lica\n(insight)", "inpainting", "generisano\n(text2img)",
              "GAN lica\n(StyleGAN)"]
    serije = [   # (naziv, boja, vrijednost po redu); kategorijske boje redom 1-3
        ("CNN: izostavljena metoda (M4); za GAN finalni EfficientNet-B0", "#257de0",
         [_auc(f"m4_bez_{t}", t) for t in METODE] + [g]),
        ("CNN + GAN porodica u treningu (M9a)", "#f47230",
         [_auc(f"m9_bez_{t}_gan", t) for t in METODE] + [None]),
        ("CLIP osobine + linearni klasifikator (M9b)", "#00b894",
         [_clip(f"bez {t}", t) for t in METODE] + [_clip("sve tri nase", "stylegan")]),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    pomak = (-0.22, 0.0, 0.22)
    for (naziv, boja, vr), dy in zip(serije, pomak):
        for i, v in enumerate(vr):
            if v is None:
                continue
            ax.plot(v, i + dy, "o", ms=8, color=boja, mec="white", mew=1.5, zorder=3,
                    label=naziv if i == 0 else None)
            ax.text(v + 0.008, i + dy, _z(v), fontsize=8, va="center", color="#191919")
    ax.text(0.505, 3, "M9a nema: GAN mu je u treningu",
            fontsize=7.5, va="center", color="#444444", style="italic")
    ax.axvline(0.5, color="#8a8a8a", lw=1, ls="--", zorder=1)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks(range(len(redovi)), nazivi, fontsize=8.5)
    ax.set_xlabel("ROC-AUC na metodi koju model NIJE vidio u treningu  (0,5 = nasumično)",
                  fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8a8a")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.25), ncol=1, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(putanja or RESULTS_DIR / "m9_poredjenje.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--korak", type=int, choices=[k["broj"] for k in KORACI])
    p.add_argument("--sve", action="store_true")
    p.add_argument("--komande", action="store_true")
    p.add_argument("--dijagram", action="store_true")
    a = p.parse_args()
    if a.dijagram:
        nacrtaj_dijagram()
        nacrtaj_poredjenje()
        print("upisano: results/pipeline.png, results/m9_poredjenje.png")
    elif a.korak:
        pokreni(next(k for k in KORACI if k["broj"] == a.korak), a.komande)
    elif a.sve or a.komande:
        for k in KORACI:
            print(f"\n# [{k['broj']}] {k['naziv']}")
            pokreni(k, a.komande)
    else:
        pregled()


if __name__ == "__main__":
    main()
