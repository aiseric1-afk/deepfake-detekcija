"""Sastavlja rezultate faze M3 u matricu unakrsne generalizacije.

Red = metoda na kojoj je model treniran, kolona = metoda na kojoj je
testiran. Dijagonala = poznata metoda, ostalo = generalizacija.

Izlaz:
    results/m3_matrica.png     toplotna mapa ROC-AUC
    results/m3_matrica.md      ista tabela kao tekst
    results/krive_ucenja.png   val AUC po epohama za sve eksperimente
    results/m4_generalizacija.png, m4_tabela.md   faza M4 (ako postoje rezultati)

Pokretanje:  python -m src.matrica
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import RESULTS_DIR

METODE = ["insight", "inpainting", "text2img"]
NAZIV = {"insight": "zamjena lica\n(insight)", "inpainting": "inpainting",
         "text2img": "generisano\n(text2img)"}


def ucitaj(ime):
    p = RESULTS_DIR / f"{ime}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    M = np.full((3, 3), np.nan)
    for i, tr in enumerate(METODE):
        r = ucitaj(f"m3_{tr}")
        if r is None:
            continue
        for j, te in enumerate(METODE):
            M[i, j] = r["test"][te]["roc_auc"]

    # --- toplotna mapa ---
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    slika = ax.imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(3), [NAZIV[m] for m in METODE])
    ax.set_yticks(range(3), [NAZIV[m] for m in METODE])
    ax.set_xlabel("testirano na")
    ax.set_ylabel("trenirano na")
    for i in range(3):
        for j in range(3):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        fontsize=13, fontweight="bold" if i == j else "normal")
    ax.set_title("ROC-AUC: unakrsna generalizacija (ResNet-18)")
    fig.colorbar(slika, ax=ax, fraction=0.046, label="ROC-AUC  (0,5 = nasumicno)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "m3_matrica.png", dpi=150)
    plt.close(fig)

    # --- tekstualna tabela ---
    red = ["| trenirano \\ testirano | " + " | ".join(METODE) + " | prosjek nevidjenih |",
           "|---|" + "---:|" * 4]
    for i, tr in enumerate(METODE):
        nevidjene = [M[i, j] for j in range(3) if j != i and not np.isnan(M[i, j])]
        celije = [(f"**{M[i, j]:.3f}**" if i == j else f"{M[i, j]:.3f}") for j in range(3)]
        prosj = f"{np.mean(nevidjene):.3f}" if nevidjene else "—"
        red.append(f"| {tr} | " + " | ".join(celije) + f" | {prosj} |")
    (RESULTS_DIR / "m3_matrica.md").write_text("\n".join(red) + "\n", encoding="utf-8")
    print("\n".join(red))

    # --- krive ucenja ---
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for ime in ["m2_mali_cnn", "m2_resnet18"] + [f"m3_{m}" for m in METODE]:
        r = ucitaj(ime)
        if r is None:
            continue
        e = [h["epoha"] for h in r["historija"]]
        a = [h.get("roc_auc", np.nan) for h in r["historija"]]
        ax.plot(e, a, marker="o", label=ime)
    ax.axhline(0.5, color="grey", ls="--", lw=1, label="nasumicno")
    ax.set_xlabel("epoha")
    ax.set_ylabel("ROC-AUC na validaciji")
    ax.set_ylim(0.4, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Krive ucenja")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "krive_ucenja.png", dpi=150)
    plt.close(fig)
    print("\nupisano: results/m3_matrica.png, m3_matrica.md, krive_ucenja.png")
    m4(M)


def m4(M):
    """Faza M4: trening na dvije metode, test na trecoj (izostavljenoj).

    Poredi se s M3: da li dvije metode u treningu generalizuju bolje od
    svake od njih pojedinacno?
    """
    redovi, grupe = [], []
    for k, izost in enumerate(METODE):
        r = ucitaj(f"m4_bez_{izost}")
        if r is None:
            continue
        ostale = [m for m in METODE if m != izost]
        pojedinacno = [M[METODE.index(o), k] for o in ostale]
        dvije = r["test"][izost]["roc_auc"]
        poznate = [r["test"][o]["roc_auc"] for o in ostale]
        grupe.append((izost, ostale, pojedinacno, dvije, M[k, k]))
        redovi.append(f"| {izost} | {' + '.join(ostale)} | {pojedinacno[0]:.3f} | "
                      f"{pojedinacno[1]:.3f} | **{dvije:.3f}** | {M[k, k]:.3f} | "
                      f"{poznate[0]:.3f} / {poznate[1]:.3f} |")
    if not grupe:
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    sirina = 0.2
    for g, (izost, ostale, pojed, dvije, vidjena) in enumerate(grupe):
        vrijednosti = [pojed[0], pojed[1], dvije, vidjena]
        boje = ["#9bb7d4", "#5b8cc0", "#d9822b", "#5a9e5a"]
        for b, (v, c) in enumerate(zip(vrijednosti, boje)):
            x = g + (b - 1.5) * sirina
            ax.bar(x, v, sirina, color=c, edgecolor="black", lw=0.5)
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(grupe)),
                  [f"test: {g[0]}\n1 = {g[1][0]}, 2 = {g[1][1]}" for g in grupe])
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("ROC-AUC na izostavljenoj metodi")
    ax.set_title("Generalizacija: trening na jednoj ili dvije metode, test na nevidjenoj")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#9bb7d4", label="trening: samo 1 (M3)"),
                       Patch(color="#5b8cc0", label="trening: samo 2 (M3)"),
                       Patch(color="#d9822b", label="trening: 1 + 2 (M4)"),
                       Patch(color="#5a9e5a", label="metoda vidjena u treningu")],
              fontsize=8, loc="upper center", ncol=4)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "m4_generalizacija.png", dpi=150)
    plt.close(fig)

    tabela = ["| izostavljena | trening | samo 1 | samo 2 | 1 + 2 (M4) | viđena | M4 na poznatim |",
              "|---|---|---:|---:|---:|---:|---:|"] + redovi
    (RESULTS_DIR / "m4_tabela.md").write_text("\n".join(tabela) + "\n", encoding="utf-8")
    print("\n".join(tabela))
    print("upisano: results/m4_generalizacija.png, m4_tabela.md")


if __name__ == "__main__":
    main()
