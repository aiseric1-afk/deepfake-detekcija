"""Pretvara docs/IZVJESTAJ.md u docs/IZVJESTAJ.docx.

Podrzano: naslovi (#, ##, ###), pasusi, **podebljano**, *kurziv*, `kod`,
liste (- i 1.), tabele (red "Tabela: ..." prije tabele je naslov tabele),
slike ![naslov](putanja), blokovi koda, citati (>), <!-- pagebreak -->.

Pokretanje (iz foldera projekat/):  python docs/napravi_docx.py
Treba:  pip install python-docx
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DOCS = Path(__file__).resolve().parent
ULAZ = DOCS / "IZVJESTAJ.md"
IZLAZ = DOCS / "IZVJESTAJ.docx"

FONT = "Calibri"
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|⟨[^⟩]*⟩)")


def dodaj_tekst(par, tekst):
    """Dodaje tekst s **bold**, *italic*, `kod`; ⟨...⟩ se oznaci zutom bojom."""
    for dio in INLINE.split(tekst):
        if not dio:
            continue
        if dio.startswith("**"):
            par.add_run(dio[2:-2]).bold = True
        elif dio.startswith("`"):
            r = par.add_run(dio[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        elif dio.startswith("⟨"):
            r = par.add_run(dio)
            r.font.highlight_color = 7          # zuta: nedovrseno
        elif dio.startswith("*") and len(dio) > 2:
            par.add_run(dio[1:-1]).italic = True
        else:
            par.add_run(dio)


def sjencenje(par, boja="F2F2F2"):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), boja)
    par._p.get_or_add_pPr().append(shd)


def broj_stranice(sekcija):
    p = sekcija.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for tip, tekst in [("begin", None), (None, "PAGE"), ("end", None)]:
        r = p.add_run()
        if tip:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tip)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = tekst
        r._r.append(el)


def stilovi(doc):
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for ime, vel in [("Title", 24), ("Heading 1", 15), ("Heading 2", 12.5)]:
        s = doc.styles[ime]
        s.font.name = FONT
        s.font.size = Pt(vel)
        s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        rpr = s.element.get_or_add_rPr()
        rpr.get_or_add_rFonts().set(qn("w:asciiTheme"), "")
        rpr.get_or_add_rFonts().set(qn("w:hAnsiTheme"), "")
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(18)
    doc.styles["Heading 2"].paragraph_format.space_before = Pt(12)


def tabela(doc, redovi, naslov, br):
    if naslov:
        c = doc.add_paragraph()
        dodaj_tekst(c, f"**Tabela {br}.** {naslov}")
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_after = Pt(3)
    celije = [[x.strip() for x in r.strip().strip("|").split("|")] for r in redovi]
    zaglavlje, poravnanje, podaci = celije[0], celije[1], celije[2:]
    desno = [p.endswith(":") and not p.startswith(":") for p in poravnanje]
    t = doc.add_table(rows=1 + len(podaci), cols=len(zaglavlje))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for red in t.rows:
        red._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for i, red in enumerate([zaglavlje] + podaci):
        for j, tekst in enumerate(red):
            cel = t.cell(i, j)
            p = cel.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            dodaj_tekst(p, f"**{tekst}**" if i == 0 and tekst and "**" not in tekst else tekst)
            for r in p.runs:
                r.font.size = Pt(10)
            if desno[j] if j < len(desno) else False:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.keep_with_next = i < len(podaci)   # tabela ostaje na jednoj strani
            if i == 0:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:fill"), "DCE6F0")
                cel._tc.get_or_add_tcPr().append(shd)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def slika(doc, naslov, putanja, br):
    fajl = (DOCS / putanja).resolve()
    if fajl.exists():
        from PIL import Image
        with Image.open(fajl) as im:
            w, h = im.size
        if h / w > 0.75:                       # visoke slike ogranicene po visini
            doc.add_picture(str(fajl), height=Cm(13))
        else:
            doc.add_picture(str(fajl), width=Cm(16))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    else:
        p = doc.add_paragraph()
        dodaj_tekst(p, f"⟨slika nedostaje: {putanja}⟩")
    c = doc.add_paragraph()
    dodaj_tekst(c, f"**Slika {br}.** {naslov}")
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in c.runs:
        r.font.size = Pt(9.5)


def main():
    linije = ULAZ.read_text(encoding="utf-8").splitlines()
    doc = Document()
    stilovi(doc)
    sek = doc.sections[0]
    sek.left_margin = sek.right_margin = Cm(2.5)
    sek.top_margin = sek.bottom_margin = Cm(2.2)
    broj_stranice(sek)

    br_slike = br_tabele = 0
    naslovna = True                 # sve do prvog pagebreak-a je naslovna strana
    naslov_tabele = None
    i = 0
    while i < len(linije):
        l = linije[i]
        s = l.strip()

        if not s:
            i += 1
            continue

        if s == "<!-- pagebreak -->":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            naslovna = False
            i += 1
            continue

        if s.startswith("```"):
            i += 1
            blok = []
            while i < len(linije) and not linije[i].strip().startswith("```"):
                blok.append(linije[i])
                i += 1
            i += 1
            for k, kl in enumerate(blok):
                p = doc.add_paragraph()
                r = p.add_run(kl if kl else " ")
                r.font.name = "Consolas"
                r.font.size = Pt(9)
                pf = p.paragraph_format
                pf.space_after = Pt(0)
                pf.line_spacing = 1.0
                pf.left_indent = Cm(0.3)
                pf.keep_with_next = k < len(blok) - 1
                sjencenje(p)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue

        if s.startswith("# "):
            if naslovna:
                for _ in range(6):
                    doc.add_paragraph()
            p = doc.add_paragraph(s[2:], style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if naslovna:
                doc.add_paragraph()
            i += 1
            continue
        if s.startswith("## "):
            doc.add_heading(s[3:], level=1)
            i += 1
            continue
        if s.startswith("### "):
            doc.add_heading(s[4:], level=2)
            i += 1
            continue

        m = re.match(r"!\[(.*)\]\((.+)\)$", s)
        if m:
            br_slike += 1
            slika(doc, m.group(1), m.group(2), br_slike)
            i += 1
            continue

        if s.startswith("Tabela: "):
            naslov_tabele = s[len("Tabela: "):]
            i += 1
            continue

        if s.startswith("|"):
            redovi = []
            while i < len(linije) and linije[i].strip().startswith("|"):
                redovi.append(linije[i])
                i += 1
            br_tabele += 1 if naslov_tabele else 0
            tabela(doc, redovi, naslov_tabele, br_tabele)
            naslov_tabele = None
            continue

        if s.startswith("> "):
            tekst = []
            while i < len(linije) and linije[i].strip().startswith(">"):
                tekst.append(linije[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            dodaj_tekst(p, " ".join(tekst))
            p.paragraph_format.left_indent = Cm(0.8)
            for r in p.runs:
                r.italic = True
            continue

        lista = re.match(r"(- |\d+\. )(.*)", s)
        if lista:
            stil = "List Bullet" if lista.group(1) == "- " else "List Number"
            tekst = [lista.group(2)]
            i += 1
            while i < len(linije) and linije[i].startswith("  ") and linije[i].strip():
                tekst.append(linije[i].strip())
                i += 1
            p = doc.add_paragraph(style=stil)
            dodaj_tekst(p, " ".join(tekst))
            p.paragraph_format.space_after = Pt(3)
            continue

        # obican pasus: spoji uzastopne linije
        tekst = [s]
        i += 1
        while i < len(linije):
            n = linije[i].strip()
            if (not n or n.startswith(("#", "|", "```", "![", "> ", "- ", "<!--", "Tabela: "))
                    or re.match(r"\d+\. ", n)):
                break
            tekst.append(n)
            i += 1
        p = doc.add_paragraph()
        dodaj_tekst(p, " ".join(tekst))
        if naslovna:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    doc.save(IZLAZ)
    nedovrseno = sum("⟨" in l for l in linije)
    print(f"upisano: {IZLAZ}  (slika {br_slike}, tabela {br_tabele}, nedovrsenih mjesta {nedovrseno})")


if __name__ == "__main__":
    sys.exit(main())
