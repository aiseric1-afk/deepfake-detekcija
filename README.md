# Detekcija deepfake lica i generalizacija na nepoznate metode lažiranja

Detektor stvarnih i lažnih slika lica zasnovan na dubokom učenju, s posebnim fokusom na
pitanje koje je ključno u praksi: **prepoznaje li detektor i metode lažiranja koje tokom
treninga nije vidio?**

Projekat iz predmeta *Metode i primjena vještačke inteligencije*, ETF Sarajevo, 2026/2027.

## Sadržaj

- [Problem](#problem)
- [Istraživačka pitanja](#istraživačka-pitanja)
- [Podaci](#podaci)
- [Metodologija](#metodologija)
- [Plan](#plan)
- [Instalacija](#instalacija)
- [Upotreba](#upotreba)
- [Struktura projekta](#struktura-projekta)
- [Rezultati](#rezultati)
- [Tim](#tim)
- [Licenca](#licenca)

## Problem

Zamjene lica i lica generisana difuzionim modelima koriste se za lažne profile, prevare i
krađu identiteta. Nove metode lažiranja nastaju brže od detektora — zato mjerimo ne samo
tačnost na poznatim metodama, nego i **generalizaciju na nepoznate**.

## Istraživačka pitanja

1. Koliko dobro detektor razlikuje stvarna od lažnih lica kada su u testu iste metode
   lažiranja kao u treningu?
2. Koliko tačnosti detektor gubi na metodama lažiranja koje nije vidio tokom treninga?
3. Da li trening na više metoda lažiranja smanjuje taj gubitak?
4. Na koje dijelove slike detektor obraća pažnju — na lice ili na pozadinu i artefakte
   formata?

## Podaci

[DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) — 120.000 slika:

| Dio | Slika | Sadržaj |
|---|---:|---|
| `wiki` | 30.000 | stvarna lica (IMDB-WIKI) |
| `insight` | 30.000 | zamjena lica (InsightFace) |
| `inpainting` | 30.000 | Stable Diffusion Inpainting |
| `text2img` | 30.000 | Stable Diffusion 1.5 |

Podaci se **ne čuvaju u repozitoriju**. Putanja se zadaje varijablom okruženja `MPVI_DATA`.

Dva rizika koja moramo kontrolisati:

- **Curenje podataka** — `insight` i `inpainting` slike nastale su prepravljanjem stvarnih
  slika, pa podjelu radimo po izvornoj slici, ne nasumično.
- **Prečica preko formata** — ako se stvarne i lažne slike razlikuju po veličini ili
  kompresiji, model može naučiti tu razliku umjesto lažiranja; slike ujednačavamo prije
  treninga.

## Metodologija

| | |
|---|---|
| Bazni model | mala konvolucijska mreža, trenirana od nule |
| Glavni modeli | transfer learning — ResNet-18 i EfficientNet-B0 (ImageNet) |
| Glavna metrika | ROC-AUC (ne zavisi od praga odluke); uz nju F1 i tačnost |
| Glavni eksperiment | trening na jednoj metodi lažiranja, test na sve tri → matrica 3 × 3 |
| Objašnjivost | Grad-CAM |
| Otpornost | JPEG kompresija i smanjivanje slike |

## Plan

| Sedmica | Faza | Rezultat |
|:---:|---|---|
| 3 | M0 — definicija problema, podaci, plan | prijava, projektna knjiga, repozitorij |
| 4 | M1 — analiza i priprema podataka | statistike, podjela bez curenja |
| 5 | M2 — bazni model i transfer learning | prvi rezultati, ROC kriva |
| 6 | M3 — unakrsna generalizacija | matrica 3 × 3 |
| 7 | M4 — poboljšanje generalizacije | poređenje jedne i dvije metode u treningu |
| 8 | M5 — objašnjivost i otpornost | Grad-CAM, test kompresije |
| 9 | M6 — demo aplikacija | radni demo |
| 10 | M7 — rezerva / dodatni test | — |
| 11 | M8 — izvještaj i prezentacija | izvještaj |

## Instalacija

```bash
git clone <url-repozitorija>
cd <repozitorij>
pip install -r requirements.txt
```

Potreban je Python 3.10+ i PyTorch. Grafička kartica je preporučena, ali nije obavezna.

## Upotreba

```bash
# gdje su podaci i gdje se cuvaju tezine modela
export MPVI_DATA=/putanja/do/podataka
export MPVI_CKPT=/putanja/do/tezina

# 1. preuzeti cetiri zipa s Hugging Facea u $MPVI_DATA/deepfakeface/
#    (wiki.zip, insight.zip, inpainting.zip, text2img.zip — ukupno 5,06 GB)

# 2. analiza podataka
python -m src.analiza_m1

# 3. priprema: ujednacavanje slika, podjela bez curenja, indeks
python -m src.priprema
python -m src.pakovanje          # sve slike u jedan fajl — bitno na HDD-u

# 4. bazni model i transfer learning
python -m src.eksperiment --ime m2_mali_cnn --model mali_cnn --velicina 128 --epohe 8 --n-po-klasi 21000 --amp
python -m src.eksperiment --ime m2_resnet18 --model resnet18 --epohe 5 --n-po-klasi 21000 --amp

# 5. trening na jednoj metodi, test na sve tri (matrica 3x3)
python -m src.eksperiment --ime m3_insight    --trening insight    --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m3_inpainting --trening inpainting --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m3_text2img   --trening text2img   --epohe 6 --n-po-klasi 16301
python -m src.matrica

# 6. finalni modeli (trening na sve tri metode)
python -m src.eksperiment --ime final_resnet18 --model resnet18 --epohe 8 --n-po-klasi 21000
python -m src.eksperiment --ime final_efficientnet_b0 --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24

# 7. trening na dvije metode, test na trecoj
python -m src.eksperiment --ime m4_bez_insight    --trening inpainting text2img --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m4_bez_inpainting --trening insight text2img    --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m4_bez_text2img   --trening insight inpainting  --epohe 6 --n-po-klasi 16301
python -m src.matrica          # dopuni grafove za M4

# 8. analize finalnih modela
python -m src.evaluacija       # ROC krive, matrice konfuzije, Grad-CAM
python -m src.gradcam_m3       # gledaju li detektori izmijenjeni dio slike
python -m src.otpornost        # JPEG kompresija i smanjivanje

# 9. trening uz nasumicnu JPEG kompresiju i smanjivanje
python -m src.eksperiment --ime m7_efficientnet_b0_obrada --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24 --obrada
python -m src.otpornost        # poredi sva tri modela

# 10. demo aplikacija (otvoriti adresu koju ispise, obicno http://127.0.0.1:7860)
python -m app.demo
```

Na karticama s tenzorskim jezgrima (npr. T4 na Colabu) dodati `--amp`. Na GTX 16xx
karticama mješovita preciznost je **sporija** — tamo `--amp` izostaviti.

## Struktura projekta

```
README.md
requirements.txt
app/
  demo.py          Gradio aplikacija
  primjeri/        slike iz test skupa za demo
src/
  config.py        putanje, uredjaj, sjeme
  analiza_m1.py    analiza skupa: format, crno-bijele, perceptualni hes
  priprema.py      ujednacavanje, podjela po osobi, uklanjanje curenja
  pakovanje.py     sve slike u jedan fajl
  podaci.py        Dataset, transformacije, DataLoader
  model.py         mali CNN, ResNet-18, EfficientNet-B0
  petlja.py        trening i evaluacija
  metrike.py       ROC-AUC, F1, tacnost, matrica konfuzije
  eksperiment.py   jedan eksperiment od pocetka do kraja
  matrica.py       matrica generalizacije, krive ucenja, M4
  evaluacija.py    ROC, konfuzija, Grad-CAM finalnih modela
  gradcam.py       Grad-CAM
  gradcam_m3.py    paznja detektora na izmijenjenom dijelu slike
  otpornost.py     JPEG i smanjivanje
results/           grafovi, tabele i metrike (+ logovi/)
```

## Rezultati

### Priprema podataka — tri skrivene prečice

Prije bilo kakvog treniranja provjerili smo po čemu se stvarne i lažne slike razlikuju osim
samog lažiranja. Našli smo tri prečice koje bi model mogao naučiti umjesto lažiranja:

| Problem | Šta smo uradili |
|---|---|
| Lažne slike su sve 512 × 512, stvarne nisu (94 % nekvadratnih) | stvarne razvučene istim putem kao insight i inpainting, sve smanjene na 256 × 256 |
| Inpainting slike su razvučene, bez čuvanja proporcija | isti postupak primijenjen na stvarne |
| 75 % insight slika (22.445 od 30.000) koristi stvarnu fotografiju **druge** osobe iz skupa kao pozadinu (perceptualni heš; kontrola text2img: 0 %) | podjela 70/15/15 po osobi; izbačeno 10.399 insight slika čija je pozadina u drugom skupu |

Hipoteza da su crno-bijele slike prečica je provjerena i **odbačena** — ima ih podjednako u
svim dijelovima (13,6–16,6 %).

![Primjeri stvarnih i lažnih slika](results/m1_primjeri.png)

Podjela poslije uklanjanja curenja (`results/m1_priprema.json`):

| Skup | wiki | insight | inpainting | text2img |
|---|---:|---:|---:|---:|
| trening | 21.000 | 16.301 | 21.000 | 21.000 |
| validacija | 4.500 | 1.634 | 4.500 | 4.500 |
| test | 4.500 | 1.666 | 4.500 | 4.500 |

### Bazni model naspram transfer learninga

| Model | insight | inpainting | text2img |
|---|---:|---:|---:|
| mali CNN, od nule, 128 × 128 | 0,493 | 0,536 | 0,813 |
| ResNet-18, ImageNet, 224 × 224 | **0,948** | **0,980** | **0,997** |

ROC-AUC na testu, trening na sve tri metode. Mala mreža od nule ne razlikuje zamjenu lica i
inpainting: gubitak je stajao na 0,687, a nasumično pogađanje daje ln 2 ≈ 0,693. ResNet-18 s istim podacima
prepoznaje sve tri metode — prethodno znanje iz ImageNeta je presudno.

Zašto je ROC-AUC glavna metrika vidi se već ovdje: u trećoj epohi ResNet-18 AUC na validaciji
je pao samo sa 0,940 na 0,926, a tačnost sa 0,867 na 0,694 — model je i dalje dobro rangirao slike,
samo mu je prag odluke bio pomjeren.

### Glavni nalaz — detektor ne generalizuje

![Matrica unakrsne generalizacije](results/m3_matrica.png)

| trenirano \ testirano | insight | inpainting | text2img |
|---|---:|---:|---:|
| insight | **0,966** | 0,511 | 0,348 |
| inpainting | 0,651 | **0,996** | 0,989 |
| text2img | 0,485 | 0,715 | **1,000** |

ResNet-18, svaki model treniran samo na jednoj metodi (16.301 stvarnih + 16.301 lažnih).
Na metodi koju je vidio detektor je skoro savršen, a na nepoznatoj uglavnom jako pada (0,35–0,72). Detektor zamjene lica na generisanim slikama ima AUC 0,348 — **ispod
nasumičnog**: sistematski ih ocjenjuje kao stvarnije od stvarnih fotografija. Prenos radi
samo unutar iste porodice generatora (inpainting → text2img, oba Stable Diffusion).

### Dvije metode u treningu nisu bolje od najbolje jedne

| Izostavljena metoda | Samo prva | Samo druga | Obje u treningu |
|---|---:|---:|---:|
| insight | 0,651 | 0,485 | **0,606** |
| inpainting | 0,511 | 0,715 | **0,643** |
| text2img | 0,348 | 0,989 | **0,948** |

ROC-AUC na metodi koju model nije vidio. Rezultat s dvije metode je uvijek između dva
pojedinačna — miješanje štiti od najgoreg slučaja, ali ne rješava generalizaciju.

![Generalizacija na izostavljenu metodu](results/m4_generalizacija.png)

### Finalni model — EfficientNet-B0

| Model | Parametara | insight | inpainting | text2img |
|---|---:|---:|---:|---:|
| ResNet-18 | 11,2 M | 0,957 | 0,990 | 0,999 |
| **EfficientNet-B0** | 4,0 M | **0,982** | **0,998** | **0,999** |

ROC-AUC na testu, trening na sve tri metode (21.000 stvarnih + 21.000 lažnih).
EfficientNet-B0 je bolji na sve tri metode, a ima skoro tri puta manje parametara.

Na pragu 0,5 EfficientNet-B0 označi 3,0 % stvarnih slika kao lažne i propusti 14,8 % zamjena
lica — zamjena lica mijenja samo mali dio slike, pa je najteža.

![ROC krive](results/eval_roc.png)

### Na šta detektor gleda — Grad-CAM

Za insight i inpainting znamo izvornu fotografiju, pa razlika lažne i izvorne pokazuje tačno
koji je dio slike izmijenjen. Omjer = udio Grad-CAM pažnje u tom dijelu / udio njegove
površine (1 = gleda svuda podjednako).

| Detektor | Test | Omjer |
|---|---|---:|
| ResNet-18, samo insight | insight | 2,71 |
| ResNet-18, samo inpainting | inpainting | 1,84 |
| EfficientNet-B0, sve tri | insight / inpainting | **5,44 / 2,89** |

![Grad-CAM](results/m5_gradcam_m3.png)

### Otpornost — kompresija briše tragove

| Obrada test slika | insight | inpainting | text2img |
|---|---:|---:|---:|
| bez obrade | 0,982 | 0,998 | 0,999 |
| JPEG 75 | 0,793 | 0,894 | 0,955 |
| pola veličine + JPEG 50 | 0,639 | 0,718 | 0,716 |

EfficientNet-B0, bez ponovnog treniranja. Sve obrade i ResNet-18: `results/otpornost.md`.

### Trening uz obradu slike (M7)

Isti finalni model (EfficientNet-B0, 6 epoha), ali u treningu je dio slika nasumično
smanjen (vjerovatnoća 0,3, faktor 0,5–1,0) i ponovo kompresovan (vjerovatnoća 0,5, JPEG
kvalitet 30–95). Test slike su iste kao u testu otpornosti.

| Obrada test slika | bez obrade u treningu | **s obradom u treningu (M7)** |
|---|---|---|
| bez obrade | 0,982 / 0,998 / 0,999 | **0,962 / 0,991 / 0,999** |
| JPEG 75 | 0,793 / 0,894 / 0,955 | **0,928 / 0,975 / 0,998** |
| JPEG 50 | 0,696 / 0,777 / 0,825 | **0,901 / 0,942 / 0,996** |
| pola veličine + JPEG 50 | 0,639 / 0,718 / 0,716 | **0,827 / 0,893 / 0,989** |

ROC-AUC insight / inpainting / text2img.

![Otpornost](results/otpornost.png)

### Demo

![Demo aplikacija](results/demo.png)

`python -m app.demo` — ocjena stvarno / lažno, Grad-CAM mapa i upozorenje da ocjena za
nepoznate generatore nije pouzdana.

## Tim

Tim **Taedium**.

| Član | Odgovornost |
|---|---|
| Abdullah Išerić | Podaci |
| Nedim Kalajdžija | Modeli |
| Benjamin Hadžihasanović | Generalizacija i otpornost |
| Tarik Čaluk | Objašnjivost i prezentacija |

## Licenca

Kod: MIT. Skup podataka DeepFakeFace ima vlastitu licencu — vidi stranicu skupa.
