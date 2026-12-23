# Detekcija deepfake lica i generalizacija na nepoznate metode lažiranja

Napravili smo detektor stvarnih i lažnih slika lica zasnovan na dubokom učenju. Najviše nas je
zanimalo **prepoznaje li detektor i metode lažiranja koje u treningu nije vidio**.

Projekat je podijeljen na korake koji se nadovezuju jedan na drugi: rezultat jednog koraka često
otvara pitanje za sljedeći. Detaljan opis je u izvještaju ([docs/IZVJESTAJ.pdf](docs/IZVJESTAJ.pdf)).

Projekat iz predmeta *Metode i primjena vještačke inteligencije*, ETF Sarajevo, 2026/2027.

## Sadržaj

- [Problem](#problem)
- [Istraživačka pitanja](#istraživačka-pitanja)
- [Pipeline: od problema do rješenja](#pipeline-od-problema-do-rješenja)
- [Podaci](#podaci)
- [Metodologija](#metodologija)
- [Plan](#plan)
- [Instalacija](#instalacija)
- [Upotreba](#upotreba)
- [Struktura projekta](#struktura-projekta)
- [Rezultati po koracima](#rezultati-po-koracima)
- [Zaključak i budući koraci](#zaključak-i-budući-koraci)
- [Etička pitanja](#etička-pitanja)
- [Literatura](#literatura)
- [Tim](#tim)
- [Licenca](#licenca)

## Problem

Zamjene lica i lica generisana difuzionim modelima koriste se za prevare i širenje dezinformacija, a
ljudi ih teško prepoznaju [4]. Stalno se pojavljuju i novi načini lažiranja, a većina
detektora je na njima znatno slabija [3]. Zato ne mjerimo samo
koliko je detektor dobar na poznatim metodama, nego i **koliko generalizuje na nepoznate**.

## Istraživačka pitanja

- **P1.** Koliko dobro detektor razlikuje stvarna i lažna lica kada su lažna napravljena istim
  metodama kao u treningu?
- **P2.** Koliko su rezultati slabiji na metodama koje detektor nije vidio u treningu?
- **P3.** Da li pomaže ako se detektor trenira na više metoda lažiranja?
- **P4.** Gleda li detektor dio slike koji je zaista izmijenjen ili nešto drugo, npr. pozadinu?
- **P5.** Prepoznaje li detektor lica iz potpuno druge vrste generatora (GAN) i može li se to
  poboljšati?
- **P6.** Koliko na detektor utiču kompresija i smanjivanje slike?

## Pipeline: od problema do rješenja

![Pipeline projekta](results/pipeline.png)

Narandžasto: našli smo problem. Plavo: rješenje. Tamnosivo: pokušaj koji nije pomogao.

README, slike i kod koriste oznake faza M1–M9, a izvještaj oznake eksperimenata E1–E9: E1 je M2,
E2 i E4 su M4, E3 je M3, E5 i E6 su M5, a E7, E8 i E9 su M7, M8 i M9.

| Korak | Problem / pitanje | Test | Nalaz | Šta smo uradili |
|---|---|---|---|---|
| 1. Podaci (M1) | ima li skup prečice? | analiza formata, perceptualni heš pozadina | tri prečice: format, razvlačenje, dijeljene pozadine | ujednačene slike, podjela po osobi, izbačene insight slike s pozadinom iz drugog skupa |
| 2. Model (M2) | mreža od nule ili pretrenirana? | mali CNN prema ResNet-18 | 0,49–0,81 prema 0,95–1,00 | dalje samo transfer learning |
| 3. Generalizacija (M3) | radi li na metodi koju nije vidio? | trening na jednoj metodi, test na sve tri | 0,35–0,72 → **problem 1** | traže se rješenja (koraci 4 i 8) |
| 4. Više metoda (M4) | pomaže li druga metoda u treningu? | trening na dvije, test na trećoj | 0,606 / 0,643 / 0,948, nije bolje od najbolje jedne | finalni model EfficientNet-B0 |
| 5. Objašnjenje i otpornost (M5) | gleda li lice; preživi li obradu? | Grad-CAM; JPEG i smanjivanje | gleda izmijenjeni dio; uz obradu 0,64–0,72 → **problem 2** | rješenje u koraku 6 |
| 6. Obrada u treningu (M7) | rješenje za problem 2 | isti test otpornosti | 0,64–0,72 → 0,83–0,99 | **problem 2 riješen** za obrade iz treninga |
| 7. GAN lica (M8) | problem 1 na novoj porodici | 11 modela na 10.000 GAN i 10.000 stvarnih lica, bez ponovnog treniranja | 0,49–0,62 | rješenja u koraku 8 |
| 8. Rješenje (M9) | rješenje za problem 1 | (a) GAN u treningu; (b) CLIP osobine + linearni klasifikator | (a) GAN se nauči (0,9996), a izostavljena metoda ostaje 0,619 / 0,680 / 0,947; (b) CLIP: 0,872 / 0,940 / 0,900, GAN lica 0,722, poznate metode nešto niže | **problem 1 djelimično riješen** CLIP osobinama; GAN u treningu pomaže samo na GAN-u |
| 9. Demo (M6) | – | – | – | aplikacija za jednu sliku |

Cijeli lanac se pokreće i pregleda jednom komandom:

```bash
python -m src.pipeline              # svaki korak: problem, nalaz iz results/, sta dalje
python -m src.pipeline --korak 7    # pokrene jedan korak
python -m src.pipeline --sve        # pokrene sve korake redom
python -m src.pipeline --komande    # samo ispise komande
python -m src.pipeline --dijagram   # nacrta results/pipeline.png i m9_poredjenje.png
```

## Podaci

Skup [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) [9] ima 120.000 slika:

| Dio | Slika | Sadržaj |
|---|---:|---|
| `wiki` | 30.000 | stvarna lica (IMDB-WIKI [7]) |
| `insight` | 30.000 | zamjena lica (InsightFace) |
| `inpainting` | 30.000 | Stable Diffusion Inpainting |
| `text2img` | 30.000 | Stable Diffusion 1.5 |

Za test na novoj porodici (M8) i prvo rješenje (M9) koristimo i dio skupa **140k Real and Fake
Faces** ([Hugging Face](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces),
izvorno Kaggle `xhlulu/140k-real-and-fake-faces`) [11]: stvarna lica iz FFHQ i lica generisana
StyleGAN-om [2], sve 256 × 256 JPEG. Uzimamo samo test i validacijski dio (40.000 slika, 1,15 GB):

| Dio | trening | validacija | test | Sadržaj |
|---|---:|---:|---:|---|
| `ffhq` | 8.000 | 2.000 | 10.000 | stvarna lica (FFHQ, fotografije s Flickra) |
| `stylegan` | 8.000 | 2.000 | 10.000 | lica generisana StyleGAN-om |

Obje klase imaju iste JPEG tabele i isto poduzorkovanje boja, a nijedna slika se ne ponavlja
između dijelova (`results/m8_priprema.json`), pa po formatu nismo našli prečicu.

Podaci se **ne čuvaju u repozitoriju**. Putanja se zadaje varijablom okruženja `MPVI_DATA`.

Na dva rizika smo posebno pazili:

- **Curenje podataka:** `insight` i `inpainting` slike nastale su prepravljanjem stvarnih
  slika, pa podjelu radimo po izvornoj slici, ne nasumično.
- **Prečica preko formata:** ako se stvarne i lažne slike razlikuju po veličini ili
  kompresiji, model može naučiti tu razliku umjesto lažiranja; slike ujednačavamo prije
  treninga.

Priprema nije uklonila baš sve razlike: text2img slike nisu razvučene, a insight i inpainting slike su
prošle jednu JPEG kompresiju više od stvarnih (izvještaj, poglavlje 3.3).

## Metodologija

| | |
|---|---|
| Bazni model | mala konvolucijska mreža, trenirana od nule |
| Glavni modeli | transfer learning: ResNet-18 [1] i EfficientNet-B0 [10] (ImageNet) |
| Glavna metrika | ROC-AUC (ne zavisi od praga odluke); uz nju F1 i tačnost |
| Glavni eksperiment | trening na jednoj metodi lažiranja, test na sve tri → matrica 3 × 3 |
| Objašnjivost | Grad-CAM [8] |
| Otpornost | JPEG kompresija i smanjivanje slike |
| Nova porodica | test svih modela na GAN licima (StyleGAN), bez ponovnog treniranja |
| Rješenja za generalizaciju | GAN porodica u treningu; CLIP osobine [6] + linearni klasifikator, po uzoru na Ojha i sar. [5] |

## Plan

| Sedmica | Faza | Rezultat |
|:---:|---|---|
| 3 | M0: definicija problema, podaci, plan | prijava, projektna knjiga, repozitorij |
| 4 | M1: analiza i priprema podataka | statistike, podjela po osobi |
| 5 | M2: bazni model i transfer learning | prvi rezultati, ROC kriva |
| 6 | M3: unakrsna generalizacija | matrica 3 × 3 |
| 7 | M4: poboljšanje generalizacije | poređenje jedne i dvije metode u treningu |
| 8 | M5: objašnjivost i otpornost | Grad-CAM, test kompresije |
| 9 | M6: demo aplikacija | radni demo |
| 10 | M7: trening uz obradu slike | rješenje za otpornost |
| 11 | izvještaj i prezentacija | izvještaj, verzija v1.0 |
| 12 | M8: nova porodica (GAN) | test svih modela na GAN licima |
| 12 | M9: rješenje za generalizaciju | GAN u treningu, CLIP osobine, verzija v1.1 |

## Instalacija

```bash
git clone https://github.com/aiseric1-afk/deepfake-detekcija.git
cd deepfake-detekcija
pip install -r requirements.txt
```

Potreban je Python 3.10+ i PyTorch. Grafička kartica je preporučena, ali nije obavezna.

## Upotreba

```bash
# gdje su podaci i gdje se cuvaju tezine modela
export MPVI_DATA=/putanja/do/podataka
export MPVI_CKPT=/putanja/do/tezina

# 1. preuzeti cetiri zipa s Hugging Facea u $MPVI_DATA/deepfakeface/
#    (wiki.zip, insight.zip, inpainting.zip, text2img.zip, ukupno 5,06 GB)

# 2. analiza podataka
python -m src.analiza_m1

# 3. priprema: ujednacavanje slika, podjela bez curenja, indeks
python -m src.priprema
python -m src.pakovanje          # sve slike u jedan fajl, bitno na HDD-u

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
#    M3 i M4 sa sjemenima 43 i 44: iste komande uz --seed 43 / --seed 44 i novo --ime
#    (na Colabu: notebooks/colab_sjemena.ipynb)

# 8. analize finalnih modela
python -m src.evaluacija       # ROC krive, matrice konfuzije, Grad-CAM
python -m src.gradcam_m3       # gledaju li detektori izmijenjeni dio slike
python -m src.otpornost        # JPEG kompresija i smanjivanje

# 9. trening uz nasumicnu JPEG kompresiju i smanjivanje
python -m src.eksperiment --ime m7_efficientnet_b0_obrada --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24 --obrada
python -m src.otpornost        # poredi sva tri modela

# 10. demo aplikacija (otvoriti adresu koju ispise, obicno http://127.0.0.1:7860)
python -m app.demo

# 11. izvjestaj u Wordu iz docs/IZVJESTAJ.md (treba python-docx)
python docs/napravi_docx.py

# 12. nova porodica: GAN lica
#     test i validation dio skupa 140k Real and Fake Faces (4 parquet fajla, 1,15 GB)
#     preuzeti u $MPVI_DATA/gan140k/raw/
python -m src.gan_priprema       # provjera formata, podjela, paket
python -m src.gan_test           # svi modeli na GAN licima (M8)

# 13. rjesenje za generalizaciju (a): GAN porodica u treningu
python -m src.eksperiment --ime m9_bez_insight_gan    --trening inpainting text2img --epohe 6 --n-po-klasi 16301 --gan
python -m src.eksperiment --ime m9_bez_inpainting_gan --trening insight text2img    --epohe 6 --n-po-klasi 16301 --gan
python -m src.eksperiment --ime m9_bez_text2img_gan   --trening insight inpainting  --epohe 6 --n-po-klasi 16301 --gan
python -m src.eksperiment --ime m9_efficientnet_b0_gan --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24 --gan
python -m src.gradcam_gan        # Grad-CAM na GAN licima, prije i poslije

# 14. rjesenje za generalizaciju (b): CLIP osobine + linearni klasifikator
#     tezine openai/clip-vit-large-patch14 (config.json, model.safetensors)
#     u $MPVI_CKPT/clip-vit-large-patch14/
python -m src.clip_sonda

# 15. cijeli lanac: pregled svih koraka i dijagrami
python -m src.pipeline              # svaki korak: problem, nalaz, sta dalje
python -m src.pipeline --dijagram   # results/pipeline.png i m9_poredjenje.png
```

Na karticama s tenzorskim jezgrima (npr. T4 na Colabu) dodati `--amp`. Na GTX 16xx
karticama mješovita preciznost je **sporija**, pa tamo `--amp` izostaviti.

## Struktura projekta

```
README.md
LICENSE
requirements.txt
app/
  demo.py          Gradio aplikacija
  primjeri/        slike iz test skupa za demo
docs/
  IZVJESTAJ.md     izvjestaj (izvor), IZVJESTAJ.pdf
  napravi_docx.py  izvjestaj u Wordu
notebooks/
  colab_sjemena.ipynb  M3 i M4 ponovljeni sa sjemenima 43 i 44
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
  gan_priprema.py  GAN skup: provjera formata, podjela, paket
  gan_test.py      svi modeli na GAN licima (M8)
  gradcam_gan.py   Grad-CAM na GAN licima
  clip_sonda.py    CLIP osobine + linearni klasifikator (M9)
  pipeline.py      cijeli projekat kao lanac koraka; dijagrami
results/           grafovi, tabele i metrike (+ logovi/)
```

## Rezultati po koracima

Svaki korak: problem, test, nalaz i šta smo uradili. Brojevi su ROC-AUC na testu, osim ako nije drugačije navedeno.

### Korak 1: podaci i tri prečice (M1)

**Problem:** Ima li skup razlike između stvarnih i lažnih slika koje nisu samo lažiranje? **Test:** format i veličina slika, crno-bijele slike, perceptualni heš pozadina.

Prije bilo kakvog treniranja provjerili smo po čemu se stvarne i lažne slike razlikuju osim
samog lažiranja. Našli smo tri prečice koje bi model mogao naučiti umjesto lažiranja:

| Problem | Šta smo uradili |
|---|---|
| Lažne slike su sve 512 × 512, stvarne nisu (94% nekvadratnih) | stvarne razvučene istim putem kao insight i inpainting, sve smanjene na 256 × 256 |
| Inpainting slike su razvučene, bez čuvanja proporcija | isti postupak primijenjen na stvarne |
| 75% insight slika (22.445 od 30.000) koristi stvarnu fotografiju **druge** osobe iz skupa kao pozadinu (perceptualni heš; kontrola text2img: 0%) | podjela 70/15/15 po osobi; izbačeno 10.399 insight slika čija je pozadina u drugom skupu |

Hipoteza da su crno-bijele slike prečica je provjerena i **odbačena**, jer ih ima podjednako u
svim dijelovima (13,6–16,6%).

![Primjeri stvarnih i lažnih slika](results/m1_primjeri.png)

Broj slika nakon pripreme (`results/m1_priprema.json`):

| Skup | wiki | insight | inpainting | text2img |
|---|---:|---:|---:|---:|
| trening | 21.000 | 16.301 | 21.000 | 21.000 |
| validacija | 4.500 | 1.634 | 4.500 | 4.500 |
| test | 4.500 | 1.666 | 4.500 | 4.500 |

### Korak 2: mreža od nule ili pretrenirana (M2)

**Problem:** Može li mala mreža naučiti razliku od nule, ili treba prethodno znanje? **Test:** mala mreža od nule i ResNet-18 s ImageNet težinama, isti podaci.

| Model | insight | inpainting | text2img |
|---|---:|---:|---:|
| mali CNN, od nule, 128 × 128 | 0,493 | 0,536 | 0,813 |
| ResNet-18, ImageNet, 224 × 224 | **0,948** | **0,980** | **0,997** |

ROC-AUC na testu, trening na sve tri metode. Mala mreža od nule ne razlikuje zamjenu lica i
inpainting: gubitak je stajao na 0,687, a nasumično pogađanje daje ln 2 ≈ 0,693. ResNet-18 s istim podacima
prepoznaje sve tri metode, pa smo dalje koristili samo mreže prethodno trenirane na ImageNetu.

**Zašto ResNet-18 i EfficientNet-B0?** Pitanje projekta je generalizacija, a ne arhitektura, pa smo
uzeli dvije poznate mreže s ImageNet težinama koje se cijele mogu dotrenirati na kartici s 4 GB:
ResNet-18 kao standardnu polaznu mrežu, koja se brzo trenira (njome su rađeni koraci 3 i 4), i
EfficientNet-B0 kao noviju mrežu, građenu drugačije i sa skoro tri puta manje parametara. Druge
mreže (VGG, DenseNet, ViT) nismo testirali.

Zašto je ROC-AUC glavna metrika vidi se već ovdje: u trećoj epohi ResNet-18 AUC na validaciji
je pao samo sa 0,940 na 0,926, a tačnost sa 0,867 na 0,694. Model je i dalje dobro rangirao slike,
samo mu je prag odluke bio pomjeren.

### Korak 3: generalizacija na nepoznate metode (M3)

**Problem:** Radi li detektor na metodi lažiranja koju nije vidio? **Test:** tri ResNet-18 modela, svaki treniran na jednoj metodi, test na sve tri.

![Matrica unakrsne generalizacije](results/m3_matrica.png)

| trenirano \ testirano | insight | inpainting | text2img |
|---|---:|---:|---:|
| insight | **0,966** | 0,511 | 0,348 |
| inpainting | 0,651 | **0,996** | 0,989 |
| text2img | 0,485 | 0,715 | **1,000** |

ResNet-18, svaki model treniran samo na jednoj metodi (16.301 stvarnih + 16.301 lažnih).
Na metodi koju je vidio detektor je skoro savršen, a na nepoznatoj uglavnom jako pada (0,35–0,72). Detektor zamjene lica na generisanim slikama ima AUC 0,348, **ispod
nasumičnog**: sistematski ih ocjenjuje kao stvarnije od stvarnih fotografija. Prenos radi
samo unutar iste porodice generatora, i to u jednom smjeru (inpainting → text2img 0,989, obrnuto 0,715; oba Stable Diffusion).

### Korak 4: više metoda u treningu (M4) i finalni model

**Problem:** Pomaže li ako detektor u treningu vidi dvije metode? **Test:** trening na dvije metode, test na trećoj; isti broj slika kao u koraku 3.

| Izostavljena metoda | Samo prva | Samo druga | Obje u treningu |
|---|---:|---:|---:|
| insight | 0,651 | 0,485 | **0,606** |
| inpainting | 0,511 | 0,715 | **0,643** |
| text2img | 0,348 | 0,989 | **0,948** |

ROC-AUC na metodi koju model nije vidio. Rezultat s dvije metode je uvijek između dva
pojedinačna. Miješanje štiti od najgoreg slučaja, ali ne rješava generalizaciju.

![Generalizacija na izostavljenu metodu](results/m4_generalizacija.png)

**Ponavljanje s tri sjemena.** M3 i M4 su trenirani još dva puta, sa sjemenima 43 i 44 (ista podjela i
postavke). Prosjek, u zagradi najmanji i najveći AUC; podebljano su metode iz treninga:

| | trening | insight | inpainting | text2img |
|---|---|---:|---:|---:|
| M3 | insight | **0,966 (0,964–0,967)** | 0,514 (0,510–0,522) | 0,359 (0,348–0,376) |
| M3 | inpainting | 0,656 (0,651–0,658) | **0,996 (0,996–0,996)** | 0,988 (0,988–0,989) |
| M3 | text2img | 0,491 (0,483–0,504) | 0,719 (0,713–0,731) | **1,000 (1,000–1,000)** |
| M4 | inpainting + text2img | 0,611 (0,603–0,624) | **0,993 (0,993–0,994)** | **0,999 (0,999–0,999)** |
| M4 | insight + text2img | **0,955 (0,954–0,955)** | 0,641 (0,631–0,650) | **0,998 (0,998–0,999)** |
| M4 | insight + inpainting | **0,951 (0,950–0,953)** | **0,984 (0,982–0,987)** | 0,961 (0,948–0,968) |

Zaključci su isti sa sva tri sjemena: detektor zamjene lica generisana lica uvijek ocjenjuje kao
stvarnija od stvarnih (0,348–0,376), a dvije metode nikad nisu bolje od najbolje jedne. Detalji:
`results/sjemena.md`.

#### Finalni model: EfficientNet-B0

| Model | Parametara | insight | inpainting | text2img |
|---|---:|---:|---:|---:|
| ResNet-18 | 11,2 M | 0,957 | 0,990 | 0,999 |
| **EfficientNet-B0** | 4,0 M | **0,982** | **0,998** | **0,999** |

ROC-AUC na testu, trening na sve tri metode (21.000 stvarnih + 21.000 lažnih).
EfficientNet-B0 je bolji na zamjeni lica i inpaintingu, na generisanim licima su skoro isti, a ima skoro tri puta manje parametara, pa je on
finalni model. Isti izbor daje i validacija (najbolji AUC 0,9957 naspram 0,9874).

Na pragu 0,5 EfficientNet-B0 označi 3,0% stvarnih slika kao lažne i propusti 14,8% zamjena
lica. Zamjena lica mijenja samo mali dio slike, pa je najteža.

![ROC krive](results/eval_roc.png)

### Korak 5: na šta detektor gleda i je li otporan (M5)

**Problem:** Gleda li detektor izmijenjeni dio lica? Preživljava li obradu kakvu radi društvena mreža? **Test:** Grad-CAM uz masku izmijenjenog dijela; test slike nakon JPEG kompresije i smanjivanja.

Za insight i inpainting znamo izvornu fotografiju, pa razlika lažne i izvorne pokazuje
koji je dio slike izmijenjen. Omjer = udio Grad-CAM pažnje u tom dijelu / udio njegove
površine (1 = gleda svuda podjednako).

| Detektor | Test | Omjer |
|---|---|---:|
| ResNet-18, samo insight | insight | 2,71 |
| ResNet-18, samo inpainting | inpainting | 1,84 |
| EfficientNet-B0, sve tri | insight / inpainting | **5,44 / 2,89** |

![Grad-CAM](results/m5_gradcam_m3.png)

#### Otpornost na kompresiju i smanjivanje

| Obrada test slika | insight | inpainting | text2img |
|---|---:|---:|---:|
| bez obrade | 0,982 | 0,998 | 0,999 |
| JPEG 75 | 0,793 | 0,894 | 0,955 |
| pola veličine + JPEG 50 | 0,639 | 0,718 | 0,716 |

EfficientNet-B0, bez ponovnog treniranja. Sve obrade i ResNet-18: `results/otpornost.md`.

### Korak 6: obrada slike u treningu (M7)

**Problem:** Model iz koraka 5 nije otporan na obradu (0,64–0,72). **Test:** isti finalni model, ali s nasumičnom JPEG kompresijom i smanjivanjem u treningu.

Isti finalni model (EfficientNet-B0, 6 epoha), ali u treningu je dio slika nasumično
smanjen (vjerovatnoća 0,3, faktor 0,5–1,0) i ponovo kompresovan (vjerovatnoća 0,5, JPEG
kvalitet 30–95). Test slike su iste kao u testu otpornosti. Sličan postupak, sa zamućenjem i
JPEG kompresijom, koristili su Wang i sar. [12].

| Obrada test slika | bez obrade u treningu | **s obradom u treningu (M7)** |
|---|---|---|
| bez obrade | 0,982 / 0,998 / 0,999 | **0,962 / 0,991 / 0,999** |
| JPEG 75 | 0,793 / 0,894 / 0,955 | **0,928 / 0,975 / 0,998** |
| JPEG 50 | 0,696 / 0,777 / 0,825 | **0,901 / 0,942 / 0,996** |
| pola veličine + JPEG 50 | 0,639 / 0,718 / 0,716 | **0,827 / 0,893 / 0,989** |

ROC-AUC insight / inpainting / text2img.

![Otpornost](results/otpornost.png)

### Korak 7: GAN lica (M8)

**Problem:** Prepoznaje li detektor lica iz generatora potpuno druge vrste? **Test:** svih 11 modela, bez ponovnog treniranja, na 10.000 FFHQ i 10.000 StyleGAN lica.

Sve naše lažne slike su iz dvije porodice, zamjene lica i Stable Diffusiona. Svih 11 modela iz
M2–M7 pustili smo, bez ponovnog treniranja, na 10.000 stvarnih lica (FFHQ) i 10.000 lica iz
StyleGAN-a.

| Model | AUC na metodama iz treninga | AUC na GAN licima | Prepoznatih StyleGAN | Lažne uzbune na FFHQ |
|---|---:|---:|---:|---:|
| finalni ResNet-18 | 0,982 | **0,624** | 39% | 22% |
| finalni EfficientNet-B0 | 0,993 | **0,620** | 25% | 13% |
| EfficientNet-B0 uz obradu (M7) | 0,984 | **0,559** | 31% | 22% |
| M3, samo zamjena lica | 0,966 | **0,491** | 0,4% | 0,6% |
| svih 11 modela | 0,61–1,00 | **0,49–0,62** | | |

Prag 0,5. Svi modeli: `results/m8_gan_test.md`.

**Nijedan od 11 modela ne prepoznaje GAN lica** (AUC 0,49–0,62), iako svi osim malog CNN-a na svojim
metodama imaju 0,97–1,00. Finalni model propušta tri od četiri StyleGAN lica. To je isti problem
kao u M3, i kod modela koji su vidjeli sve tri metode. Dio pada može biti i od promjene skupa
(druge stvarne fotografije), a ne samo od nove metode; to nismo razdvojili.

![GAN test](results/m8_gan.png)

### Korak 8: rješenja za generalizaciju (M9)

**Problem:** Koraci 3, 4 i 7: detektor ne prepoznaje metode i porodice koje nije vidio. **Test:** (a) GAN porodica u treningu; (b) CLIP osobine + linearni klasifikator.

**(a) GAN porodica u treningu.** M4 ponovljen s istim postavkama, ali je u treningu i 8.000 FFHQ
i 8.000 StyleGAN lica.

| Izostavljena metoda | M4 | M9a, uz GAN u treningu | GAN test: M4 → M9a |
|---|---:|---:|---:|
| insight | 0,606 | 0,619 | 0,619 → 0,9996 |
| inpainting | 0,643 | 0,680 | 0,585 → 0,9996 |
| text2img | 0,948 | 0,947 | 0,571 → 0,9997 |

GAN se nauči skoro savršeno, ali se znanje ne prenosi na izostavljenu metodu (+0,013, +0,037,
−0,001; model je pritom vidio i više slika, 48.602 naspram 32.602, a M9 je pokrenut samo s jednim
sjemenom). Finalni EfficientNet-B0 s GAN-om
u treningu na našim metodama ostaje isti (0,983 / 0,998 / 1,000), a GAN prepoznaje s 0,9998:
nova porodica u treningu skoro ne kvari ostale rezultate, ali pomaže samo na toj porodici.

![Grad-CAM na GAN licima](results/m8_gradcam_gan.png)

Grad-CAM na GAN licima: oba modela gledaju sredinu lica, a ocjene su im različite. Razlika je u
tome šta prepoznaju, a ne gdje gledaju.

**(b) CLIP osobine + linearni klasifikator.** CLIP ViT-L/14 ostaje zamrznut: iz svake slike
uzmemo vektor od 768 osobina i na njemu treniramo samo logističku regresiju (6.000 slika po dijelu
skupa, isti testovi kao u M3, M4 i M8).

| Metoda koju model nije vidio | M4 (ResNet-18) | M9a (uz GAN u treningu) | M9b (CLIP) |
|---|---:|---:|---:|
| insight | 0,606 | 0,619 | **0,872** |
| inpainting | 0,643 | 0,680 | **0,940** |
| text2img | 0,948 | 0,947 | 0,900 |
| GAN lica (trening: sve tri naše metode) | 0,620 (finalni EfficientNet-B0) | – | **0,722** |

CLIP osobine su najviše pomogle na metodama koje model nije vidio: na zamjeni lica i inpaintingu AUC raste za 0,27 i 0,30. Isto vrijedi i kad je u treningu
samo jedna metoda (prosjek na nepoznatim 0,616 → 0,839, `results/m9_clip_matrica.png`). Cijena:
na poznatim metodama CLIP je slabiji od finalnog modela (0,914 / 0,967 / 0,989 naspram
0,982 / 0,998 / 0,999), a na text2img je i kao nepoznatoj metodi nešto slabiji od CNN-a. GAN lica
prepoznaje bolje (0,722), ali daleko od upotrebljivog. CLIP se od CNN-a razlikuje u više stvari
odjednom (mreža, predtrening, način učenja), pa ne znamo koja od njih donosi poboljšanje; svaki
scenarij je pokrenut jednom.

![Poređenje rješenja](results/m9_poredjenje.png)

### Korak 9: demo (M6)

**Cilj:** ocjena jedne slike s Grad-CAM mapom i upozorenjem o ograničenjima, u Gradio aplikaciji s finalnim modelom.

![Demo aplikacija](results/demo.png)

`python -m app.demo` prikazuje ocjenu stvarno / lažno, Grad-CAM mapu i upozorenje da ocjena za
nepoznate generatore nije pouzdana.

## Zaključak i budući koraci

Na metodama iz treninga finalni model radi veoma dobro (AUC 0,982 / 0,998 / 0,999), a na nepoznatim
rezultat uglavnom pada na 0,35–0,72. Dobar prenos smo dobili samo s inpaintinga na text2img (0,989).
Trening na dvije metode nije nadmašio model treniran samo na boljoj od njih, a GAN lica nije prepoznao nijedan od 11
modela (0,49–0,62). Grad-CAM pokazuje da finalni model uglavnom gleda izmijenjeni dio slike, a ne pozadinu.

Kompresija i smanjivanje spuštaju AUC finalnog modela na 0,64–0,72, a s istom vrstom obrade u treningu
raste na 0,83–0,99. CLIP osobine na izostavljenoj metodi daju 0,872 / 0,940 / 0,900 umjesto
0,606 / 0,643 / 0,948, ali su slabije na poznatim metodama. Generalizacija je djelimično popravljena,
ne riješena.

Najvažnije što smo naučili: **visok rezultat na testu ne znači da detektor radi u praksi.** Treba ga
testirati i na metodama koje nije vidio i na obrađenim slikama.

**Budući koraci:** spojiti finalni model i CLIP osobine, ponoviti M9 s više sjemena, testirati novije
generatore i obrade koje model nije vidio u treningu, te provjeriti pomaže li izrezivanje lica prije
klasifikacije.

## Etička pitanja

Detektor može dati lažnu sigurnost: na nepoznatoj metodi može pasti i ispod nasumičnog (0,348), pa
ocjena „stvarno“ nije dokaz da je slika stvarna. Demo to navodi uz svaku ocjenu. Moguća je i suprotna
greška, da se prava fotografija proglasi lažnom.

Stvarne slike u skupu DeepFakeFace su fotografije poznatih osoba iz IMDB-WIKI, namijenjene samo
akademskom istraživanju [7], a FFHQ fotografije su s Flickra i mogu se koristiti u nekomercijalne svrhe.
Ne znamo da su te osobe pristale da se njihova lica koriste za lažne slike ili trening detektora.
Skupove koristimo samo za ovaj projekat i ne pravimo nove lažne slike.

Demografski sastav skupa nismo provjerili, pa detektor može raditi lošije za neke grupe. Opis tragova
po kojima se lažna slika prepoznaje može pomoći i onome ko takve slike pravi.

## Literatura

Brojevi su isti kao u izvještaju i Projektnoj knjizi.

[1] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90

[2] Karras, T., Laine, S., & Aila, T. (2019). A style-based generator architecture for generative adversarial networks. In *2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 4396–4405). IEEE. https://doi.org/10.1109/CVPR.2019.00453

[3] Li, L., Bao, J., Zhang, T., Yang, H., Chen, D., Wen, F., & Guo, B. (2020). Face X-ray for more general face forgery detection. In *2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 5000–5009). IEEE. https://doi.org/10.1109/CVPR42600.2020.00505

[4] Nightingale, S. J., & Farid, H. (2022). AI-synthesized faces are indistinguishable from real faces and more trustworthy. *Proceedings of the National Academy of Sciences, 119*(8), Article e2120481119. https://doi.org/10.1073/pnas.2120481119

[5] Ojha, U., Li, Y., & Lee, Y. J. (2023). Towards universal fake image detectors that generalize across generative models. In *2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 24480–24489). IEEE. https://doi.org/10.1109/CVPR52729.2023.02345

[6] Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In *Proceedings of the 38th International Conference on Machine Learning* (pp. 8748–8763). PMLR. https://proceedings.mlr.press/v139/radford21a.html

[7] Rothe, R., Timofte, R., & Van Gool, L. (n.d.). *IMDB-WIKI – 500k+ face images with age and gender labels*. ETH Zürich. Retrieved December 22, 2026, from https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/

[8] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *2017 IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74

[9] Song, H., Huang, S., Dong, Y., & Tu, W.-W. (2023). *Robustness and generalizability of deepfake detection: A study with diffusion models*. arXiv. https://doi.org/10.48550/arXiv.2309.02218

[10] Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

[11] TheKernel01. (2026). *140k real and fake faces* [Data set]. Hugging Face. https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces

[12] Wang, S.-Y., Wang, O., Zhang, R., Owens, A., & Efros, A. A. (2020). CNN-generated images are surprisingly easy to spot… for now. In *2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 8692–8701). IEEE. https://doi.org/10.1109/CVPR42600.2020.00872

## Tim

Tim **Taedium**.

| Član | Odgovornost |
|---|---|
| Abdullah Išerić | Podaci |
| Nedim Kalajdžija | Modeli |
| Benjamin Hadžihasanović | Generalizacija i otpornost |
| Tarik Čaluk | Objašnjivost i prezentacija |

## Licenca

Kod je objavljen pod [MIT licencom](LICENSE). Skupovi podataka imaju vlastite licence, vidi stranice skupova DeepFakeFace i
140k Real and Fake Faces; skup FFHQ je objavljen pod CC BY-NC-SA 4.0.

MIT licenca se odnosi samo na kod. Slike lica u `app/primjeri/` i na slikama u `results/` potiču iz
korištenih skupova (DeepFakeFace, čije su stvarne fotografije iz IMDB-WIKI, te FFHQ i StyleGAN lica iz
skupa 140k Real and Fake Faces). Za njih važe licence tih skupova, a ne MIT, i koristimo ih samo za
akademsko istraživanje.
