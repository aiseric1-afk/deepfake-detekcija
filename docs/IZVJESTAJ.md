# Detekcija deepfake lica i generalizacija na nepoznate metode lažiranja

Projektni izvještaj · Metode i primjena vještačke inteligencije (ETF RII MPVI 5970)

Elektrotehnički fakultet Univerziteta u Sarajevu · akademska 2026/2027.

Tim: Abdullah Išerić, Nedim Kalajdžija, Benjamin Hadžihasanović, Tarik Čaluk

<!-- pagebreak -->

## Sažetak

Lažne slike lica — zamjene lica i lica generisana difuzionim modelima — koriste se za lažne
profile, prevare i krađu identiteta. U ovom radu razvijamo detektor stvarnih i lažnih lica
zasnovan na dubokom učenju i mjerimo ono što je za praksu presudno: koliko detektor radi na
metodama lažiranja koje tokom treninga nije vidio. Koristimo javni skup DeepFakeFace
(120.000 slika: stvarna lica i tri metode lažiranja — zamjena lica InsightFace, Stable
Diffusion inpainting i Stable Diffusion 1.5). Analizom skupa pronašli smo tri skrivene prečice
koje bi detektoru omogućile visok rezultat bez učenja lažiranja, među njima i to da 75 % slika
sa zamjenom lica koristi stvarnu fotografiju druge osobe iz istog skupa kao pozadinu; pripremom
podataka smo ih uklonili koliko je bilo moguće. Finalni model, EfficientNet-B0 pretreniran na
ImageNetu, na metodama koje je vidio ima ROC-AUC 0,982–0,999, dok mala mreža trenirana od nule ne
razlikuje zamjenu lica i inpainting. Glavni nalaz je da detektor ne generalizuje: treniran na jednoj
metodi, na nepoznatoj uglavnom jako pada (ROC-AUC 0,35–0,72, uz izuzetak prenosa unutar porodice
Stable Diffusion, 0,989), a detektor zamjene lica generisana lica čak sistematski ocjenjuje kao
stvarnija od stvarnih (0,348). Trening na dvije metode nije bolji od najbolje jedne: na trećoj
metodi rezultat ostaje između rezultata dva pojedinačna detektora. Grad-CAM analiza s tačnom
maskom izmijenjenog dijela pokazuje da detektori naučeni na jednoj metodi gledaju različite
tragove, a finalni model najviše gleda samo izmijenjeno lice. Na kraju, detektor treniran bez obrade
nije otporan na simulaciju društvene mreže: uz smanjivanje i JPEG kompresiju AUC pada na 0,64–0,72.
Trening uz nasumičnu obradu slike to podiže na 0,83–0,99, uz mali gubitak na neobrađenim slikama.
Na licima iz StyleGAN-a, porodice koju nijedan model nije vidio, svih 11 modela ima AUC 0,49–0,62.
Isprobali smo dva rješenja za generalizaciju. GAN porodica u treningu nauči se skoro savršeno
(0,9996), ali na metodi izostavljenoj iz treninga gotovo ništa ne mijenja. Opšte osobine iz modela
CLIP s linearnim klasifikatorom na zamjeni lica i inpaintingu, kad su izostavljeni iz treninga,
daju 0,872 i 0,940 umjesto 0,606 i 0,643, uz nešto slabiji rezultat na poznatim metodama.
Generalizacija je time djelimično popravljena, ali ne i riješena. Rad je složen kao lanac u kojem
nalaz svakog koraka otvara sljedeći.

## 1. Uvod

### 1.1 Problem

Alati za zamjenu lica i generisanje slika danas su besplatni i daju rezultate koje čovjek teško
razlikuje od fotografije. Takve slike se koriste za lažne profile na društvenim mrežama,
finansijske prevare, zaobilaženje provjere identiteta na daljinu i dezinformacije. Automatski
detektor je zato potreban, ali nije dovoljan da radi samo na poznatim metodama: **nove metode
lažiranja nastaju brže nego što se detektori treniraju na njima.** Detektor koji na testu iz
istog skupa ima tačnost blizu 100 %, a na novoj metodi pogađa nasumično, u praksi daje lažnu
sigurnost.

### 1.2 Ciljevi i istraživačka pitanja

Ciljevi projekta su:

- C1 — razviti detektor stvarnih i lažnih lica zasnovan na dubokom učenju;
- C2 — izmjeriti koliko detektor generalizuje na metode lažiranja koje nije vidio;
- C3 — provjeriti da li trening na više metoda poboljšava generalizaciju;
- C4 — objasniti na šta se detektor oslanja (Grad-CAM);
- C5 — izgraditi demo aplikaciju;
- C6 — provjeriti detektor na potpuno drugoj porodici generatora (GAN) i isprobati rješenja
  za slabu generalizaciju.

Iz ciljeva slijedi pet istraživačkih pitanja:

- **P1.** Koliko dobro detektor razlikuje stvarna od lažnih lica kada su u testu iste metode
  lažiranja kao u treningu?
- **P2.** Koliko detektor gubi na metodama lažiranja koje nije vidio tokom treninga?
- **P3.** Da li trening na više metoda smanjuje taj gubitak?
- **P4.** Na koje dijelove slike detektor obraća pažnju?
- **P5.** Prepoznaje li detektor lica iz potpuno nove porodice generatora (GAN), i može li se
  generalizacija popraviti?

### 1.3 Doprinos

- Analiza skupa DeepFakeFace koja otkriva tri prečice (format slike, razvlačenje, dijeljene
  pozadine) i postupak pripreme koji ih uklanja.
- Matrica unakrsne generalizacije 3 × 3 i eksperiment „trening na dvije metode, test na
  trećoj".
- Poređenje tri modela: mala mreža od nule, ResNet-18 i EfficientNet-B0.
- Grad-CAM analiza i test otpornosti na JPEG kompresiju i smanjivanje slike, te trening uz
  nasumičnu obradu koji tu otpornost popravlja.
- Test svih modela na licima iz StyleGAN-a, porodice koju nijedan model nije vidio, i poređenje
  dva rješenja za generalizaciju: nova porodica u treningu i opšte osobine iz modela CLIP.
- Cijeli rad složen kao lanac (pipeline) u kojem nalaz jednog koraka postaje problem sljedećeg.
- Demo aplikacija i potpuno reproducibilan kod.

## 2. Srodni radovi

**FaceForensics++** (Rössler i sar., 2019) je jedno od prvih velikih mjerila za detekciju
manipulacija lica i pokazalo je da konvolucijske mreže dobro prepoznaju manipulacije na kojima
su trenirane. **Face X-ray** (Li i sar., 2020) polazi od zapažanja da takvi detektori uče
tragove konkretne metode i zato slabo generalizuju; umjesto toga traži granicu na kojoj je
lažno lice uklopljeno u stvarnu sliku, što je zajedničko svim metodama zamjene lica. Wang i
sar. (2020) su pokazali da detektor treniran na slikama jednog GAN modela, uz augmentacije
zamućenjem i JPEG kompresijom, prepoznaje i slike drugih GAN modela, dok Ojha i sar. (2023)
pokazuju da se takvi detektori lome na slikama difuzionih modela i predlažu upotrebu opštih
osobina iz modela CLIP.

Skup **DeepFakeFace** (arXiv 2309.02218) nastao je upravo kao mjerilo otpornosti i
generalizacije detektora na lica generisana difuzionim modelima. Naš rad koristi isti skup, ali
prije eksperimenata provjerava njegovu ispravnost i uklanja prečice koje smo u njemu pronašli
(poglavlje 3).

## 3. Podaci

### 3.1 Skup DeepFakeFace

Tabela: Sastav skupa DeepFakeFace

| Dio | Slika | Sadržaj |
|---|---:|---|
| `wiki` | 30.000 | stvarna lica iz skupa IMDB-WIKI |
| `insight` | 30.000 | zamjena lica alatom InsightFace |
| `inpainting` | 30.000 | lice prepravljeno modelom Stable Diffusion Inpainting |
| `text2img` | 30.000 | lice generisano modelom Stable Diffusion 1.5 iz teksta |

Skup ima 5,06 GB u četiri arhive. Svaka od 30.000 osoba ima tačno jednu stvarnu fotografiju,
a ime fajla (ID osobe, datum rođenja, godina fotografije) isto je u sva četiri dijela.

### 3.2 Analiza — tri prečice i jedna odbačena hipoteza

Prije treninga smo provjerili postoji li razlika između stvarnih i lažnih slika koja nije samo
lažiranje. Model koji nađe takvu razliku imat će visok rezultat na testu, a neće naučiti ništa
upotrebljivo.

**Prečica 1 — format slike otkriva klasu.** Sve lažne slike su 512 × 512 piksela i RGB.
Stvarne su različitih dimenzija (širine 300–500 piksela; 21.993 uspravne, 6.110 položene i
samo 1.897 kvadratne) i različitih modova boja (RGB 26.445, sivo 2.840, RGBA 664, ostalo 51).
Model bi mogao naučiti pravilo „kvadratno = lažno".

**Prečica 2 — razvlačenje.** Inpainting slike su nastale iz stvarne fotografije iste osobe
koja je razvučena na 512 × 512 bez čuvanja proporcija (slika 1). Razvučeno lice samo po sebi
odaje lažnu sliku.

![Stvarna fotografija i tri lažne verzije iste osobe. Inpainting zadržava fotografiju, ali je razvučen; insight je lice osobe zalijepljeno na fotografiju druge osobe; text2img je potpuno generisan.](../results/m1_primjeri.png)

**Prečica 3 — dijeljene pozadine (curenje podataka).** Vizuelnim pregledom smo primijetili da
insight slike koriste fotografiju *druge* osobe kao podlogu za zalijepljeno lice. Da bismo
provjerili odakle su te podloge, za svaku sliku smo izračunali perceptualni heš (dHash, 64
bita): slika se smanji na 9 × 8 piksela u nijansama sive i za svaki par susjednih piksela se zapiše
je li desni svjetliji. Slične slike imaju slične heševe, a razlika se mjeri brojem različitih
bitova (Hammingova udaljenost).

Tabela: Udaljenost insight slika do najbliže stvarne fotografije u skupu

| Uzorak | Medijan udaljenosti | Udio do 6 bita |
|---|---:|---:|
| 1.000 insight slika | 1 bit | 76,9 % |
| 300 text2img slika (kontrola, ne mogu imati podlogu) | 13 bita | 0 % |

Na cijelom skupu **22.445 od 30.000 insight slika (75 %) ima podlogu među stvarnim
fotografijama skupa**, a na uzorku od 1.000 slika nijednom to nije fotografija iste osobe. Ista fotografija se, dakle,
pojavljuje dvaput — kao stvarna slika osobe W i kao pozadina lažne slike osobe X. Ako W završi u
treningu, a X u testu, model u testu može prepoznati pozadinu koju je već vidio. Obična podjela po
osobi to ne sprečava.

**Odbačena hipoteza — crno-bijele slike.** Očekivali smo da su crno-bijele fotografije samo
među stvarnima, što bi bila još jedna prečica. Mjerenje na 3.000 slika po dijelu to ne
potvrđuje: crno-bijelih ima 15,7 % među stvarnima, 15,2 % u insight, 16,6 % u inpainting i
13,6 % u text2img. Zato ih nismo izbacivali — izbacivanje samo iz stvarnih bi napravilo
obrnutu prečicu.

### 3.3 Priprema

```
1.  sve slike u RGB
2.  stvarne slike razvuci na 512x512 (bikubicno, bez cuvanja proporcija)
    - isti put kojim su nastale insight i inpainting slike
3.  sve slike smanji na 256x256 i sacuvaj kao JPEG kvaliteta 95
4.  podjela po OSOBI: 70 / 15 / 15 (trening / validacija / test), sjeme 42
5.  insight slika ostaje samo ako su osoba X i osoba cija je fotografija
    pozadina u ISTOM skupu  ->  izbaceno 10.399 slika
```

Korak 2 uklanja razliku u formatu i približava stvarne slike insight i inpainting slikama. text2img je
generisan kao kvadrat i nije razvučen, pa geometrijska razlika prema njemu može ostati. Korak 4
sprečava curenje između stvarne fotografije i njene inpainting verzije, a korak 5 uklanja pronađene
slučajeve prečice 3.

Tabela: Broj slika po skupu nakon pripreme

| | trening | validacija | test |
|---|---:|---:|---:|
| `wiki` (stvarne) | 21.000 | 4.500 | 4.500 |
| `insight` | 16.301 | 1.634 | 1.666 |
| `inpainting` | 21.000 | 4.500 | 4.500 |
| `text2img` | 21.000 | 4.500 | 4.500 |

**Preostala ograničenja.** Insight i inpainting su, po načinu nastanka, prošli jedan ciklus JPEG
kompresije više od stvarnih; broj ciklusa nismo mjerili. Smanjivanje na 256 × 256 i ponovni zapis svih
slika istim kvalitetom tu razliku smanjuju, ali je ne uklanjaju potpuno. Pozadine iznad praga od 6 bita
nisu provjerene: na uzorku je do 6 bita 76,9 %, a do 10 bita 80,8 % slika.

### 3.4 Nova porodica: GAN lica

Za test na potpuno drugoj porodici generatora (E8) i za prvo rješenje (E9) koristimo dio javnog
skupa 140k Real and Fake Faces (referenca 11): stvarna lica iz skupa FFHQ, fotografije s Flickra
koje su Karras i sar. (2019) objavili uz StyleGAN (referenca 9), i lica generisana StyleGAN-om. Sve slike su
256 × 256 JPEG, pa ih čuvamo bez ponovne kompresije. Uzimamo samo test i validacijski dio skupa
(40.000 slika, 1,15 GB). Test dio je i kod nas test, a validacijski smo podijelili 80 : 20 na
trening i validaciju (sjeme 42).

Tabela: GAN skup po dijelovima

| | trening | validacija | test |
|---|---:|---:|---:|
| `ffhq` (stvarne) | 8.000 | 2.000 | 10.000 |
| `stylegan` | 8.000 | 2.000 | 10.000 |

Kao u poglavlju 3.2, prvo smo tražili prečice. Obje klase imaju iste JPEG tabele kvantizacije i
isto poduzorkovanje boja, prosječna veličina fajla je skoro ista (28.930 naspram 28.387 bajta), a
nijedna slika se ne ponavlja između dijelova. Prečice preko formata nema. Stvarna lica u ovom skupu
(FFHQ) su druge fotografije nego u DeepFakeFace (IMDB-WIKI), pa se E8 i E9 uvijek porede unutar
istog skupa: StyleGAN lica s FFHQ licima.

## 4. Metodologija

### 4.1 Modeli

Tabela: Modeli

| Model | Parametara | Inicijalizacija | Ulaz |
|---|---:|---|---|
| mala konvolucijska mreža | 1,17 M | nasumična (od nule) | 128 × 128 |
| ResNet-18 | 11,18 M | ImageNet | 224 × 224 |
| EfficientNet-B0 | 4,01 M | ImageNet | 224 × 224 |

Mala mreža ima četiri bloka (po dvije konvolucije 3 × 3 s normalizacijom serije i ReLU, pa
sažimanje 2 × 2) sa 32, 64, 128 i 256 kanala, globalno usrednjavanje i jedan izlaz. Ona služi
kao bazni model: pokazuje šta se može naučiti bez prethodnog znanja. Kod ResNet-18 i
EfficientNet-B0 posljednji sloj sa 1.000 klasa zamijenjen je slojem s jednim izlazom, a
dotrenira se cijela mreža (transfer learning).

**Zašto baš ResNet-18 i EfficientNet-B0.** Glavno pitanje projekta je generalizacija, a ne
arhitektura, pa smo tražili poznate konvolucijske mreže s ImageNet težinama koje se mogu cijele
dotrenirati na kartici s 4 GB memorije. Uzeli smo dvije koje su građene na različit način:

- **ResNet-18** (He i sar., 2016) je standardna polazna mreža s rezidualnim vezama. Trenira se brzo,
  pa smo s njom mogli uraditi i svih šest treninga u E3 i E4.
- **EfficientNet-B0** (Tan i Le, 2019) je novija mreža, s dubinski razdvojenim konvolucijama i
  usklađenom dubinom, širinom i rezolucijom. Ima skoro tri puta manje parametara od ResNet-18, pa
  poređenje pokazuje da li je za ovaj zadatak potrebna veća mreža.

Druge mreže nismo testirali, pa ne tvrdimo da bi bile lošije. VGG-16 (oko 138 M parametara) i
ViT-B/16 (oko 86 M) su mnogo veće, a DenseNet ima malo parametara, ali spaja izlaze slojeva i zato
u treningu troši više memorije. Koja je od dvije mreže izabrana kao finalna i zašto, piše u
poglavlju 5.2.

Svi modeli imaju jedan izlaz (logit); vjerovatnoća da je slika lažna je sigmoid tog izlaza.
Normalizacija ulaza (srednja vrijednost i standardna devijacija ImageNeta) dio je modela, pa
model prima slike u opsegu [0, 1] — tako Grad-CAM i test otpornosti rade nad stvarnim
pikselima.

Za drugo rješenje u E9 koristimo i **CLIP ViT-L/14** (Radford i sar., 2021), model koji je
učen na 400 miliona parova slika i teksta i nikad nije treniran da razlikuje stvarno od lažnog.
Prateći Ojha i sar. (2023), CLIP ne dotreniravamo: iz svake slike uzimamo njegov vektor osobina
dužine 768 (isječak 224 × 224 iz sredine slike, bez smanjivanja, da se ne izbrišu sitni tragovi)
i na te osobine stavljamo samo linearni klasifikator, logističku regresiju. Jačinu regularizacije
biramo po AUC-u na validaciji, između četiri vrijednosti (C = 0,1, 1, 10, 100).

### 4.2 Trening

```
gubitak         binarna unakrsna entropija (BCEWithLogitsLoss)
optimizator     AdamW, raspad tezina 1e-4
stopa ucenja    1e-3 (mala mreza), 3e-4 (pretrenirane mreze), kosinusno opadanje
batch           64 (EfficientNet-B0: 24, zbog 4 GB memorije)
augmentacija    nasumicni isjecak 224x224 iz 256x256 (mala mreza 128 iz 146), horizontalno ogledanje
preciznost      FP32, osim E1 (vidi ispod)
izbor epohe     najveci ROC-AUC na validaciji
klase           uravnotezene: isti broj stvarnih i laznih slika u treningu
```

Vertikalno okretanje i rotacije nismo koristili: lice naopačke nije realan ulaz. Mješovitu
preciznost (FP16) koriste samo modeli iz E1. Poslije toga je isključena, jer je na našoj kartici (GTX
1650 SUPER, bez tenzorskih jezgara) sporija: sama kartica daje 67 naspram 255 slika/s u FP32, a stvarni
trening oko 60 naspram 235 slika/s.

U eksperimentima generalizacije validacija sadrži samo stvarne slike i metode viđene u
treningu. Nevidljive metode se ne koriste ni za izbor epohe — prvi put se pojavljuju u testu.

### 4.3 Metrike

Glavna metrika je **površina ispod ROC krive (ROC-AUC)**. Ona mjeri koliko dobro model
rangira slike — koliko je vjerovatno da će nasumično izabranoj lažnoj slici dati veću ocjenu
nego nasumično izabranoj stvarnoj — i ne zavisi od izbora praga odluke. Vrijednost 0,5 znači
nasumično pogađanje, a vrijednost ispod 0,5 da model sistematski obrće klase. Uz AUC navodimo
tačnost, F1, preciznost i odziv na pragu 0,5.

Test se računa posebno za svaku metodu lažiranja: 4.500 stvarnih slika iz testa plus slike te
metode. Zato test za insight ima 1.666 lažnih naspram 4.500 stvarnih. Ta neuravnoteženost malo spušta
F1 i podiže tačnost, a na AUC ne utiče.

### 4.4 Eksperimenti

Tabela: Pregled eksperimenata

| | Eksperiment | Trening | Pitanje |
|---|---|---|---|
| E1 | bazni model naspram transfer learninga | sve tri metode | P1 |
| E2 | finalni modeli: ResNet-18 i EfficientNet-B0 | sve tri metode | P1 |
| E3 | unakrsna generalizacija, matrica 3 × 3 | jedna metoda | P2 |
| E4 | trening na dvije metode, test na trećoj | dvije metode | P3 |
| E5 | Grad-CAM | — | P4 |
| E6 | otpornost na JPEG i smanjivanje | — | praksa |
| E7 | trening uz nasumičnu obradu slike | sve tri metode | praksa |
| E8 | test na GAN licima (nova porodica) | — (modeli iz E1–E7) | P5 |
| E9 | rješenja za generalizaciju: GAN u treningu; CLIP osobine | dvije ili tri metode + GAN | P5 |

Eksperimenti nisu nezavisni: složeni su kao lanac (slika 2). Svaki korak počinje problemom ili
pitanjem, test daje nalaz, a nalaz otvara sljedeći korak. Dva problema koja su se pojavila
usput — slaba generalizacija (E3) i slaba otpornost na obradu (E6) — imaju svaki svoj korak s
rješenjem (E7 i, djelimično, E9).

![Rad kao lanac: problem, test i nalaz u svakom koraku. Narandžasto su koraci u kojima smo našli problem, plavo koraci s rješenjem, a sivo pokušaj koji nije pomogao.](../results/pipeline.png)

U E3 i E4 svaka metoda ima isti broj slika za trening (16.301 stvarnih i 16.301 lažnih,
koliko ima insight slika nakon uklanjanja curenja), da bi rezultati bili uporedivi.

### 4.5 Implementacija i hardver

Kod je napisan u Pythonu s bibliotekom PyTorch 2.7 i torchvision 0.22; za E9 još scikit-learn
(logistička regresija) i Transformers (učitavanje CLIP-a). Treniranje je rađeno na
grafičkoj kartici NVIDIA GTX 1650 SUPER (4 GB) uz 16 GB radne memorije; samo su ponavljanja E3 i
E4 s drugim sjemenima (poglavlje 5.4) rađena na Google Colabu (Tesla T4). Skup je smješten na
tvrdom disku koji nasumično čita samo 67 fajlova u sekundi, pa smo sve slike spakovali u
jedan fajl od 3,34 GB koji operativni sistem nakon prvog čitanja drži u memoriji. Svi
eksperimenti se pokreću jednom komandom s fiksnim sjemenom 42 (dodatak A).

## 5. Rezultati

### 5.1 Bazni model naspram transfer learninga (E1)

Tabela: ROC-AUC na testu, trening na sve tri metode

| Model | insight | inpainting | text2img |
|---|---:|---:|---:|
| mala mreža od nule, 128 × 128, 8 epoha | 0,493 | 0,536 | 0,813 |
| ResNet-18 (ImageNet), 224 × 224, 5 epoha | **0,948** | **0,980** | **0,997** |

Mala mreža nije naučila skoro ništa: gubitak je cijelo vrijeme stajao oko 0,687, a nasumično
pogađanje daje ln 2 ≈ 0,693. Na zamjeni lica i inpaintingu je nasumična, a donekle prepoznaje
samo potpuno generisane slike, koje se razlikuju po cijelom izgledu. ResNet-18 s istim
podacima prepoznaje sve tri metode. Prethodno znanje iz ImageNeta je, dakle, presudno pri ovoj
količini podataka.

Na validaciji ResNet-18 se vidi zašto je AUC bolja metrika od tačnosti: u trećoj epohi AUC je
pao samo sa 0,940 na 0,926, a tačnost sa 0,867 na 0,694. Model je i dalje dobro rangirao slike, samo
mu je prag odluke u toj epohi bio pomjeren.

### 5.2 Finalni modeli (E2)

Oba modela su trenirana na sve tri metode, s 21.000 stvarnih i 21.000 lažnih slika; ResNet-18
osam epoha (29 minuta), EfficientNet-B0 šest epoha (32 minute). Kod oba je najbolja epoha
bila posljednja.

Tabela: Finalni modeli na test skupu (prag 0,5 za tačnost, F1 i odziv)

| Model | Metoda | ROC-AUC | Tačnost | F1 | Odziv |
|---|---|---:|---:|---:|---:|
| ResNet-18 | insight | 0,957 | 0,910 | 0,823 | 0,774 |
| ResNet-18 | inpainting | 0,990 | 0,950 | 0,949 | 0,939 |
| ResNet-18 | text2img | 0,999 | 0,977 | 0,977 | 0,993 |
| **EfficientNet-B0** | insight | **0,982** | **0,938** | **0,881** | **0,852** |
| **EfficientNet-B0** | inpainting | **0,998** | **0,976** | **0,976** | **0,983** |
| **EfficientNet-B0** | text2img | **0,999** | **0,984** | **0,984** | **0,998** |

![ROC krive finalnih modela na test skupu, posebno za svaku metodu lažiranja.](../results/eval_roc.png)

EfficientNet-B0 je bolji na sve tri metode, a ima skoro tri puta manje parametara (4,0 M
naspram 11,2 M), pa je on naš **finalni model**: njega koriste Grad-CAM analiza, test
otpornosti i demo aplikacija. Najveća razlika je na zamjeni lica, najtežoj metodi (AUC 0,982
naspram 0,957). Isti izbor daje i validacija (najbolji AUC 0,9957 naspram 0,9874). Izbor važi za
neobrađene slike i za ove dvije mreže; na jako obrađenim slikama ResNet-18 je uglavnom otporniji
(poglavlje 5.6).

![Matrice konfuzije finalnog modela (EfficientNet-B0) na pragu 0,5.](../results/eval_konfuzija.png)

Matrice konfuzije pokazuju gdje model griješi. Od 4.500 stvarnih slika u testu 135 je
pogrešno označeno kao lažno (3,0 % lažnih uzbuna). Generisane slike model skoro nikad ne
propusti (9 od 4.500), inpainting rijetko (78), a zamjenu lica najčešće: 247 od 1.666
(14,8 %). Zamjena lica mijenja samo mali dio slike — unutrašnjost lica — pa je i
najteža za otkrivanje.

### 5.3 Unakrsna generalizacija (E3)

Tabela: ROC-AUC na testu — svaki model treniran samo na jednoj metodi

| trenirano \ testirano | insight | inpainting | text2img | prosjek nevidljivih |
|---|---:|---:|---:|---:|
| insight | **0,966** | 0,511 | 0,348 | 0,429 |
| inpainting | 0,651 | **0,996** | 0,989 | 0,820 |
| text2img | 0,485 | 0,715 | **1,000** | 0,600 |

![Matrica unakrsne generalizacije. Dijagonala je poznata metoda, ostala polja nepoznate.](../results/m3_matrica.png)

Na metodi koju je vidio detektor je skoro savršen (dijagonala 0,966–1,000). Na nepoznatoj
metodi uglavnom pada: detektor zamjene lica je na inpaintingu nasumičan (0,511), a detektor
naučen na generisanim slikama na zamjeni lica također (0,485).

Najzanimljiviji je **AUC 0,348** — ispod nasumičnog. Detektor zamjene lica potpuno generisana
lica sistematski ocjenjuje kao *stvarnija od stvarnih fotografija*. To nije slučajan šum nego
obrnuto naučen znak: ono što taj model smatra tragom lažiranja generisane slike nemaju, pa mu
izgledaju „čistije" od pravih fotografija.

Prenos je nesimetričan i prati porodicu generatora. Detektor naučen na inpaintingu odlično
prepoznaje text2img (0,989), obrnuto ide slabije (0,715); oba su Stable Diffusion. InsightFace
je druga tehnologija i tu prenos ne radi ni u jednom smjeru. Najbolje generalizuje detektor
naučen na inpaintingu (prosjek nevidljivih 0,820).

![Krive učenja: AUC na validaciji po epohama.](../results/krive_ucenja.png)

### 5.4 Trening na dvije metode, test na trećoj (E4)

Ako jedna metoda nije dovoljna, da li pomažu dvije? Za svaku metodu trenirali smo ResNet-18 na
preostale dvije i testirali ga na izostavljenoj. Broj slika za trening je isti kao u E3
(16.301 stvarnih i 16.301 lažnih, lažne nasumično iz obje metode), pa je razlika samo u tome
koliko je metoda model vidio.

Tabela: ROC-AUC na izostavljenoj metodi — jedna metoda (E3) naspram dvije (E4)

| Izostavljena | Trening na dvije | Samo prva (E3) | Samo druga (E3) | Obje (E4) | Viđena (gornja granica) |
|---|---|---:|---:|---:|---:|
| insight | inpainting + text2img | 0,651 | 0,485 | **0,606** | 0,966 |
| inpainting | insight + text2img | 0,511 | 0,715 | **0,643** | 0,996 |
| text2img | insight + inpainting | 0,348 | 0,989 | **0,948** | 1,000 |

![Generalizacija na izostavljenu metodu: trening na jednoj (E3) ili dvije metode (E4).](../results/m4_generalizacija.png)

**Dvije metode ne generalizuju bolje od najbolje jedne.** U sva tri slučaja rezultat na
izostavljenoj metodi je između dva pojedinačna rezultata — model kao da „usrednji" ono što bi
naučio iz svake metode posebno. Miješanje štiti od najgoreg slučaja (nema više AUC 0,348), ali
gubi najbolji: inpainting sam prepoznaje text2img s 0,989, a uz dodatu zamjenu lica s 0,948.
Na poznatim metodama modeli iz E4 ostaju odlični (0,953–0,999).

Zamjena lica i inpainting, kad su izostavljeni, ostaju slabo prepoznati (0,606 i 0,643). Dobar
rezultat postoji samo za text2img, i to zato što je u treningu bio inpainting iz iste porodice
Stable Diffusion — isti obrazac kao u E3.

**Zavise li ovi rezultati od sjemena?** Rezultat jednog treninga dijelom zavisi od slučajnosti:
koje su slike uzete za trening, kojim redom dolaze i kako je inicijalizovan zadnji sloj. Zato smo svih šest
modela iz E3 i E4 trenirali još dva puta, sa sjemenima 43 i 44. Podjela na trening, validaciju
i test je ista, kao i sve postavke.

Tabela: ROC-AUC na testu za tri sjemena (42, 43, 44) — prosjek, u zagradi najmanji i najveći rezultat; podebljano su metode iz treninga

| | trening | insight | inpainting | text2img |
|---|---|---:|---:|---:|
| E3 | insight | **0,966 (0,964–0,967)** | 0,514 (0,510–0,522) | 0,359 (0,348–0,376) |
| E3 | inpainting | 0,656 (0,651–0,658) | **0,996 (0,996–0,996)** | 0,988 (0,988–0,989) |
| E3 | text2img | 0,491 (0,483–0,504) | 0,719 (0,713–0,731) | **1,000 (1,000–1,000)** |
| E4 | inpainting + text2img | 0,611 (0,603–0,624) | **0,993 (0,993–0,994)** | **0,999 (0,999–0,999)** |
| E4 | insight + text2img | **0,955 (0,954–0,955)** | 0,641 (0,631–0,650) | **0,998 (0,998–0,999)** |
| E4 | insight + inpainting | **0,951 (0,950–0,953)** | **0,984 (0,982–0,987)** | 0,961 (0,948–0,968) |

**Zaključci su isti sa sva tri sjemena.** Na metodama iz treninga razlika između najmanjeg i
najvećeg rezultata je najviše 0,005, a na nepoznatim najviše 0,03. Detektor zamjene lica generisana lica svaki put
ocjenjuje kao stvarnija od stvarnih (0,348, 0,376 i 0,354), pa taj nalaz nije slučajnost jednog
treninga. Trening na dvije metode ni s jednim sjemenom ne nadmašuje bolju od dvije pojedinačne. Detektor
naučen na text2img na zamjeni lica ostaje oko nasumičnog (0,483–0,504).

Ponavljanja su rađena na drugoj kartici. Da bismo znali koliko to utiče, detektor zamjene lica
ponovili smo na Colabu i sa sjemenom 42: razlika prema originalu je najviše 0,005. U ostatku rada navodimo rezultate sa
sjemenom 42, jer su s njim rađeni svi grafovi i sva poređenja.

### 5.5 Na šta detektor gleda — Grad-CAM (E5)

Grad-CAM (Selvaraju i sar., 2017) pravi toplotnu mapu dijelova slike koji najviše povećavaju
ocjenu „lažno". Uzima se izlaz posljednjeg konvolucijskog sloja, računa gradijent izlaza
modela po njemu, svaki kanal se oteža prosjekom svog gradijenta, kanali se saberu i zadrže se
samo pozitivne vrijednosti.

![Grad-CAM finalnog modela za četiri osobe iz testa: stvarna fotografija i njene tri lažne verzije. Zeleni naslov je tačna odluka, crveni pogrešna.](../results/eval_gradcam.png)

Na slici 8 finalni model je tačan u svih 16 primjera, a kod lažnih slika pažnju usmjerava na
lice. Vizuelni utisak nije dovoljan, pa smo pažnju i izmjerili.

**Mjerenje pažnje.** Za insight i inpainting slike znamo izvornu fotografiju (za insight to je
fotografija-pozadina pronađena perceptualnim hešom u poglavlju 3.2). Obje su pripremljene istim
postupkom, pa su poravnate piksel na piksel, i njihova razlika pokazuje tačno koji je dio slike
izmijenjen. Masku smo dobili pragom na zamućenoj razlici i proširili je za 8 piksela, da
obuhvati i rub zalijepljenog lica. Iz testa smo uzeli 300 parova po metodi i zadržali one s
maskom između 3 % i 80 % površine (lice nije premalo i poravnanje je ispravno): 212 insight i
273 inpainting para. Za svaki par računamo **omjer**: udio Grad-CAM pažnje unutar maske
podijeljen udjelom površine maske. Omjer 1 znači da model gleda svuda podjednako, a veći od 1 da
gleda izmijenjeni dio.

Tabela: Pažnja detektora na izmijenjenom dijelu slike (detektor na metodi na kojoj je treniran)

| Detektor (trening) | Test slike | Pažnja u izmijenjenom dijelu | Površina dijela | Omjer (medijan) |
|---|---|---:|---:|---:|
| ResNet-18, samo insight | insight | 31,6 % | 13,3 % | 2,71 |
| ResNet-18, samo inpainting | inpainting | 41,0 % | 24,7 % | 1,84 |
| EfficientNet-B0, sve tri (finalni) | insight | 59,5 % | 13,3 % | **5,44** |
| EfficientNet-B0, sve tri (finalni) | inpainting | 59,1 % | 24,7 % | **2,89** |

![Grad-CAM detektora iz E3 i finalnog modela. Bijela kontura je stvarno izmijenjeni dio slike, dobijen iz razlike lažne i izvorne fotografije.](../results/m5_gradcam_m3.png)

Tri stvari se vide. Detektor zamjene lica gleda zalijepljeno lice, 2,7 puta više nego da gleda
nasumično. Inpainting detektor izmijenjeni dio gleda manje izraženo (omjer 1,84). Finalni model, koji je vidio sve tri metode, najviše od svih gleda baš
izmijenjeno lice (omjer 5,44 na zamjeni lica).

Mjerenje bez modela daje još jedan podatak: prosječna razlika lažne i izvorne slike **izvan**
izmijenjenog dijela je kod inpaintinga 4,84, a kod zamjene lica 2,08 (na skali 0–255).
Inpainting je, dakle, promijenio i ostatak slike, više od dva puta jače nego zamjena lica.

### 5.6 Otpornost na obradu slike (E6)

Svaka slika postavljena na društvenu mrežu bude smanjena i ponovo kompresovana. Finalni model,
bez ponovnog treniranja, testirali smo na test slikama obrađenim na pet načina: JPEG
kompresija kvaliteta 75, 50 i 30, smanjivanje na pola veličine i vraćanje, te smanjivanje na
pola uz JPEG 50. Posljednje je naša simulacija društvene mreže: slika se smanji, vrati na istu
veličinu i tek onda kompresuje, a stvarnu mrežu nismo testirali. Iste obrade primijenjene su i
na stvarne i na lažne slike. Za poređenje smo isto uradili i s ResNet-18.

Tabela: ROC-AUC na obrađenim test slikama

| Model | Obrada | insight | inpainting | text2img |
|---|---|---:|---:|---:|
| EfficientNet-B0 | bez obrade | 0,982 | 0,998 | 0,999 |
| EfficientNet-B0 | JPEG 75 | 0,793 | 0,894 | 0,955 |
| EfficientNet-B0 | JPEG 50 | 0,696 | 0,777 | 0,825 |
| EfficientNet-B0 | JPEG 30 | 0,645 | 0,705 | 0,693 |
| EfficientNet-B0 | pola veličine | 0,794 | 0,830 | 0,953 |
| EfficientNet-B0 | pola + JPEG 50 | **0,639** | **0,718** | **0,716** |
| ResNet-18 | bez obrade | 0,957 | 0,990 | 0,999 |
| ResNet-18 | JPEG 75 | 0,725 | 0,861 | 0,943 |
| ResNet-18 | JPEG 50 | 0,683 | 0,783 | 0,840 |
| ResNet-18 | JPEG 30 | 0,656 | 0,727 | 0,720 |
| ResNet-18 | pola veličine | 0,835 | 0,910 | 0,948 |
| ResNet-18 | pola + JPEG 50 | **0,659** | **0,733** | **0,780** |

![ROC-AUC na test slikama nakon JPEG kompresije i smanjivanja. Desno je model iz E7 (poglavlje 5.7).](../results/otpornost.png)

**Detektor treniran bez obrade nije otporan.** Već umjerena kompresija (JPEG 75) spušta AUC na zamjeni lica sa
0,982 na 0,793. Uz simulaciju društvene mreže finalni model ima AUC 0,64–0,72: bolji je
od nasumičnog, ali daleko od upotrebljivog. Tragovi lažiranja koje model koristi su, dakle,
sitni detalji koje kompresija i smanjivanje brišu.

**Bolji na čistim slikama ne znači otporniji.** EfficientNet-B0 je bolji od ResNet-18 na
neobrađenim slikama, ali na smanjenim i najjače obrađenim slikama ResNet-18 uglavnom drži nešto više
(npr. 0,780 naspram 0,716 na text2img uz pola + JPEG 50). Između ova dva modela izbor zato zavisi od
toga kakve slike očekujemo u upotrebi, a model iz E7 (poglavlje 5.7) je na obrađenim slikama iznad oba.

Pad uz kompresiju je u skladu s ograničenjem iz poglavlja 3.3: insight i inpainting su prošli jedan
ciklus JPEG kompresije više od stvarnih, pa je moguće da model dijelom koristi i tragove
kompresije. Kad se obje klase kompresuju isto, ta razlika se smanji. Rješenje koje se koristi u
literaturi (Wang i sar., 2020) je trening uz nasumičnu JPEG kompresiju i zamućenje. Sličan
postupak, sa smanjivanjem umjesto zamućenja, probali smo u E7.

### 5.7 Trening uz obradu slike (E7)

E6 je pokazao da finalni model zavisi od tragova koje kompresija briše. Zato smo isti model, na
istim slikama i s istim brojem epoha, trenirali ponovo, ali je dio slika u treningu nasumično
obrađen: smanjivanje s vjerovatnoćom 0,3 (faktor 0,5–1,0) i JPEG kompresija s vjerovatnoćom 0,5
(kvalitet 30–95). Test je isti kao u E6.

Tabela: ROC-AUC bez obrade i s obradom u treningu (insight / inpainting / text2img)

| Obrada test slika | Bez obrade u treningu | S obradom u treningu |
|---|---:|---:|
| bez obrade | 0,982 / 0,998 / 0,999 | 0,962 / 0,991 / 0,999 |
| JPEG 75 | 0,793 / 0,894 / 0,955 | 0,928 / 0,975 / 0,998 |
| JPEG 50 | 0,696 / 0,777 / 0,825 | 0,901 / 0,942 / 0,996 |
| JPEG 30 | 0,645 / 0,705 / 0,693 | 0,861 / 0,916 / 0,994 |
| pola veličine | 0,794 / 0,830 / 0,953 | 0,897 / 0,961 / 0,996 |
| pola + JPEG 50 | **0,639 / 0,718 / 0,716** | **0,827 / 0,893 / 0,989** |

**Otpornost je znatno bolja.** Uz smanjivanje na pola i JPEG 50 AUC raste na svim metodama, a
generisana lica ostaju skoro nepromijenjena (0,989). Zamjena lica ostaje najteža (0,827).
Moguće objašnjenje, koje nismo provjerili, jeste da je kod generisanih slika trag u cijeloj
slici, a kod zamjene lica samo u jednom njenom dijelu.

**Cijena je mala, ali postoji.** Na neobrađenim slikama AUC na zamjeni lica pada s 0,982 na
0,962, a na inpaintingu s 0,998 na 0,991. Uz prag 0,5 lažne uzbune rastu s 3,0 % na 4,7 %, a
propuštene zamjene lica s 14,8 % na 18,3 %. Za neobrađene slike bolji je model bez obrade, a za
slike s društvenih mreža model iz E7.

**Šta ovaj rezultat ne pokazuje:**

- Obrade u testu su iz istog raspona kao obrade u treningu, pa je ovo povoljan slučaj. Druge
  obrade (drugi kodek, oštrenje, snimak ekrana) nismo testirali.
- E7 ne mjeri generalizaciju: model je u treningu vidio sve tri metode, pa nalaz iz E3 ostaje.
- Rezultat je u skladu s objašnjenjem da je model koristio tragove kompresije, ali ga ne dokazuje.
- Validacioni AUC je i u zadnjoj epohi još rastao (0,9895 → 0,9905). Duži trening nismo probali.

### 5.8 Nova porodica: GAN lica (E8)

Sve lažne slike iz DeepFakeFace dolaze iz dvije porodice, zamjene lica i Stable Diffusiona. U
praksi detektor može dobiti sliku iz generatora potpuno drugačije vrste. Zato smo svih 11
modela iz E1–E7, bez ponovnog treniranja, pustili na GAN test (poglavlje 3.4): 10.000 stvarnih
lica iz FFHQ i 10.000 lica iz StyleGAN-a. Isti postupak pripreme kao u treningu, isti prag 0,5.

Tabela: Svi modeli na GAN licima (AUC na metodama iz treninga je prosjek po metodama koje je model vidio)

| Model | Trening | AUC na metodama iz treninga | AUC na GAN licima | Prepoznati StyleGAN | Lažne uzbune na FFHQ |
|---|---|---:|---:|---:|---:|
| mala mreža (E1) | sve tri | 0,614 | 0,531 | 93,7 % | 93,9 % |
| ResNet-18 (E1) | sve tri | 0,975 | 0,591 | 25,0 % | 14,4 % |
| ResNet-18 (E3) | insight | 0,966 | **0,491** | 0,4 % | 0,6 % |
| ResNet-18 (E3) | inpainting | 0,996 | 0,623 | 41,6 % | 24,7 % |
| ResNet-18 (E3) | text2img | 1,000 | 0,554 | 48,1 % | 39,5 % |
| ResNet-18 (E4) | inpainting + text2img | 0,996 | 0,619 | 60,1 % | 42,5 % |
| ResNet-18 (E4) | insight + text2img | 0,976 | 0,585 | 38,7 % | 26,4 % |
| ResNet-18 (E4) | insight + inpainting | 0,967 | 0,571 | 20,0 % | 13,1 % |
| ResNet-18 (E2) | sve tri | 0,982 | **0,624** | 39,1 % | 22,3 % |
| EfficientNet-B0 (E2, finalni) | sve tri | 0,993 | 0,620 | 25,4 % | 12,5 % |
| EfficientNet-B0 uz obradu (E7) | sve tri | 0,984 | 0,559 | 31,2 % | 22,0 % |

![ROC-AUC svih modela na GAN licima, naspram AUC na metodama koje su vidjeli u treningu.](../results/m8_gan.png)

**Nijedan model ne prepoznaje GAN lica.** AUC je 0,49–0,62, iako svi modeli osim male mreže na
svojim metodama imaju 0,97–1,00. Finalni model propušta tri od četiri StyleGAN lica (prepozna
25,4 %), a pritom označi 12,5 % stvarnih FFHQ lica kao lažna. Visok odziv male mreže (93,7 %) nije
uspjeh: ona isto tako označi i 93,9 % stvarnih lica, pa skoro sve FFHQ slike proglašava lažnim.

**Isti problem kao u E3, i kod modela koji su vidjeli sve tri metode.** Detektor zamjene lica skoro sva lica iz ovog skupa,
i stvarna i GAN, ocijeni kao stvarna (prepozna 0,4 % StyleGAN lica) i rangira ih nasumično (AUC
0,491). Detektori koji su vidjeli
Stable Diffusion su nešto bolji (do 0,623), ali daleko od upotrebljivog. Trening na dvije porodice
ne daje detektor koji prepoznaje treću, pa problem iz E3 nije vezan samo za DeepFakeFace. Isto je i s
druga dva sjemena: modeli iz E3 i E4 tada na GAN licima imaju 0,46–0,62.

**Šta ovaj rezultat ne pokazuje.** FFHQ i StyleGAN su drugi skup nego onaj na kojem su modeli
trenirani: druge stvarne fotografije, druga rezolucija izvornih slika i drugačiji JPEG. Dio pada
može biti i od te promjene skupa, a ne samo od nove metode lažiranja; to nismo razdvojili. Zato je
važna i kontrola u E9: model koji vidi GAN lica u treningu na istom testu dostiže 0,9996.

### 5.9 Rješenja za generalizaciju (E9)

E3, E4 i E8 pokazuju isti problem: detektor uči tragove metoda koje je vidio i ne prepoznaje
nove. Isprobali smo dva rješenja. Prvo je najjednostavnije — dodati u trening još jednu, potpuno
drugačiju porodicu i nadati se da će model naučiti nešto opštije. Drugo je pristup iz literature
(Ojha i sar., 2023): ne učiti osobine iz naših lažnih slika, nego koristiti opšte osobine velikog
modela i na njih staviti samo linearni klasifikator.

**(a) GAN porodica u treningu.** Ponovili smo E4 (trening na dvije metode, test na trećoj) s
istim postavkama, ali je u treningu i 8.000 FFHQ i 8.000 StyleGAN lica iz GAN treninga
(poglavlje 3.4). Validacija sadrži i GAN validaciju, a izostavljena metoda se i dalje prvi put
pojavljuje u testu.

Tabela: Izostavljena metoda bez GAN-a u treningu (E4) i s njim (E9a), ResNet-18

| Izostavljena | Trening | E4 | E9a, uz GAN | Razlika | GAN test: E4 | GAN test: E9a |
|---|---|---:|---:|---:|---:|---:|
| insight | inpainting + text2img | 0,606 | 0,619 | +0,013 | 0,619 | 0,9996 |
| inpainting | insight + text2img | 0,643 | 0,680 | +0,037 | 0,585 | 0,9996 |
| text2img | insight + inpainting | 0,948 | 0,947 | −0,001 | 0,571 | 0,9997 |

**GAN porodica se nauči, ali znanje se ne prenosi.** Kad su StyleGAN lica u treningu, model ih
prepoznaje skoro savršeno (0,9996–0,9997, prije 0,57–0,62). Na izostavljenoj metodi promjena je
mala: +0,013 i +0,037 na zamjeni lica i inpaintingu, a na text2img nikakva. Ni ta mala poboljšanja
ne možemo pripisati baš GAN-u: model iz E9a je vidio i više slika (48.602 naspram 32.602), a E9a
je pokrenut samo s jednim sjemenom. Na zamjeni lica je 0,619 unutar raspona koji E4 ima s tri
sjemena (0,603–0,624). Na inpaintingu je 0,680 iznad tog raspona (0,631–0,650), ali bi za tvrdnju o
poboljšanju trebalo ponoviti i E9a. Cijena na viđenim metodama je mala (zamjena lica najviše,
0,953 → 0,947). Dodavanje porodica u trening, dakle, rješava samo porodice koje dodamo — isti
zaključak kao u E4, sada s tri porodice umjesto dvije.

Isto smo uradili i s finalnim modelom: EfficientNet-B0 na sve tri metode plus GAN, ostalo kao u
E2. Na našim metodama je isti kao finalni (0,983 / 0,998 / 1,000 naspram 0,982 / 0,998 / 0,999),
a GAN lica prepoznaje s 0,9998 umjesto 0,620. Nova porodica u treningu, dakle, ne košta ništa na
starim. Kad je porodica poznata, najjednostavnije je dodati je u trening; problem ostaje porodica
koju još niko nije dodao.

![Grad-CAM finalnog modela bez GAN-a i istog modela s GAN-om u treningu, na četiri StyleGAN i dva FFHQ lica iz testa.](../results/m8_gradcam_gan.png)

Grad-CAM ne objašnjava razliku između ta dva modela. Na StyleGAN licima oba gledaju sredinu
lica, oko nosa i usta, a ocjene su im različite: finalni model dva od četiri lica smatra
stvarnim (0,06 i 0,10), a model s GAN-om sva četiri lažnim (1,00). Razlika je, dakle, u tome
šta model u tom dijelu prepoznaje, a ne gdje gleda. Mape na stvarnim licima, koja model s GAN-om
ocjenjuje sa 0,00, ne tumačimo: kad je ocjena „lažno" praktično nula, mapa je uglavnom šum.

**(b) Opšte osobine iz CLIP-a.** CLIP ostaje zamrznut (poglavlje 4.1): za svaku sliku jednom
izračunamo vektor osobina, a treniramo samo logističku regresiju na njima. Linearni klasifikator
ne može sam naučiti sitne tragove jedne metode, nego mora koristiti razlike koje CLIP već
prepoznaje, pa se od njega očekuje bolji prenos na nove metode. Scenariji su isti kao u E3, E4 i
E8, s istim test skupovima, ali je trening manji: 6.000 slika po dijelu skupa (npr. za „bez
insight" 6.000 stvarnih, 6.000 inpainting i 6.000 text2img slika, naspram 32.602 slike u E4).
Osobine za svih 80.166 slika računale su se 1 h 55 min na GTX 1650 SUPER; klasifikatori za svih
osam scenarija zatim se treniraju za manje od minute.

Tabela: Izostavljena metoda: ResNet-18 (E4), ResNet-18 uz GAN (E9a) i CLIP (E9b)

| Izostavljena | Trening | E4 | E9a, uz GAN | E9b, CLIP | E9b − E4 |
|---|---|---:|---:|---:|---:|
| insight | inpainting + text2img | 0,606 | 0,619 | **0,872** | +0,266 |
| inpainting | insight + text2img | 0,643 | 0,680 | **0,940** | +0,297 |
| text2img | insight + inpainting | 0,948 | 0,947 | 0,900 | −0,047 |
| prosjek | | 0,732 | 0,749 | **0,904** | +0,172 |

**CLIP osobine prenose znanje na metode koje model nije vidio.** Na zamjeni lica i inpaintingu,
gdje je CNN padao, AUC raste sa 0,61 i 0,64 na 0,87 i 0,94. Na text2img je CLIP nešto slabiji
(0,900 naspram 0,948); tu je CNN već bio dobar, jer je u treningu imao inpainting iz iste porodice
Stable Diffusion. Isto se vidi i kad je u treningu samo jedna metoda: od šest kombinacija s
nepoznatom metodom CLIP je bolji u pet, a prosjek raste sa 0,616 na 0,839. Detektor zamjene lica
s CLIP osobinama više ne ocjenjuje generisana lica stvarnijim od stvarnih (0,348 → 0,721).

Tabela: Trening na jednoj metodi: ResNet-18 iz E3 / CLIP (podebljano = metoda iz treninga)

| Trening | insight | inpainting | text2img | GAN lica |
|---|---:|---:|---:|---:|
| insight | **0,966 / 0,935** | 0,511 / 0,914 | 0,348 / 0,721 | 0,491 / 0,714 |
| inpainting | 0,651 / 0,888 | **0,996 / 0,976** | 0,989 / 0,942 | 0,623 / 0,700 |
| text2img | 0,485 / 0,734 | 0,715 / 0,834 | **1,000 / 0,999** | 0,554 / 0,636 |

![AUC na metodi koju model nije vidio u treningu: ResNet-18 (E4; za GAN finalni EfficientNet-B0), ResNet-18 uz GAN u treningu (E9a) i CLIP osobine s linearnim klasifikatorom (E9b). Isprekidana linija je nasumično pogađanje.](../results/m9_poredjenje.png)

**Cijena: slabiji na poznatim metodama.** Na metodama iz treninga CLIP je slabiji od CNN-a.
Treniran na sve tri naše metode, ima 0,914 / 0,967 / 0,989, a finalni EfficientNet-B0
0,982 / 0,998 / 0,999; najveća razlika je na zamjeni lica (−0,068). CLIP, dakle, ne zamjenjuje
finalni model na poznatim metodama, ali je na nepoznatim uglavnom bolji.

**GAN lica: bolje, ali nedovoljno.** Treniran na sve tri naše metode, CLIP na GAN licima ima
0,722, a svih 11 CNN modela iz E8 0,49–0,62. U obrnutom smjeru, treniran samo na StyleGAN
licima, na našim metodama ima 0,68–0,69. Prenos između porodica je s CLIP-om bolji, ali je
daleko od upotrebljivog. Cijela matrica sa svih osam scenarija je u `results/m9_clip_matrica.png`.

**Šta ovaj rezultat ne pokazuje.** CLIP i CNN se razlikuju u više stvari odjednom: veličina i
vrsta mreže, podaci za predtrening (400 miliona slika s tekstom naspram ImageNeta) i način
učenja (zamrznute osobine i linearni klasifikator naspram dotreniranja cijele mreže). Ne znamo
koja od tih razlika donosi poboljšanje. Svaki CLIP scenarij je pokrenut jednom, na jednom uzorku, pa
njegovu varijabilnost ne znamo. E4 imamo s tri sjemena: na zamjeni lica i inpaintingu ide najviše do
0,624 i 0,650, daleko ispod CLIP-a (0,872 i 0,940), a na text2img je svaki put iznad njega
(0,948–0,968 naspram 0,900). CLIP je učen na slikama s interneta, pa
ne možemo isključiti da je vidio fotografije slične našima, ali nikad nije učen da razlikuje
stvarno od lažnog. Testirali smo tri metode i jedan GAN, pa nije dokazano da isto vrijedi za
bilo koju novu metodu.

Ukratko, za problem iz E3: nova porodica u treningu rješava samo tu porodicu, a CLIP osobine
su jedino što je u našim eksperimentima prenijelo znanje na metode koje model nije vidio, uz
cijenu na poznatim metodama. Spoj ta dva pristupa (CNN za poznate metode, CLIP za nepoznate)
je prirodan sljedeći korak, ali ga nismo testirali.

### 5.10 Demo aplikacija

Aplikacija (Gradio, `app/demo.py`) koristi finalni model EfficientNet-B0. Prima sliku lica,
priprema je istim postupkom kao u treningu i prikazuje ocjenu „stvarno / lažno" s
vjerovatnoćom i Grad-CAM mapu. Primjeri u aplikaciji su iz test skupa, koji model nije vidio.
Uz svaku ocjenu aplikacija navodi ograničenje utvrđeno u E3 i E8: za slike iz drugih generatora
ocjena nije pouzdana.

![Demo aplikacija: inpainting slika iz testa ocijenjena je kao lažna s vjerovatnoćom 99 %, a Grad-CAM pokazuje izmijenjeno lice.](../results/demo.png)

## 6. Diskusija

### 6.1 Zašto detektor ne generalizuje

Nakon E3 postavili smo dvije hipoteze i provjerili ih u E5.

**H1 — inpainting ostavlja trag generatora u cijeloj slici.** U uobičajenom postupku Stable Diffusion
inpainting propušta cijelu sliku kroz isti dekoder (VAE) kroz koji izlazi i potpuno generisana slika. Ako
je to tačno, detektor naučen na inpaintingu može prepoznati text2img po tragu dekodera, što bi
objasnilo prenos od 0,989. E5 je **u skladu** s tim: inpainting je ostatak slike promijenio 2,3 puta
više nego zamjena lica (4,84 naspram 2,08), a inpainting detektor izmijenjeni dio gleda manje izraženo
od detektora zamjene lica (omjer 1,84 naspram 2,71). Ipak, i on izmijenjeni dio gleda više nego
ostatak, pa trag nije samo u pozadini. Tačan postupak generisanja ovog skupa nismo provjerili.

**H2 — detektor zamjene lica uči nesklad lica i pozadine.** Zalijepljeno lice se po rubu,
boji i osvjetljenju ne uklapa potpuno u fotografiju. Generisana slika je cijela iz jednog
izvora, bez takvog neslaganja, pa bi detektoru koji traži nesklad izgledala „čistije" od
stvarne fotografije — što bi objasnilo AUC 0,348. E5 je **u skladu** s ovom hipotezom: detektor
zamjene lica pažnju koncentriše na zalijepljeno lice i njegov rub (omjer 2,71). Grad-CAM mapa
ima samo 7 × 7 polja, pa ne možemo razdvojiti gleda li rub ili unutrašnjost lica, i nismo
direktno dokazali zašto generisana lica ocjenjuje stvarnijim.

**Zašto više metoda u treningu ne pomaže više.** Ako su obje hipoteze tačne, detektor uči ono po čemu
se baš viđena metoda razlikuje od fotografije — nesklad ruba kod zamjene lica, trag dekodera kod
Stable Diffusiona. To ne bi bilo opšte svojstvo lažnih lica, nego otisak konkretnog alata. E4 je u
skladu s tim: zamjena lica i inpainting, kad su izostavljeni, ostaju slabo prepoznati (0,606 i 0,643),
a text2img se prepoznaje (0,948) jer je u treningu bio inpainting iz iste porodice. Ovo objašnjenje
nije dokazano.

E5 pokazuje da finalni model, kad vidi sve tri metode, izraženije gleda izmijenjeno lice (omjer
5,44 naspram 2,71 na zamjeni lica, 2,89 naspram 1,84 na inpaintingu). Finalni model je druga
arhitektura (EfficientNet-B0), pa dio te razlike može biti i od arhitekture. Pažnju modela iz E4
nismo mjerili, a finalni model nije testiran na nepoznatoj metodi, pa odavde ne možemo zaključiti
donosi li gledanje lica bolju generalizaciju. Za stvarnu generalizaciju vjerovatno je potreban
drugačiji pristup — npr. traženje granice
uklapanja lica, kao u radu Face X-ray, ili opšte osobine iz velikih modela, kao kod Ojha i sar.

Drugi od ta dva pristupa isprobali smo u E9. CLIP osobine s linearnim klasifikatorom na
nepoznatim metodama su znatno bolje od CNN-a (poglavlje 5.9). To je u skladu s gornjim
objašnjenjem: linearni klasifikator na zamrznutim osobinama ne može naučiti otisak jednog alata,
pa mora koristiti opštije razlike. Ni to nije dokaz, jer se CLIP od CNN-a razlikuje u više
stvari odjednom.

### 6.2 Šta nije uspjelo i šta smo naučili

- **Mala mreža od nule** nije naučila skoro ništa. Mogući razlozi su premala rezolucija (128 × 128
  briše sitne tragove), premalo podataka za učenje od nule i to što zamjena lica zahvata mali
  dio slike. Koji je razlog presudan nismo provjerili.
- **Pretpostavka da je trening spor zbog tvrdog diska bila je pogrešna.** Pakovanje slika u
  jedan fajl je pomoglo pri učitavanju, ali je mjerenje pokazalo da je pravo usko grlo bila
  mješovita preciznost, koja je na kartici bez tenzorskih jezgara skoro četiri puta sporija.
- **Treća porodica u treningu nije donijela opštije znanje.** Očekivali smo da će model, kad
  uz zamjenu lica i Stable Diffusion vidi i GAN, naučiti nešto zajedničko svim lažnim slikama.
  GAN je naučio skoro savršeno, ali na izostavljenoj metodi promjena je bila mala ili nikakva
  (poglavlje 5.9). Više porodica u treningu, bar u ovom obimu, ne zamjenjuje drugačiji pristup.
- **Skup koji izgleda ispravno nije bio ispravan.** Bez analize iz poglavlja 3 rezultati bi
  vjerovatno bili precijenjeni, a da se to ne bi vidjelo na testu. Koliko, nismo mjerili.

### 6.3 Ograničenja

- Od pretreniranih konvolucijskih mreža upoređene su samo dvije, ResNet-18 i EfficientNet-B0.
- Samo tri metode lažiranja i jedan skup; novije metode (npr. novije verzije difuzionih
  modela) nisu testirane.
- Insight i inpainting slike su, po načinu nastanka, prošle jedan ciklus JPEG kompresije više od
  stvarnih; to nije mjereno.
- Pozadine insight slika iznad praga od 6 bita nisu provjerene.
- Isti test je korišten za sve modele i obrade, a E7 je pokrenut poslije uvida u rezultate E6, pa
  brojevi na testu mogu biti blago optimistični. Izbor finalnog modela je isti i po validaciji.
- Društvena mreža je samo simulirana: stvarna platforma nije testirana.
- Otpornost iz E7 provjerena je samo na obradama iz raspona koji je model vidio u treningu.
- Stvarne, insight i inpainting slike su razvučene na kvadrat, a text2img nije, pa geometrijska razlika
  može ostati, a model nije provjeren na slikama prirodnih proporcija.
- Objašnjenja zašto generalizacija pada su hipoteze potkrijepljene Grad-CAM mapama, ali nisu
  dokazana kontrolisanim eksperimentom.
- E3 i E4 su ponovljeni s tri sjemena, a ostali eksperimenti jednom, pa za ostale nemamo procjenu
  varijabilnosti. Ni tri sjemena nisu dovoljna za statistički test, zato navodimo samo raspon.
- CLIP sonda je trenirana na manjem uzorku od CNN modela (6.000 slika po dijelu skupa) i od njih
  se razlikuje u više stvari odjednom (mreža, predtrening, način učenja); doprinos svake razlike
  nismo razdvojili. CLIP nije dotreniran, a spoj CLIP-a i CNN-a nije testiran.
- Nova porodica je samo jedan GAN (StyleGAN) iz jednog skupa, a stvarna lica u tom skupu nisu ista
  kao u DeepFakeFace, pa pad u E8 može biti dijelom i od promjene skupa.

### 6.4 Etička pitanja

Lažna lica se koriste za lažne profile, prevare i dezinformacije, i to je razlog zbog kojeg se
detektori uopšte prave. I sam rad na detekciji ipak otvara nekoliko pitanja.

- **Dvostruka namjena.** Analiza onoga po čemu detektor prepoznaje lažnu sliku (npr. nesklad
  ruba kod zamjene lica, poglavlje 6.1) može pomoći i pri pravljenju lažnih slika koje taj trag
  nemaju. To važi za svaki javno objavljen detektor, pa i za ovaj.
- **Lažna sigurnost.** Detektor koji na poznatim metodama ima AUC blizu 1 na nepoznatoj metodi
  može pasti i ispod nasumičnog (E3, 0,348). Ocjena „stvarno" zato ne znači da je slika stvarna
  i ne smije se koristiti kao dokaz. Demo aplikacija uz svaku ocjenu navodi to ograničenje
  (poglavlje 5.10).
- **Podaci i pristanak.** Stvarne slike u DeepFakeFace su iz skupa IMDB-WIKI, odnosno
  fotografije poznatih osoba s IMDb-a i Wikipedije, a lažne slike su napravljene od njih. Te
  osobe nisu dale pristanak da se njihova lica koriste za lažne slike ni za trening detektora.
  Skup koristimo samo za istraživanje: ne pravimo nove lažne slike, a u repozitoriju su samo
  primjeri iz javnog skupa. Stvarna lica za GAN test su iz FFHQ, fotografije s Flickra objavljene
  pod licencama koje dozvoljavaju nekomercijalnu upotrebu (skup FFHQ: CC BY-NC-SA 4.0); ni te
  osobe nisu dale pristanak upravo za trening detektora.
- **Pristrasnost.** Demografski sastav skupa (pol, starost, boja kože) nismo provjerili.
  Poznate osobe nisu reprezentativan uzorak ljudi, pa detektor može raditi lošije za neke
  grupe; to nismo mjerili.

## 7. Zaključak

**P1 — poznate metode.** Kad su u testu iste metode kao u treningu, detektor radi odlično:
finalni model EfficientNet-B0 ima AUC 0,982 na zamjeni lica, 0,998 na inpaintingu i 0,999 na
generisanim licima. Uslov za to bio je transfer learning — mala mreža od nule nije naučila
ništa.

**P2 — nepoznate metode.** Detektor treniran na jednoj metodi na nepoznatoj uglavnom jako gubi:
AUC pada na 0,35–0,72, a 0,348 je jasno ispod nasumičnog (s tri sjemena 0,348–0,376). Prenos radi
samo između metoda iz iste porodice generatora (inpainting → text2img, 0,989).

**P3 — više metoda u treningu.** Ne pomaže onoliko koliko smo očekivali. Model treniran na dvije
metode na trećoj ima AUC između rezultata dva pojedinačna detektora (0,606 na zamjeni lica,
0,643 na inpaintingu, 0,948 na generisanim licima) i ni u jednom slučaju ne nadmašuje
najbolji od njih; isto je i s druga dva sjemena. Miješanje štiti od najgoreg slučaja, ali ne rješava
generalizaciju. Ni treća
porodica u treningu (GAN, E9a) to ne mijenja.

**P4 — na šta detektor gleda.** Detektor zamjene lica gleda zalijepljeno lice, inpainting
detektor izmijenjeni dio gleda manje izraženo, a finalni model, koji je vidio sve
tri metode, najizraženije gleda samo izmijenjeno lice.

Uz to, detektor treniran bez obrade nije otporan na obradu kakvu radi društvena mreža: AUC
finalnog modela pada sa 0,98–1,00 na 0,64–0,72. Trening uz nasumičnu obradu to podiže na
0,83–0,99, uz mali gubitak na neobrađenim slikama (zamjena lica 0,982 → 0,962). Generalizaciju
na nepoznate metode taj eksperiment nije mjerio.

**P5 — nova porodica i rješenja.** Nijedan model ne prepoznaje lica iz StyleGAN-a (AUC
0,49–0,62), pa problem iz P2 nije vezan samo za jedan skup; dio pada može biti i od promjene
skupa. Dodavanje GAN porodice u trening tu porodicu riješi (0,9996), bez cijene na starim
metodama, ali na metodi izostavljenoj iz treninga gotovo ništa ne mijenja (+0,013, +0,037,
−0,001). Opšte osobine iz CLIP-a s linearnim klasifikatorom jedino su što je u našim eksperimentima
prenijelo znanje na nepoznate metode: 0,872 i 0,940 umjesto 0,606 i 0,643 na zamjeni lica i inpaintingu, a na GAN
licima 0,722 umjesto najviše 0,624. Cijena je slabiji rezultat na poznatim metodama (zamjena lica
0,914 naspram 0,982), a na text2img je CLIP nešto slabiji od CNN-a (0,900 naspram 0,948).
Generalizacija je, dakle, djelimično popravljena, ne riješena.

Glavna poruka rada je da **visok rezultat na testu ne znači da detektor radi u praksi**.
Detektor treba testirati na metodama koje nije vidio i na obrađenim slikama — inače daje
lažnu sigurnost. Isto važi i za podatke: skup koji izgleda ispravno imao je tri prečice koje bi
rezultate mogle učiniti boljim nego što jesu.

**Budući rad.** Izrezivanje lica detektorom lica prije klasifikacije, kako bi model gledao
samo lice; test otpornosti na obrade koje model nije vidio u treningu; provjera da li trening
uz obradu pomaže i na nepoznatim metodama; spoj finalnog CNN-a i CLIP osobina, tako da svaki
pokrije ono u čemu je bolji; dotreniranje CLIP-a umjesto samo linearnog klasifikatora; ponavljanje
E9 s više sjemena; detekcija anomalija, odnosno model naučen samo na stvarnim licima (npr. autoenkoder
ili Deep SVDD) koji sumnjivim označava sve što od njih odstupa, pa ne zavisi od toga koje je
metode lažiranja vidio; few-shot prilagođavanje, tj. dotreniranje detektora na novoj metodi sa
svega nekoliko desetina primjera; test na slikama iz novijih generatora.

## Reference

1. A. Rössler i sar., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
2. L. Li i sar., *Face X-ray for More General Face Forgery Detection*, CVPR 2020.
3. S.-Y. Wang i sar., *CNN-generated images are surprisingly easy to spot... for now*, CVPR 2020.
4. U. Ojha, Y. Li, Y. J. Lee, *Towards Universal Fake Image Detectors that Generalize Across
   Generative Models*, CVPR 2023.
5. *Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models*,
   arXiv 2309.02218, 2023. Skup: Hugging Face, `OpenRL/DeepFakeFace`.
6. K. He i sar., *Deep Residual Learning for Image Recognition*, CVPR 2016.
7. M. Tan, Q. V. Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural
   Networks*, ICML 2019.
8. R. R. Selvaraju i sar., *Grad-CAM: Visual Explanations from Deep Networks via
   Gradient-based Localization*, ICCV 2017.
9. T. Karras, S. Laine, T. Aila, *A Style-Based Generator Architecture for Generative
   Adversarial Networks*, CVPR 2019. Uz rad je objavljen skup FFHQ.
10. A. Radford i sar., *Learning Transferable Visual Models From Natural Language Supervision*,
    ICML 2021. Težine: Hugging Face, `openai/clip-vit-large-patch14`.
11. *140k Real and Fake Faces*, Kaggle (`xhlulu/140k-real-and-fake-faces`); korištena kopija:
    Hugging Face, `TheKernel01/140k-Real-and-Fake-Faces`.

<!-- pagebreak -->

## Dodatak A — reprodukcija

```
export MPVI_DATA=/putanja/do/podataka
export MPVI_CKPT=/putanja/do/tezina

python -m src.analiza_m1          # analiza skupa
python -m src.priprema            # ujednacavanje, podjela, indeks
python -m src.pakovanje           # sve slike u jedan fajl

# E1
python -m src.eksperiment --ime m2_mali_cnn --model mali_cnn --velicina 128 --epohe 8 --n-po-klasi 21000 --amp
python -m src.eksperiment --ime m2_resnet18 --model resnet18 --epohe 5 --n-po-klasi 21000 --amp

# E2
python -m src.eksperiment --ime final_resnet18 --model resnet18 --epohe 8 --n-po-klasi 21000
python -m src.eksperiment --ime final_efficientnet_b0 --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24

# E3
python -m src.eksperiment --ime m3_insight    --trening insight    --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m3_inpainting --trening inpainting --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m3_text2img   --trening text2img   --epohe 6 --n-po-klasi 16301

# E4
python -m src.eksperiment --ime m4_bez_insight    --trening inpainting text2img --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m4_bez_inpainting --trening insight text2img    --epohe 6 --n-po-klasi 16301
python -m src.eksperiment --ime m4_bez_text2img   --trening insight inpainting  --epohe 6 --n-po-klasi 16301
python -m src.matrica             # matrica 3x3, krive ucenja, graf za E4

# E3 i E4 sa sjemenima 43 i 44: iste komande uz --seed i novo ime, npr.
python -m src.eksperiment --ime m3_insight_s43 --trening insight --epohe 6 --n-po-klasi 16301 --seed 43
# svih 12 pokretanja na Colabu: notebooks/colab_sjemena.ipynb; tabela: results/sjemena.md

# E7 (prije E6, jer test otpornosti ucitava i ovaj model)
python -m src.eksperiment --ime m7_efficientnet_b0_obrada --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24 --obrada

# E5, E2 grafovi i E6
python -m src.evaluacija
python -m src.gradcam_m3          # omjer paznje na izmijenjenom dijelu
python -m src.otpornost

# E8 (podaci: test i validation dio skupa 140k Real and Fake Faces u $MPVI_DATA/gan140k/raw/)
python -m src.gan_priprema        # provjera formata, podjela, paket
python -m src.gan_test            # svi modeli na GAN licima

# E9 (a) GAN porodica u treningu
python -m src.eksperiment --ime m9_bez_insight_gan    --trening inpainting text2img --epohe 6 --n-po-klasi 16301 --gan
python -m src.eksperiment --ime m9_bez_inpainting_gan --trening insight text2img    --epohe 6 --n-po-klasi 16301 --gan
python -m src.eksperiment --ime m9_bez_text2img_gan   --trening insight inpainting  --epohe 6 --n-po-klasi 16301 --gan
python -m src.eksperiment --ime m9_efficientnet_b0_gan --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24 --gan
python -m src.gradcam_gan         # Grad-CAM na GAN licima

# E9 (b) CLIP osobine + linearni klasifikator (tezine u $MPVI_CKPT/clip-vit-large-patch14/)
python -m src.clip_sonda

# demo
python -m app.demo

# pregled cijelog lanca: problem, nalaz i sljedeci korak za svaki eksperiment
python -m src.pipeline
python -m src.pipeline --dijagram   # slike pipeline.png i m9_poredjenje.png
```

Oba modela iz E1 trenirana su s mješovitom preciznošću (`--amp`), prije nego što smo izmjerili da je na našoj kartici sporija; svi ostali eksperimenti su u FP32.
