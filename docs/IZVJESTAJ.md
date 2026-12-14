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
- C5 — izgraditi demo aplikaciju.

Iz ciljeva slijede četiri istraživačka pitanja:

- **P1.** Koliko dobro detektor razlikuje stvarna od lažnih lica kada su u testu iste metode
  lažiranja kao u treningu?
- **P2.** Koliko detektor gubi na metodama lažiranja koje nije vidio tokom treninga?
- **P3.** Da li trening na više metoda smanjuje taj gubitak?
- **P4.** Na koje dijelove slike detektor obraća pažnju?

### 1.3 Doprinos

- Analiza skupa DeepFakeFace koja otkriva tri prečice (format slike, razvlačenje, dijeljene
  pozadine) i postupak pripreme koji ih uklanja.
- Matrica unakrsne generalizacije 3 × 3 i eksperiment „trening na dvije metode, test na
  trećoj".
- Poređenje tri modela: mala mreža od nule, ResNet-18 i EfficientNet-B0.
- Grad-CAM analiza i test otpornosti na JPEG kompresiju i smanjivanje slike, te trening uz
  nasumičnu obradu koji tu otpornost popravlja.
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

Svi modeli imaju jedan izlaz (logit); vjerovatnoća da je slika lažna je sigmoid tog izlaza.
Normalizacija ulaza (srednja vrijednost i standardna devijacija ImageNeta) dio je modela, pa
model prima slike u opsegu [0, 1] — tako Grad-CAM i test otpornosti rade nad stvarnim
pikselima.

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

U E3 i E4 svaka metoda ima isti broj slika za trening (16.301 stvarnih i 16.301 lažnih,
koliko ima insight slika nakon uklanjanja curenja), da bi rezultati bili uporedivi.

### 4.5 Implementacija i hardver

Kod je napisan u Pythonu s bibliotekom PyTorch 2.7 i torchvision 0.22. Treniranje je rađeno na
grafičkoj kartici NVIDIA GTX 1650 SUPER (4 GB) uz 16 GB radne memorije. Skup je smješten na
tvrdom disku koji nasumično čita samo 67 fajlova u sekundi, pa smo sve slike spakovali u
jedan fajl od 3,34 GB koji operativni sistem nakon prvog čitanja drži u memoriji. Svi
eksperimenti se pokreću jednom komandom s fiksnim sjemenom (dodatak A).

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
naspram 0,957). Isti izbor daje i validacija (najbolji AUC 0,9957 naspram 0,9874).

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

### 5.5 Na šta detektor gleda — Grad-CAM (E5)

Grad-CAM (Selvaraju i sar., 2017) pravi toplotnu mapu dijelova slike koji najviše povećavaju
ocjenu „lažno". Uzima se izlaz posljednjeg konvolucijskog sloja, računa gradijent izlaza
modela po njemu, svaki kanal se oteža prosjekom svog gradijenta, kanali se saberu i zadrže se
samo pozitivne vrijednosti.

![Grad-CAM finalnog modela za četiri osobe iz testa: stvarna fotografija i njene tri lažne verzije. Zeleni naslov je tačna odluka, crveni pogrešna.](../results/eval_gradcam.png)

Na slici 7 finalni model je tačan u svih 16 primjera, a kod lažnih slika pažnju usmjerava na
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

### 5.8 Demo aplikacija

Aplikacija (Gradio, `app/demo.py`) koristi finalni model EfficientNet-B0. Prima sliku lica,
priprema je istim postupkom kao u treningu i prikazuje ocjenu „stvarno / lažno" s
vjerovatnoćom i Grad-CAM mapu. Primjeri u aplikaciji su iz test skupa, koji model nije vidio.
Uz svaku ocjenu aplikacija navodi ograničenje utvrđeno u E3: za slike iz drugih generatora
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

### 6.2 Šta nije uspjelo i šta smo naučili

- **Mala mreža od nule** nije naučila skoro ništa. Mogući razlozi su premala rezolucija (128 × 128
  briše sitne tragove), premalo podataka za učenje od nule i to što zamjena lica zahvata mali
  dio slike. Koji je razlog presudan nismo provjerili.
- **Pretpostavka da je trening spor zbog tvrdog diska bila je pogrešna.** Pakovanje slika u
  jedan fajl je pomoglo pri učitavanju, ali je mjerenje pokazalo da je pravo usko grlo bila
  mješovita preciznost, koja je na kartici bez tenzorskih jezgara skoro četiri puta sporija.
- **Skup koji izgleda ispravno nije bio ispravan.** Bez analize iz poglavlja 3 rezultati bi
  vjerovatno bili precijenjeni, a da se to ne bi vidjelo na testu. Koliko, nismo mjerili.

### 6.3 Ograničenja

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
- Svaki eksperiment je pokrenut jednom (jedno sjeme), pa nemamo procjenu varijabilnosti.

### 6.4 Etička pitanja

Lažna lica se koriste za lažne profile, prevare i dezinformacije, i to je razlog zbog kojeg se
detektori uopšte prave. I sam rad na detekciji ipak otvara nekoliko pitanja.

- **Dvostruka namjena.** Analiza onoga po čemu detektor prepoznaje lažnu sliku (npr. nesklad
  ruba kod zamjene lica, poglavlje 6.1) može pomoći i pri pravljenju lažnih slika koje taj trag
  nemaju. To važi za svaki javno objavljen detektor, pa i za ovaj.
- **Lažna sigurnost.** Detektor koji na poznatim metodama ima AUC blizu 1 na nepoznatoj metodi
  može pasti i ispod nasumičnog (E3, 0,348). Ocjena „stvarno" zato ne znači da je slika stvarna
  i ne smije se koristiti kao dokaz. Demo aplikacija uz svaku ocjenu navodi to ograničenje
  (poglavlje 5.8).
- **Podaci i pristanak.** Stvarne slike u DeepFakeFace su iz skupa IMDB-WIKI, odnosno
  fotografije poznatih osoba s IMDb-a i Wikipedije, a lažne slike su napravljene od njih. Te
  osobe nisu dale pristanak da se njihova lica koriste za lažne slike ni za trening detektora.
  Skup koristimo samo za istraživanje: ne pravimo nove lažne slike, a u repozitoriju su samo
  primjeri iz javnog skupa.
- **Pristrasnost.** Demografski sastav skupa (pol, starost, boja kože) nismo provjerili.
  Poznate osobe nisu reprezentativan uzorak ljudi, pa detektor može raditi lošije za neke
  grupe; to nismo mjerili.

## 7. Zaključak

**P1 — poznate metode.** Kad su u testu iste metode kao u treningu, detektor radi odlično:
finalni model EfficientNet-B0 ima AUC 0,982 na zamjeni lica, 0,998 na inpaintingu i 0,999 na
generisanim licima. Uslov za to bio je transfer learning — mala mreža od nule nije naučila
ništa.

**P2 — nepoznate metode.** Detektor treniran na jednoj metodi na nepoznatoj uglavnom jako gubi:
AUC pada na 0,35–0,72, a 0,348 je jasno ispod nasumičnog. Prenos radi
samo između metoda iz iste porodice generatora (inpainting → text2img, 0,989).

**P3 — više metoda u treningu.** Ne pomaže onoliko koliko smo očekivali. Model treniran na dvije
metode na trećoj ima AUC između rezultata dva pojedinačna detektora (0,606 na zamjeni lica,
0,643 na inpaintingu, 0,948 na generisanim licima) i ni u jednom slučaju ne nadmašuje
najbolji od njih. Miješanje štiti od najgoreg slučaja, ali ne rješava generalizaciju.

**P4 — na šta detektor gleda.** Detektor zamjene lica gleda zalijepljeno lice, inpainting
detektor izmijenjeni dio gleda manje izraženo, a finalni model, koji je vidio sve
tri metode, najizraženije gleda samo izmijenjeno lice.

Uz to, detektor treniran bez obrade nije otporan na obradu kakvu radi društvena mreža: AUC
finalnog modela pada sa 0,98–1,00 na 0,64–0,72. Trening uz nasumičnu obradu to podiže na
0,83–0,99, uz mali gubitak na neobrađenim slikama (zamjena lica 0,982 → 0,962). Generalizaciju
na nepoznate metode taj eksperiment nije mjerio.

Glavna poruka rada je da **visok rezultat na testu ne znači da detektor radi u praksi**.
Detektor treba testirati na metodama koje nije vidio i na obrađenim slikama — inače daje
lažnu sigurnost. Isto važi i za podatke: skup koji izgleda ispravno imao je tri prečice koje bi
rezultate mogle učiniti boljim nego što jesu.

**Budući rad.** Izrezivanje lica detektorom lica prije klasifikacije, kako bi model gledao
samo lice; test otpornosti na obrade koje model nije vidio u treningu; provjera da li trening
uz obradu pomaže i na nepoznatim metodama; opšte osobine iz velikih modela (npr. CLIP) umjesto
dotreniranja; detekcija anomalija, odnosno model naučen samo na stvarnim licima (npr. autoenkoder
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

# E7 (prije E6, jer test otpornosti ucitava i ovaj model)
python -m src.eksperiment --ime m7_efficientnet_b0_obrada --model efficientnet_b0 --epohe 6 --n-po-klasi 21000 --batch 24 --obrada

# E5, E2 grafovi i E6
python -m src.evaluacija
python -m src.gradcam_m3          # omjer paznje na izmijenjenom dijelu
python -m src.otpornost

# demo
python -m app.demo
```

Oba modela iz E1 trenirana su s mješovitom preciznošću (`--amp`), prije nego što smo izmjerili da je na našoj kartici sporija; svi ostali eksperimenti su u FP32.
