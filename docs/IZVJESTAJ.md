# Detekcija deepfake lica i generalizacija na nepoznate metode lažiranja

Projektni izvještaj · Metode i primjena vještačke inteligencije (ETF RII MPVI 5970)

Elektrotehnički fakultet Univerziteta u Sarajevu · akademska 2026/2027.

Tim: Abdullah Išerić, Nedim Kalajdžija, Benjamin Hadžihasanović, Tarik Čaluk

<!-- pagebreak -->

## Sažetak

U ovom radu smo napravili detektor lažnih lica i provjerili koliko dobro radi na metodama
lažiranja koje nije vidio u treningu. Koristili smo javni skup DeepFakeFace sa 120.000 slika:
četvrtina su stvarna lica, a ostalo su zamjena lica, inpainting i potpuno generisana lica. Prije
treninga smo u podacima našli tri razlike koje bi modelu odale odgovor. Na primjer, 75% slika sa
zamjenom lica za pozadinu koristi stvarnu fotografiju druge osobe iz istog skupa. Te razlike smo
pripremom podataka uklonili koliko je bilo moguće.

Najbolji je bio EfficientNet-B0, prethodno treniran na ImageNetu. Na poznatim metodama ima ROC-AUC
od 0,982 do 0,999, dok mala mreža trenirana od nule nije prepoznala zamjenu lica i inpainting. Na
nepoznatim metodama je slika potpuno drugačija. Model treniran na jednoj metodi na drugima
uglavnom pada na 0,35 do 0,72, a jedini izuzetak je prenos s inpaintinga na generisana lica
(0,989), vjerovatno jer obje metode koriste Stable Diffusion. Ni trening na dvije metode nije nadmašio model
treniran samo na boljoj od njih. Grad-CAM mape pokazuju da finalni model najviše gleda izmijenjeno lice.

Kada se slike smanje i kompresuju, AUC finalnog modela pada na 0,64 do 0,72, a s istom obradom u
treningu raste na 0,83 do 0,99. Na licima koja je napravio StyleGAN svih 11 modela ima između 0,49
i 0,62. Dodavanje GAN slika u trening riješilo je samo GAN slike (0,9996), a na ostalim nepoznatim
metodama skoro ništa nije promijenilo. Više su pomogle osobine iz modela CLIP s linearnim
klasifikatorom: na zamjeni lica i inpaintingu, kada nisu bili u treningu, dobili smo 0,872 i 0,940
umjesto 0,606 i 0,643. Na poznatim metodama taj pristup je nešto slabiji, pa je problem
generalizacije ublažen, ali nije riješen.

## 1. Uvod

### 1.1 Problem

Alati za zamjenu lica i generisanje slika danas su dostupni skoro svakome, a lažne slike se
koriste za prevare i širenje dezinformacija. Ljudi ih teško prepoznaju: u istraživanju iz 2022.
godine 315 ispitanika je stvarna i generisana lica razlikovalo s tačnošću od 48,2%, otprilike kao
da pogađaju [4]. Zato je potreban automatski detektor. Problem je što se stalno pojavljuju novi
načini lažiranja, a detektor uči samo iz primjera koje je dobio. Ako na poznatim metodama radi
skoro bez greške, a na novoj pogađa, korisniku daje lažnu sigurnost.

### 1.2 Ciljevi i istraživačka pitanja

Projekat smo podijelili na šest ciljeva:

- **C1.** Razviti detektor stvarnih i lažnih lica zasnovan na dubokom učenju.
- **C2.** Izmjeriti koliko detektor generalizuje na metode lažiranja koje nije vidio.
- **C3.** Isprobati načine da se generalizacija poboljša.
- **C4.** Objasniti na šta se detektor oslanja (Grad-CAM).
- **C5.** Provjeriti i poboljšati otpornost detektora na obradu slike (kompresiju i smanjivanje).
- **C6.** Izgraditi demo aplikaciju.

Iz njih smo izveli šest pitanja na koja odgovaramo u zaključku:

- **P1.** Koliko dobro detektor razlikuje stvarna i lažna lica kada su lažna napravljena istim
  metodama kao u treningu?
- **P2.** Koliko su rezultati slabiji na metodama koje detektor nije vidio u treningu?
- **P3.** Da li pomaže ako se detektor trenira na više metoda lažiranja?
- **P4.** Gleda li detektor dio slike koji je zaista izmijenjen ili nešto drugo, npr. pozadinu?
- **P5.** Prepoznaje li detektor lica iz potpuno druge vrste generatora (GAN) i može li se to
  poboljšati?
- **P6.** Koliko na detektor utiču kompresija i smanjivanje slike?

### 1.3 Šta smo uradili

Prvo smo pregledali skup DeepFakeFace, našli tri razlike koje bi modelu mogle odati odgovor i
napravili pripremu koja većinu njih uklanja. Zatim smo uporedili malu mrežu, ResNet-18 i
EfficientNet-B0. Generalizaciju smo mjerili tako što smo modele trenirali na jednoj ili dvije
metode, a testirali na onima koje nisu vidjeli.

Kako su rezultati otvarali nova pitanja, dodavali smo i nove eksperimente. Pomoću Grad-CAM mapa
smo provjerili gdje modeli gledaju, a onda i šta se dešava kada se slika kompresuje ili smanji.
Kada se pokazalo da tada rezultat jako padne, dio slika smo na isti način obradili i u treningu.
Na kraju smo sve modele testirali na licima iz StyleGAN-a i isprobali dva načina da se
generalizacija popravi. Napravili smo i demo aplikaciju, a komande za ponavljanje eksperimenata su
u dodatku A.

## 2. Srodni radovi

Slaba generalizacija detektora poznata je i iz ranijih radova. Li i sar. [3] navode da većina
detektora dobro radi na metodama koje je vidjela, a znatno slabije na novim. Zato njihov Face
X-ray ne traži tragove određene metode, nego granicu na kojoj je lice uklopljeno u drugu sliku.

Wang i sar. [12] su detektor trenirali na slikama samo jednog GAN modela. Uz zamućenje i JPEG
kompresiju u treningu, prepoznavao je i slike drugih generatora. Ojha i sar. [5] su kasnije
pokazali da takvi detektori zakazuju na novijim vrstama generatora, npr. na difuzionim modelima, i
predložili korištenje osobina iz velikog, unaprijed naučenog modela. Obje ideje smo isprobali na
našim podacima (poglavlja 5.7 i 5.9).

Najbliži nam je rad Song i sar. [9], u kojem je predstavljen skup DeepFakeFace. Autori su na njemu
testirali postojeći detektor RECCE, koji je i na najlakšoj metodi imao tek oko 59% tačnosti. Mi
smo na istom skupu trenirali vlastite modele, a prije toga smo provjerili same podatke.

## 3. Podaci

### 3.1 Skup DeepFakeFace

Skup DeepFakeFace [9] preuzeli smo s platforme Hugging Face (`OpenRL/DeepFakeFace`). Ima 5,06 GB i
sastoji se od četiri jednaka dijela, koje prikazuje tabela 1. Stvarne slike su iz skupa IMDB-WIKI
[7]. Svaka od 30.000 osoba ima tačno jednu stvarnu fotografiju, a ime fajla (ID osobe, datum
rođenja i godina fotografije) isto je u sva četiri dijela. Zahvaljujući tome za svaku lažnu sliku
znamo kojoj osobi pripada.

Tabela: Sastav skupa DeepFakeFace

| Dio | Slika | Sadržaj |
|---|---:|---|
| `wiki` | 30.000 | stvarna lica iz skupa IMDB-WIKI |
| `insight` | 30.000 | zamjena lica alatom InsightFace |
| `inpainting` | 30.000 | lice prepravljeno modelom Stable Diffusion Inpainting |
| `text2img` | 30.000 | lice generisano modelom Stable Diffusion 1.5 iz teksta |

### 3.2 Analiza podataka

Prije treninga smo provjerili razlikuju li se stvarne i lažne slike po nečemu što nema veze s
lažiranjem. Model koji nađe takvu prečicu imao bi odličan rezultat na testu, a ne bi naučio ništa
korisno. Našli smo tri.

Prva je format slike. Sve lažne slike su dimenzija 512 × 512 i u RGB formatu. Stvarne su
različitih dimenzija, najčešće širine od 300 do 500 piksela. Uspravnih je 21.993, položenih 6.110, a
kvadratnih samo 1.897. Razlikuju se i po modu boja (RGB 26.445, sivo 2.840, RGBA 664, ostalo 51).
Modelu bi bilo dovoljno da nauči da je kvadratna slika lažna.

Druga je razvlačenje. Inpainting slike su napravljene od stvarne fotografije iste osobe koja je
razvučena na 512 × 512 bez čuvanja proporcija, što se vidi na slici 1. Izobličeno lice tako samo
po sebi odaje lažnu sliku.

![Primjeri iz četiri dijela skupa. Inpainting zadržava izvornu fotografiju, ali razvučenu, kod insight slike je lice osobe zalijepljeno na fotografiju nekog drugog, a text2img je potpuno generisan.](../results/m1_primjeri.png)

Treću je bilo teže primijetiti. Pregledajući slike vidjeli smo da insight slike za podlogu koriste
fotografiju druge osobe. Da bismo provjerili odakle su te podloge, za svaku sliku smo izračunali
perceptualni heš (dHash, 64 bita). Slika se smanji na 9 × 8 piksela u nijansama sive, a zatim se
za svaki par susjednih piksela zapiše je li desni svjetliji. Slične slike dobiju slične heševe, a
razlika se mjeri brojem različitih bitova.

Tabela: Udaljenost insight slika do najbliže stvarne fotografije u skupu

| Uzorak | Medijan udaljenosti | Udio do 6 bita |
|---|---:|---:|
| 1.000 insight slika | 1 bit | 76,9% |
| 300 text2img slika (kontrola) | 13 bita | 0% |

Kao kontrola su poslužile text2img slike, koje nemaju podlogu (tabela 2). Na cijelom skupu 22.445
od 30.000 insight slika (75%) ima podlogu među stvarnim fotografijama, a na uzorku od 1.000 slika
to nijednom nije bila fotografija iste osobe. Ista fotografija se zato pojavljuje dvaput: kao
stvarna slika jedne osobe i kao pozadina lažne slike druge. Ako jedna završi u treningu, a druga u
testu, model može prepoznati pozadinu koju je već vidio. Obična podjela po osobama to ne sprečava.

Pretpostavili smo i da su crno-bijele fotografije samo među stvarnima, ali to nije bilo tačno. Na
uzorku od 3.000 slika po dijelu crno-bijelih ima 15,7% među stvarnima, 15,2% u insight, 16,6% u
inpainting i 13,6% u text2img dijelu. Zato ih nismo izbacivali. Da smo ih izbacili samo iz
stvarnih, sami bismo napravili novu prečicu.

### 3.3 Priprema

Sve slike smo prebacili u RGB. Stvarne smo zatim razvukli na 512 × 512 bez čuvanja proporcija,
isto kao što su razvučene inpainting slike i podloge insight slika. Nakon toga smo sve slike
smanjili na 256 × 256 i sačuvali kao JPEG kvaliteta 95.

Podatke smo podijelili po osobama, u omjeru 70:15:15 za trening, validaciju i test (sjeme 42).
Stvarna fotografija i njena inpainting verzija su tako uvijek u istom skupu. Insight sliku smo
zadržali samo ako su osoba na slici i osoba s podloge u istom skupu, pa smo izbacili 10.399 slika.
Konačan broj slika je u tabeli 3.

Tabela: Broj slika nakon pripreme

| | trening | validacija | test |
|---|---:|---:|---:|
| `wiki` (stvarne) | 21.000 | 4.500 | 4.500 |
| `insight` | 16.301 | 1.634 | 1.666 |
| `inpainting` | 21.000 | 4.500 | 4.500 |
| `text2img` | 21.000 | 4.500 | 4.500 |

Ovim nismo uklonili baš sve razlike. Slike iz dijela text2img su generisane kao kvadrat i nisu
razvučene, pa se po geometriji i dalje mogu razlikovati. Insight i inpainting slike su zbog načina
nastanka prošle jedan ciklus JPEG kompresije više od stvarnih. Ponovno čuvanje svih slika istim
kvalitetom tu razliku smanjuje, ali je ne briše, a broj ciklusa nismo mjerili. Nismo provjeravali
ni podloge iznad praga od 6 bita. Na uzorku je do 6 bita 76,9% slika, a do 10 bita 80,8%.

### 3.4 GAN lica

Za provjeru na potpuno drugoj vrsti generatora uzeli smo dio skupa 140k Real and Fake Faces [11].
Stvarna lica u njemu su iz skupa FFHQ, koji je objavljen uz StyleGAN [2], a lažna je generisao
StyleGAN. Slike su već 256 × 256 u JPEG formatu, pa ih nismo ponovo kompresovali. Koristili smo
samo testni i validacijski dio, ukupno 40.000 slika (1,15 GB). Testni dio je i kod nas test, a
validacijski smo podijelili u omjeru 80:20 na trening i validaciju (sjeme 42), kao u tabeli 4.

Tabela: Podjela GAN skupa

| | trening | validacija | test |
|---|---:|---:|---:|
| `ffhq` (stvarne) | 8.000 | 2.000 | 10.000 |
| `stylegan` | 8.000 | 2.000 | 10.000 |

I ovdje smo prvo tražili prečice. Stvarne i lažne slike imaju iste JPEG tabele kvantizacije i isto
poduzorkovanje boja, a prosječna veličina fajla je skoro ista (28.930 i 28.387 bajta). Nijedna
slika se ne ponavlja između dijelova. Stvarna lica su ipak drugačije fotografije od onih u skupu
DeepFakeFace, pa StyleGAN lica uvijek poredimo s FFHQ licima.

## 4. Metodologija

### 4.1 Modeli

Poredili smo tri modela iz tabele 5. Svaki ima jedan izlaz, iz kojeg se sigmoidom dobije
vjerovatnoća da je slika lažna.

Tabela: Modeli

| Model | Parametara | Inicijalizacija | Ulaz |
|---|---:|---|---|
| mala konvolucijska mreža | 1,17 M | nasumična (od nule) | 128 × 128 |
| ResNet-18 | 11,18 M | ImageNet | 224 × 224 |
| EfficientNet-B0 | 4,01 M | ImageNet | 224 × 224 |

Mala mreža nam je polazna tačka i pokazuje šta se može naučiti bez prethodnog znanja. Ima četiri
bloka sa 32, 64, 128 i 256 kanala. U svakom su dvije konvolucije 3 × 3 s normalizacijom i ReLU, pa
sažimanje 2 × 2. Na kraju su globalno usrednjavanje i jedan izlaz.

ResNet-18 [1] i EfficientNet-B0 [10] su već naučeni na ImageNetu. Posljednji sloj sa 1.000 klasa
smo zamijenili slojem s jednim izlazom, a zatim smo dotrenirali cijelu mrežu. Nama je glavno
pitanje bila generalizacija, a ne arhitektura, pa smo tražili poznate mreže koje mogu stati na
karticu s 4 GB memorije. ResNet-18 se trenira brzo, pa smo s njim uradili svih šest treninga u E3
i E4. EfficientNet-B0 ima skoro tri puta manje parametara, pa se na njemu vidi treba li za ovaj
zadatak uopšte veća mreža. Druge mreže nismo testirali i ne tvrdimo da bi bile lošije.

U posljednjem eksperimentu koristimo i CLIP ViT-L/14 [6], model naučen na 400 miliona parova slika
i teksta (težine `openai/clip-vit-large-patch14`). Po uzoru na Ojha i sar. [5] nismo ga
dotrenirali. Iz sredine svake slike uzeli smo isječak 224 × 224, bez smanjivanja da se ne izgube
sitni tragovi, i iz njega dobili vektor od 768 osobina. Na tim osobinama smo trenirali samo
logističku regresiju. Jačinu regularizacije smo birali po AUC-u na validaciji, između vrijednosti
C = 0,1, 1, 10 i 100.

### 4.2 Trening

Postavke treninga su u tabeli 6. U svakom treningu je bilo jednako stvarnih i lažnih slika.
Vertikalno okretanje i rotacije nismo koristili, jer lice naopačke nije realan ulaz.

Tabela: Postavke treninga

| Postavka | Vrijednost |
|---|---|
| Funkcija gubitka | binarna unakrsna entropija |
| Optimizator | AdamW, raspad težina 0,0001 |
| Stopa učenja | 0,001 za malu mrežu, 0,0003 za ostale, uz kosinusno opadanje |
| Veličina batcha | 64, a za EfficientNet-B0 24 zbog 4 GB memorije |
| Augmentacija | nasumični isječak 224 × 224 iz 256 × 256 (mala mreža 128 iz 146) i horizontalno ogledanje |
| Izbor epohe | najveći ROC-AUC na validaciji |

Mješovitu preciznost (FP16) koriste samo modeli iz E1. Kasnije smo je isključili, jer je na našoj
kartici GTX 1650 SUPER bila sporija. S njom kartica obradi 67 slika u sekundi, a bez nje 255. U
stvarnom treningu to je oko 60 naspram 235.

Kada smo mjerili generalizaciju, u validaciji su bile samo stvarne slike i metode iz treninga.
Nepoznatu metodu model prvi put vidi tek u testu, pa nije mogla uticati ni na izbor epohe.

### 4.3 Metrike

Glavna metrika je ROC-AUC. Ona govori kolika je vjerovatnoća da nasumično izabrana lažna slika
dobije veću ocjenu od nasumično izabrane stvarne, i ne zavisi od praga odluke. Vrijednost 0,5
znači pogađanje, a ispod 0,5 da model stvarne i lažne slike rangira obrnuto. Računali smo i
tačnost, F1, preciznost i odziv na pragu 0,5.

Svaku metodu smo testirali posebno, uvijek s istih 4.500 stvarnih slika. Za insight zato imamo
1.666 lažnih naspram 4.500 stvarnih slika. To malo spušta F1 i podiže tačnost, ali na AUC ne
utiče.

### 4.4 Eksperimenti

Uradili smo devet eksperimenata, koje prikazuje tabela 7.

Tabela: Pregled eksperimenata

| | Eksperiment | Trening | Pitanje |
|---|---|---|---|
| E1 | bazni model naspram transfer learninga | sve tri metode | P1 |
| E2 | finalni modeli: ResNet-18 i EfficientNet-B0 | sve tri metode | P1 |
| E3 | unakrsna generalizacija, matrica 3 × 3 | jedna metoda | P2 |
| E4 | trening na dvije metode, test na trećoj | dvije metode | P3 |
| E5 | Grad-CAM | – | P4 |
| E6 | otpornost na JPEG i smanjivanje | – | P6 |
| E7 | trening uz nasumičnu obradu slike | sve tri metode | P6 |
| E8 | test na GAN licima | modeli iz E1–E7 | P5 |
| E9 | načini da se popravi generalizacija: GAN u treningu, CLIP osobine | dvije ili tri metode + GAN | P5 |

Na slikama i u repozitoriju koriste se oznake faza: E1 je M2, E2 i E4 su M4, E3 je M3, E5 i E6 su
M5, a E7, E8 i E9 su M7, M8 i M9.

Eksperimenti se nadovezuju jedan na drugi, pa je rezultat jednog često razlog za sljedeći (slika
2). Usput su se pojavila dva problema. Slabu otpornost na obradu slike iz E6 popravili smo u E7, a
slabu generalizaciju iz E3 djelimično u E9.

![Tok projekta s rezultatom svakog koraka. Narandžasto su označeni koraci u kojima smo našli problem, plavo rješenja, a tamnosivo pokušaj koji nije pomogao.](../results/pipeline.png)

Da bi rezultati E3 i E4 bili uporedivi, svaki model je treniran na 16.301 stvarnoj i isto toliko
lažnih slika. Toliko insight slika nam je ostalo nakon pripreme.

### 4.5 Implementacija i hardver

Kod je pisan u Pythonu, s bibliotekama PyTorch 2.7 i torchvision 0.22. Za E9 smo koristili još
scikit-learn i Transformers. Modele smo trenirali na kartici NVIDIA GTX 1650 SUPER s 4 GB, na
računaru sa 16 GB radne memorije. Samo smo ponavljanja E3 i E4 s drugim sjemenima uradili na
Google Colabu (Tesla T4).

Skup nam je bio na tvrdom disku, koji nasumično čita samo 67 fajlova u sekundi. Zato smo sve slike
spakovali u jedan fajl od 3,34 GB, koji nakon prvog čitanja ostaje u memoriji. Svaki eksperiment
se pokreće jednom komandom, a osnovno sjeme je 42 (dodatak A).

## 5. Rezultati

### 5.1 Bazni model i transfer learning (E1)

Prvo smo htjeli vidjeti je li za ovaj zadatak dovoljna mala mreža trenirana od nule. Iz tabele 8
se vidi da nije.

Tabela: Poređenje male mreže i modela ResNet-18 (ROC-AUC, trening na sve tri metode)

| Model | insight | inpainting | text2img |
|---|---:|---:|---:|
| mala mreža od nule, 128 × 128, 8 epoha | 0,493 | 0,536 | 0,813 |
| ResNet-18 (ImageNet), 224 × 224, 5 epoha | **0,948** | **0,980** | **0,997** |

Gubitak male mreže je cijelo vrijeme bio oko 0,687, a nasumično pogađanje daje ln 2 ≈ 0,693. Na
zamjeni lica i inpaintingu praktično pogađa, a donekle prepoznaje samo potpuno generisane slike.
ResNet-18 na istim podacima prepoznaje sve tri metode, pa smo dalje koristili samo mreže koje su
prethodno trenirane na ImageNetu.

Tokom ovog treninga vidjeli smo i zašto tačnost nije dovoljna kao mjera. U trećoj epohi je tačnost
modela ResNet-18 na validaciji pala sa 0,867 na 0,694, a AUC samo sa 0,940 na 0,926. Model je i
dalje dobro razdvajao slike, ali mu prag od 0,5 više nije odgovarao.

### 5.2 Finalni modeli (E2)

Za finalni model smo ResNet-18 i EfficientNet-B0 trenirali na sve tri metode, s 21.000 stvarnih i
21.000 lažnih slika. ResNet-18 je treniran osam epoha (29 minuta), a EfficientNet-B0 šest (32
minute). Kod oba je najbolja bila posljednja epoha.

Tabela: Finalni modeli na testnom skupu (tačnost, F1 i odziv su za prag 0,5)

| Model | Metoda | ROC-AUC | Tačnost | F1 | Odziv |
|---|---|---:|---:|---:|---:|
| ResNet-18 | insight | 0,957 | 0,910 | 0,823 | 0,774 |
| ResNet-18 | inpainting | 0,990 | 0,950 | 0,949 | 0,939 |
| ResNet-18 | text2img | 0,999 | 0,977 | 0,977 | 0,993 |
| **EfficientNet-B0** | insight | **0,982** | **0,938** | **0,881** | **0,852** |
| **EfficientNet-B0** | inpainting | **0,998** | **0,976** | **0,976** | **0,983** |
| **EfficientNet-B0** | text2img | **0,999** | **0,984** | **0,984** | **0,998** |

![ROC krive finalnih modela za svaku metodu lažiranja.](../results/eval_roc.png)

EfficientNet-B0 je bolji na zamjeni lica i inpaintingu, a na generisanim licima su skoro isti
(tabela 9 i slika 3). Najveća razlika je na zamjeni lica, 0,982 naspram 0,957. Bolji je bio i na
validaciji (0,9957 naspram 0,9874), a ima 4,0 M parametara naspram 11,2 M. Zato smo njega izabrali
kao finalni model i koristili ga za Grad-CAM, test otpornosti i demo aplikaciju. Na jako obrađenim
slikama je, međutim, ResNet-18 uglavnom nešto bolji (poglavlje 5.6).

![Matrice konfuzije finalnog modela (EfficientNet-B0) na pragu 0,5.](../results/eval_konfuzija.png)

Slika 4 pokazuje gdje finalni model griješi. Od 4.500 stvarnih slika 135 je označio kao lažne
(3,0%). Propustio je samo 9 od 4.500 generisanih i 78 inpainting slika, ali čak 247 od 1.666 slika
sa zamjenom lica (14,8%). To ima smisla, jer se kod zamjene mijenja samo mali dio slike.

### 5.3 Generalizacija na nepoznate metode (E3)

U ovom eksperimentu smo ResNet-18 trenirali tri puta, svaki put na samo jednoj metodi, i svaki
model testirali na sve tri. Rezultati su u tabeli 10 i na slici 5.

Tabela: Modeli trenirani na jednoj metodi (ROC-AUC, podebljana je metoda iz treninga)

| trenirano \ testirano | insight | inpainting | text2img | prosjek nepoznatih |
|---|---:|---:|---:|---:|
| insight | **0,966** | 0,511 | 0,348 | 0,429 |
| inpainting | 0,651 | **0,996** | 0,989 | 0,820 |
| text2img | 0,485 | 0,715 | **1,000** | 0,600 |

![Matrica unakrsne generalizacije. Na dijagonali je metoda iz treninga, a ostala polja su nepoznate metode.](../results/m3_matrica.png)

Na metodi iz treninga svaki model je skoro bez greške (od 0,966 do 1,000). Na ostalima rezultat
uglavnom pada. Model treniran na zamjeni lica na inpaintingu samo pogađa (0,511), a isto važi i za
model treniran na generisanim slikama kada dobije zamjenu lica (0,485).

Najviše nas je iznenadilo 0,348, što je lošije od pogađanja. Model treniran na zamjeni lica
generisana lica češće smatra stvarnim nego prave fotografije. Sličnu pojavu opisuju Ojha i sar.
[5]: detektor nauči prepoznati tragove lažiranja koje je vidio, a sve ostalo svrstava u stvarne
slike.

Između inpaintinga i generisanih slika prenos postoji, ali nije isti u oba smjera. Model treniran
na inpaintingu prepoznaje text2img s 0,989, a obrnuto je 0,715. Obje metode koriste Stable
Diffusion, dok je InsightFace drugačija tehnologija, pa između nje i ostalih nema upotrebljivog
prenosa. Najbolje generalizuje model treniran na inpaintingu, s prosjekom 0,820 na nepoznatim
metodama.

![Krive učenja: AUC na validaciji po epohama.](../results/krive_ucenja.png)

Slika 6 pokazuje da mala mreža nije napredovala ni s više epoha, dok su ostali modeli već nakon
prve bili iznad 0,9.

### 5.4 Trening na dvije metode (E4)

Pošto jedna metoda nije bila dovoljna, provjerili smo pomažu li dvije. ResNet-18 smo svaki put
trenirali na dvije metode i testirali na trećoj. Ukupan broj slika je isti kao u E3, pa je razlika
samo u tome koliko je metoda model vidio.

Tabela: Rezultat na metodi koja nije bila u treningu (ROC-AUC)

| Izostavljena | Trening na dvije | Samo prva (E3) | Samo druga (E3) | Obje (E4) | Viđena (gornja granica) |
|---|---|---:|---:|---:|---:|
| insight | inpainting + text2img | 0,651 | 0,485 | **0,606** | 0,966 |
| inpainting | insight + text2img | 0,511 | 0,715 | **0,643** | 0,996 |
| text2img | insight + inpainting | 0,348 | 0,989 | **0,948** | 1,000 |

![Rezultat na metodi koja nije bila u treningu, za trening na jednoj (E3) i na dvije metode (E4).](../results/m4_generalizacija.png)

U sva tri slučaja rezultat je između rezultata dva modela trenirana na po jednoj metodi (tabela 11
i slika 7). Trening na dvije metode štiti od najlošijeg slučaja, jer više nema vrijednosti 0,348,
ali nije bolji od modela treniranog samo na boljoj od njih. Inpainting sam prepoznaje text2img s 0,989, a kada mu se doda
zamjena lica, s 0,948. Zamjena lica i inpainting ostaju slabo prepoznati (0,606 i 0,643). Na
metodama iz treninga ovi modeli su i dalje odlični (od 0,953 do 0,999).

Rezultat jednog treninga dijelom zavisi i od slučajnosti, npr. od toga koje su slike uzete i kojim
redom dolaze. Zato smo svih šest modela iz E3 i E4 trenirali još dva puta, sa sjemenima 43 i 44,
uz istu podjelu podataka i iste postavke.

Tabela: Rezultati za tri sjemena: prosjek, a u zagradi najmanji i najveći ROC-AUC (podebljane su metode iz treninga)

| | trening | insight | inpainting | text2img |
|---|---|---:|---:|---:|
| E3 | insight | **0,966 (0,964–0,967)** | 0,514 (0,510–0,522) | 0,359 (0,348–0,376) |
| E3 | inpainting | 0,656 (0,651–0,658) | **0,996 (0,996–0,996)** | 0,988 (0,988–0,989) |
| E3 | text2img | 0,491 (0,483–0,504) | 0,719 (0,713–0,731) | **1,000 (1,000–1,000)** |
| E4 | inpainting + text2img | 0,611 (0,603–0,624) | **0,993 (0,993–0,994)** | **0,999 (0,999–0,999)** |
| E4 | insight + text2img | **0,955 (0,954–0,955)** | 0,641 (0,631–0,650) | **0,998 (0,998–0,999)** |
| E4 | insight + inpainting | **0,951 (0,950–0,953)** | **0,984 (0,982–0,987)** | 0,961 (0,948–0,968) |

Zaključci su ostali isti (tabela 12). Na metodama iz treninga rezultati se razlikuju najviše za
0,005, a na nepoznatim za 0,03. Model treniran na zamjeni lica je na generisanim licima svaki put
bio ispod 0,5 (0,348, 0,376 i 0,354), a trening na dvije metode nijednom nije nadmašio bolju od
njih.

Ponavljanja su rađena na drugoj kartici, pa smo jedan model na Colabu trenirali i sa sjemenom 42.
Od originala se razlikovao najviše za 0,005. U nastavku navodimo rezultate sa sjemenom 42, jer su
s njim rađeni svi grafovi.

### 5.5 Gdje detektor gleda (E5)

Grad-CAM [8] pravi mapu dijelova slike koji najviše povećavaju ocjenu da je slika lažna. Mapa se
dobije iz izlaza posljednjeg konvolucijskog sloja i gradijenata izlaza modela po njemu.

![Grad-CAM finalnog modela za četiri osobe iz testa. U prvoj koloni je stvarna fotografija, a u ostalim njene lažne verzije. Zeleni naslov znači da je odluka tačna.](../results/eval_gradcam.png)

Na slici 8 je finalni model tačan u svih 16 primjera, a kod lažnih slika uglavnom gleda lice.
Pošto nekoliko primjera nije dokaz, pažnju smo i izmjerili.

Za insight i inpainting slike imamo izvornu fotografiju, a obje su pripremljene na isti način.
Njihova razlika zato pokazuje koji je dio slike izmijenjen. Masku smo dobili pragom na zamućenoj
razlici i proširili je za 8 piksela da obuhvati i rub lica. Iz testa smo uzeli 300 parova po
metodi i zadržali one kod kojih maska zauzima između 3% i 80% slike, ukupno 212 insight i 273
inpainting para. Za svaki par smo izračunali omjer između udjela pažnje unutar maske i udjela
površine maske. Omjer 1 znači da model gleda svuda podjednako, a veći od 1 da više gleda
izmijenjeni dio.

Tabela: Pažnja modela na izmijenjenom dijelu slike

| Detektor (trening) | Test slike | Pažnja u izmijenjenom dijelu | Površina dijela | Omjer (medijan) |
|---|---|---:|---:|---:|
| ResNet-18, samo insight | insight | 31,6% | 13,3% | 2,71 |
| ResNet-18, samo inpainting | inpainting | 41,0% | 24,7% | 1,84 |
| EfficientNet-B0, sve tri (finalni) | insight | 59,5% | 13,3% | **5,44** |
| EfficientNet-B0, sve tri (finalni) | inpainting | 59,1% | 24,7% | **2,89** |

![Grad-CAM modela iz E3 i finalnog modela. Kontura označava stvarno izmijenjeni dio slike.](../results/m5_gradcam_m3.png)

Finalni model najviše gleda izmijenjeni dio (tabela 13). Na njega pada oko 59% pažnje, iako
zauzima 13,3% površine kod insight i 24,7% kod inpainting slika. Model treniran samo na zamjeni
lica taj dio gleda s omjerom 2,71, a model treniran samo na inpaintingu s omjerom 1,84. Na
metodama koje nisu vidjeli, modeli iz E3 često gledaju pozadinu ili im je mapa skoro prazna (slika
9).

Izmjerili smo i koliko se lažna slika razlikuje od izvorne izvan izmijenjenog dijela. Kod
inpaintinga je prosječna razlika 4,84, a kod zamjene lica 2,08 (na skali od 0 do 255). Inpainting
je, znači, promijenio i ostatak slike, više nego dvostruko jače od zamjene lica.

### 5.6 Otpornost na obradu slike (E6)

Slike se pri dijeljenju na internetu često smanje i ponovo kompresuju. Zato smo oba finalna
modela, bez novog treniranja, testirali na slikama obrađenim na pet načina: JPEG kompresija
kvaliteta 75, 50 i 30, smanjivanje na pola i vraćanje na istu veličinu, te smanjivanje na pola uz
JPEG 50. Posljednja obrada nam je zamjena za društvenu mrežu, jer stvarnu platformu nismo
testirali. Stvarne i lažne slike su obrađene na isti način.

Tabela: Rezultati na obrađenim testnim slikama (ROC-AUC)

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

![Rezultati nakon kompresije i smanjivanja. Desno je model iz E7 (poglavlje 5.7).](../results/otpornost.png)

Već kompresija kvaliteta 75 spušta rezultat na zamjeni lica sa 0,982 na 0,793 (tabela 14 i slika
10). Kada se slika uz to smanji i jače kompresuje, finalni model na sve tri metode ima između 0,64
i 0,72. To je bolje od pogađanja, ali za praksu nije dovoljno. Model se vjerovatno oslanja na
sitne tragove koje takva obrada izbriše.

EfficientNet-B0 je bolji na neobrađenim slikama, ali na smanjenim i najjače obrađenim ResNet-18
uglavnom drži nešto više, npr. 0,780 naspram 0,716 na text2img slikama uz smanjivanje i JPEG 50.
Moguće je i da model dijelom koristi tragove kompresije, jer su insight i inpainting slike
kompresovane jednom više od stvarnih (poglavlje 3.3). Kada se sve slike kompresuju isto, ta
razlika se smanji.

### 5.7 Trening uz obradu slike (E7)

Wang i sar. [12] su pokazali da zamućenje i JPEG kompresija u treningu čine detektor otpornijim.
Uradili smo nešto slično, samo sa smanjivanjem umjesto zamućenja. Finalni model smo ponovo
trenirali na istim slikama i s istim brojem epoha, a dio slika smo nasumično smanjivali
(vjerovatnoća 0,3, faktor od 0,5 do 1,0) i kompresovali (vjerovatnoća 0,5, kvalitet od 30 do 95).

Tabela: Finalni model bez obrade i s obradom u treningu (ROC-AUC za insight / inpainting / text2img)

| Obrada testnih slika | Bez obrade u treningu | S obradom u treningu |
|---|---:|---:|
| bez obrade | 0,982 / 0,998 / 0,999 | 0,962 / 0,991 / 0,999 |
| JPEG 75 | 0,793 / 0,894 / 0,955 | 0,928 / 0,975 / 0,998 |
| JPEG 50 | 0,696 / 0,777 / 0,825 | 0,901 / 0,942 / 0,996 |
| JPEG 30 | 0,645 / 0,705 / 0,693 | 0,861 / 0,916 / 0,994 |
| pola veličine | 0,794 / 0,830 / 0,953 | 0,897 / 0,961 / 0,996 |
| pola + JPEG 50 | **0,639 / 0,718 / 0,716** | **0,827 / 0,893 / 0,989** |

Otpornost je mnogo bolja (tabela 15). Uz smanjivanje na pola i JPEG 50 najviše je napredovao
text2img, sa 0,716 na 0,989, dok je zamjena lica ostala najteža s 0,827. Moguće je da je kod
generisanih slika trag svuda po slici, a kod zamjene lica samo na jednom mjestu, ali to nismo
provjerili.

Na neobrađenim slikama je rezultat malo pao: na zamjeni lica sa 0,982 na 0,962, a na inpaintingu
sa 0,998 na 0,991. Na pragu 0,5 udio stvarnih slika označenih kao lažne porastao je sa 3,0% na
4,7%, a udio propuštenih zamjena lica sa 14,8% na 18,3%. Za neobrađene slike je zato bolji prvi
model, a za smanjene i kompresovane slike ovaj.

Treba imati na umu da su obrade u testu slične onima iz treninga. Ne znamo kako bi se model
ponašao na nekoj koju nije vidio, npr. na snimku ekrana ili izoštrenoj slici. Ovaj eksperiment ne
govori ništa ni o generalizaciji, jer je model u treningu vidio sve tri metode. AUC na validaciji
je i u zadnjoj epohi još rastao (sa 0,9895 na 0,9905), ali duži trening nismo probali.

### 5.8 Test na GAN licima (E8)

Sve lažne slike do sada nastale su zamjenom lica ili modelom Stable Diffusion. Zanimalo nas je šta
se dešava s generatorom potpuno druge vrste, pa smo svih 11 dosadašnjih modela, bez novog
treniranja, testirali na 10.000 FFHQ i 10.000 StyleGAN lica.

Tabela: Rezultati svih modela na GAN licima (AUC na metodama iz treninga je prosjek)

| Model | Trening | AUC na metodama iz treninga | AUC na GAN licima | Prepoznata StyleGAN lica | Stvarna lica označena kao lažna |
|---|---|---:|---:|---:|---:|
| mala mreža (E1) | sve tri | 0,614 | 0,531 | 93,7% | 93,9% |
| ResNet-18 (E1) | sve tri | 0,975 | 0,591 | 25,0% | 14,4% |
| ResNet-18 (E3) | insight | 0,966 | **0,491** | 0,4% | 0,6% |
| ResNet-18 (E3) | inpainting | 0,996 | 0,623 | 41,6% | 24,7% |
| ResNet-18 (E3) | text2img | 1,000 | 0,554 | 48,1% | 39,5% |
| ResNet-18 (E4) | inpainting + text2img | 0,996 | 0,619 | 60,1% | 42,5% |
| ResNet-18 (E4) | insight + text2img | 0,976 | 0,585 | 38,7% | 26,4% |
| ResNet-18 (E4) | insight + inpainting | 0,967 | 0,571 | 20,0% | 13,1% |
| ResNet-18 (E2) | sve tri | 0,982 | **0,624** | 39,1% | 22,3% |
| EfficientNet-B0 (E2, finalni) | sve tri | 0,993 | 0,620 | 25,4% | 12,5% |
| EfficientNet-B0 uz obradu (E7) | sve tri | 0,984 | 0,559 | 31,2% | 22,0% |

![Rezultati svih modela na metodama iz treninga i na GAN licima.](../results/m8_gan.png)

Nijedan model nije dao upotrebljiv rezultat. AUC je između 0,49 i 0,62, iako svi osim male mreže
na svojim metodama imaju od 0,97 do 1,00 (tabela 16 i slika 11). Finalni model prepozna samo 25,4%
StyleGAN lica, a uz to 12,5% stvarnih lica označi kao lažna. Mala mreža naizgled prepozna čak
93,7% lažnih, ali kao lažna označi i 93,9% stvarnih, pa skoro sve proglašava lažnim. Model
treniran na zamjeni lica radi suprotno i skoro sve proglašava stvarnim.

Modeli iz E3 i E4 trenirani s druga dva sjemena na GAN licima imaju između 0,46 i 0,62, pa ni ovo
nije slučajnost jednog treninga. Dio pada ipak može dolaziti i od toga što su stvarne fotografije
iz drugog skupa, a ne samo od nove vrste generatora. Ta dva uticaja nismo razdvojili.

### 5.9 Kako popraviti generalizaciju (E9)

Isprobali smo dva pristupa. Prvi je da u trening dodamo još jednu, potpuno drugačiju vrstu lažnih
slika. Drugi je da umjesto treniranja cijele mreže koristimo osobine velikog modela koji nikada
nije učen da prepoznaje lažne slike.

**GAN lica u treningu (E9a).** Ponovili smo E4, ali smo svakom modelu u trening dodali 8.000 FFHQ
i 8.000 StyleGAN lica. GAN slike smo dodali i u validaciju, a izostavljenu metodu model i dalje
prvi put vidi u testu.

Tabela: Rezultat na izostavljenoj metodi i na GAN licima, bez GAN slika u treningu (E4) i s njima (E9a)

| Izostavljena | Trening | E4 | E9a, uz GAN | Razlika | GAN test: E4 | GAN test: E9a |
|---|---|---:|---:|---:|---:|---:|
| insight | inpainting + text2img | 0,606 | 0,619 | +0,013 | 0,619 | 0,9996 |
| inpainting | insight + text2img | 0,643 | 0,680 | +0,037 | 0,585 | 0,9996 |
| text2img | insight + inpainting | 0,948 | 0,947 | −0,001 | 0,571 | 0,9997 |

GAN lica su modeli naučili skoro bez greške (tabela 17), ali se na izostavljenoj metodi malo toga
promijenilo. Najveći napredak je na inpaintingu, sa 0,643 na 0,680. To je iznad raspona koji E4
ima s tri sjemena (0,631 do 0,650), ali ga ne možemo pripisati samo GAN licima, jer su ovi modeli
vidjeli i više slika (48.602 naspram 32.602) i trenirani su samo s jednim sjemenom. Na zamjeni
lica je 0,619 unutar raspona iz E4 (0,603 do 0,624). Na poznatim metodama se rezultat skoro nije
promijenio, a najviše je pao na zamjeni lica, sa 0,953 na 0,947.

Isto smo probali i s finalnim modelom. EfficientNet-B0 treniran na sve tri metode i GAN licima ima
na našim metodama 0,983 / 0,998 / 1,000, praktično isto kao prije (0,982 / 0,998 / 0,999), a GAN
lica prepoznaje s 0,9998 umjesto 0,620. Kada je nova vrsta poznata, najlakše ju je dodati u
trening. Problem ostaju one koje niko još nije dodao.

![Grad-CAM finalnog modela i istog modela s GAN licima u treningu, na četiri StyleGAN i dva FFHQ lica.](../results/m8_gradcam_gan.png)

Grad-CAM mape ne objašnjavaju tu razliku. Na slici 12 oba modela na StyleGAN licima gledaju
sredinu lica, oko nosa i usta. Finalni model ipak dva od četiri lica smatra stvarnim (0,06 i
0,10), a model s GAN licima u treningu sva četiri lažnim (1,00). Razlikuju se, dakle, po tome šta
na tom mjestu prepoznaju, a ne po tome gdje gledaju. Mape na stvarnim licima nismo tumačili, jer
je ocjena tada skoro nula i mapa je uglavnom šum.

**Osobine iz modela CLIP (E9b).** Ovaj pristup su predložili Ojha i sar. [5]. CLIP nismo
mijenjali, nego smo iz svake slike jednom izračunali osobine i na njima trenirali logističku
regresiju. Test je isti kao ranije, ali je trening manji, s 6.000 slika po dijelu skupa. Osobine
za svih 80.166 slika računale su se 1 h 55 min, a klasifikatori za svih osam scenarija se zatim
treniraju za manje od minute.

Tabela: Rezultat na metodi koja nije bila u treningu za sva tri pristupa (ROC-AUC)

| Izostavljena | Trening | E4 | E9a, uz GAN | E9b, CLIP | E9b − E4 |
|---|---|---:|---:|---:|---:|
| insight | inpainting + text2img | 0,606 | 0,619 | **0,872** | +0,266 |
| inpainting | insight + text2img | 0,643 | 0,680 | **0,940** | +0,297 |
| text2img | insight + inpainting | 0,948 | 0,947 | 0,900 | −0,047 |
| prosjek | | 0,732 | 0,749 | **0,904** | +0,172 |

Na zamjeni lica i inpaintingu, gdje su prethodni modeli bili najslabiji, CLIP osobine su mnogo
bolje: 0,872 i 0,940 (tabela 18 i slika 13). Na text2img su nešto slabije (0,900 naspram 0,948),
ali tu je E4 već bio dobar, jer je u treningu imao inpainting.

Tabela: Trening na jednoj metodi, ResNet-18 iz E3 / CLIP (podebljana je metoda iz treninga)

| Trening | insight | inpainting | text2img | GAN lica |
|---|---:|---:|---:|---:|
| insight | **0,966 / 0,935** | 0,511 / 0,914 | 0,348 / 0,721 | 0,491 / 0,714 |
| inpainting | 0,651 / 0,888 | **0,996 / 0,976** | 0,989 / 0,942 | 0,623 / 0,700 |
| text2img | 0,485 / 0,734 | 0,715 / 0,834 | **1,000 / 0,999** | 0,554 / 0,636 |

Isto se vidi i kada je u treningu samo jedna metoda (tabela 19). Od šest kombinacija s nepoznatom
metodom CLIP je bolji u pet, a prosjek raste sa 0,616 na 0,839. Model treniran na zamjeni lica
generisana lica više ne smatra stvarnijim od pravih (0,721 umjesto 0,348).

![Poređenje pristupa na metodi koja nije bila u treningu. Isprekidana linija je nasumično pogađanje.](../results/m9_poredjenje.png)

Na poznatim metodama je CLIP slabiji. Treniran na sve tri metode ima 0,914 / 0,967 / 0,989, a
finalni model 0,982 / 0,998 / 0,999. Na GAN licima ima 0,722, što je bolje od svih 11 modela iz
E8, ali još nije dovoljno za praktičnu upotrebu. Ni u obrnutom smjeru nije mnogo bolje: treniran
samo na StyleGAN licima, na našim metodama ima 0,68 do 0,69. Rezultati svih osam scenarija su u
repozitoriju (`results/m9_clip.md`).

Ne znamo tačno zašto je CLIP bolji, jer se od naših mreža razlikuje po veličini, podacima na
kojima je naučen i načinu treniranja. Svaki scenarij smo pokrenuli samo jednom. E4 s tri sjemena
na zamjeni lica i inpaintingu ide najviše do 0,624 i 0,650, daleko ispod CLIP-a, dok je na
text2img svaki put iznad njega (0,948 do 0,968). CLIP je učen na slikama s interneta, pa ne možemo
isključiti ni da je vidio fotografije slične našima.

Finalni model je bolji na poznatim metodama, a CLIP na većini nepoznatih, pa bi imalo smisla
spojiti ih. To nismo stigli isprobati.

### 5.10 Demo aplikacija

Da bi se detektor mogao isprobati bez pokretanja koda, napravili smo web aplikaciju pomoću
biblioteke Gradio (`app/demo.py`). Korisnik učita sliku lica ili izabere primjer iz testnog skupa,
a aplikacija je pripremi kao u treningu i prikaže ocjenu finalnog modela, vjerovatnoću i Grad-CAM
mapu (slika 14). Uz svaku ocjenu stoji upozorenje da rezultat nije pouzdan za slike iz generatora
koje model nije vidio.

![Demo aplikacija. Inpainting slika iz testa ocijenjena je kao lažna s vjerovatnoćom 99%.](../results/demo.png)

## 6. Diskusija

### 6.1 Zašto detektor ne generalizuje

Nakon E3 smo imali dvije pretpostavke i u E5 smo provjerili slažu li se s mapama pažnje.

Prva je da inpainting ostavlja trag generatora u cijeloj slici, a ne samo na licu. Stable
Diffusion inpainting obično cijelu sliku provuče kroz isti dekoder iz kojeg izlaze i potpuno
generisane slike. Model treniran na inpaintingu bi onda text2img mogao prepoznati po tragu
dekodera, što bi objasnilo rezultat od 0,989. S tim se slaže to što je inpainting ostatak slike
promijenio 2,3 puta više od zamjene lica (4,84 naspram 2,08), a model treniran na njemu
izmijenjeni dio gleda manje izraženo (omjer 1,84 naspram 2,71). Ipak, i on taj dio gleda više nego
ostatak slike. Kako je tačno ovaj skup generisan, nismo provjerili.

Druga je da model treniran na zamjeni lica uči nesklad između lica i pozadine. Zalijepljeno lice
se po rubu, boji i osvjetljenju ne uklapa potpuno. Generisana slika je cijela iz jednog izvora i
nema takav nesklad, pa bi tom modelu mogla izgledati stvarnije od prave fotografije, što bi
objasnilo 0,348. Model zaista najviše gleda zalijepljeno lice, ali mapa ima samo 7 × 7 polja, pa
se ne vidi gleda li rub ili unutrašnjost.

Ako su obje pretpostavke tačne, detektor ne uči šta je zajedničko lažnim licima, nego po čemu se
prepoznaje određeni alat. To bi objasnilo i zašto trening na dvije metode nije pomogao, i zašto je
CLIP bolji: linearni klasifikator na gotovim osobinama teže može naučiti trag jednog alata. Ovo
ipak nismo dokazali.

Finalni model izmijenjeno lice gleda izraženije od modela iz E3 (omjer 5,44 naspram 2,71 na
zamjeni lica i 2,89 naspram 1,84 na inpaintingu). Dio te razlike može biti i zbog druge
arhitekture. Da gleda pravi dio slike, nije mu pomoglo na GAN licima, pa odatle ne možemo
zaključiti da takva pažnja donosi bolju generalizaciju.

### 6.2 Šta nije uspjelo i šta smo naučili

Mala mreža nije naučila skoro ništa. Razlog može biti premala rezolucija, premalo podataka za
učenje od nule ili to što zamjena lica zahvata mali dio slike. Koji je presudan, nismo provjerili.

Pogriješili smo i kada smo mislili da je trening spor zbog tvrdog diska. Pakovanje slika u jedan
fajl je pomoglo pri učitavanju, ali je mjerenje pokazalo da je najviše usporavala mješovita
preciznost, koja je na našoj kartici skoro četiri puta sporija.

Očekivali smo da će model, kada uz zamjenu lica i Stable Diffusion vidi i GAN, naučiti nešto
zajedničko svim lažnim slikama. To se nije desilo. GAN lica je naučio, a na izostavljenoj metodi
promjena je bila mala ili nikakva.

Važno je bilo i to što smo pregledali podatke. Skup je na prvi pogled izgledao ispravno, a da ga
nismo pregledali, rezultati bi vjerovatno bili bolji nego što zaslužuju i to na testu ne bismo
primijetili. Koliko bolji, nismo mjerili.

### 6.3 Ograničenja

Testirali smo tri metode lažiranja iz jednog skupa i jedan GAN iz drugog. Novije generatore nismo,
a od prethodno treniranih konvolucijskih mreža uporedili smo samo dvije.

Priprema nije uklonila sve razlike u podacima (poglavlje 3.3). Uz to su stvarne, insight i
inpainting slike razvučene na kvadrat, pa ne znamo kako bi model radio na slikama prirodnih
proporcija.

Isti test smo koristili za sve modele, a E7 smo uradili nakon što smo vidjeli rezultate E6, pa
brojke mogu biti malo optimistične. Izbor finalnog modela je isti i po validaciji. Društvenu mrežu
smo samo simulirali.

S tri sjemena smo ponovili samo E3 i E4, pa za ostale eksperimente ne znamo koliko bi se rezultat
mijenjao. Ni tri sjemena nisu dovoljna za statistički test, zato navodimo samo raspon. CLIP je
treniran na manjem uzorku od ostalih modela i nismo ga dotrenirali. Objašnjenja iz poglavlja 6.1
su pretpostavke koje se slažu s mjerenjima, ali ih nismo dokazali posebnim eksperimentom.

### 6.4 Etička pitanja

Detektor može pomoći u otkrivanju prevara, ali može napraviti i štetu ako mu se previše vjeruje.
Na nepoznatoj metodi može raditi i lošije od pogađanja, pa ocjena „stvarno“ ne znači da je slika
stvarna. Moguća je i suprotna greška, da se nečija prava fotografija proglasi lažnom. Zato
rezultat treba shvatiti kao pomoć, a ne kao dokaz.

Drugo pitanje su osobe na slikama. Stvarna lica u skupu DeepFakeFace su iz skupa IMDB-WIKI, čiji
su autori fotografije poznatih osoba preuzeli s IMDb-a i Wikipedije i dozvolili korištenje samo u
akademskom istraživanju [7]. FFHQ fotografije su s Flickra i mogu se koristiti u nekomercijalne
svrhe. Ne znamo da su te osobe pristale da se njihova lica koriste za lažne slike ili za trening
detektora. Podatke smo zato koristili samo za ovaj projekat, nismo pravili nove lažne slike, a u
repozitoriju su samo primjeri iz javnih skupova.

Nismo provjerili koliko su u podacima zastupljene osobe različitog pola, dobi i boje kože. Poznate
osobe nisu presjek stanovništva, pa detektor na nekim grupama može raditi slabije.

Opis tragova po kojima se lažna slika prepoznaje može pomoći i onome ko takve slike pravi.
Smatramo ipak da je korisnije otvoreno pokazati gdje detektori griješe.

## 7. Zaključak

**P1.** Na metodama iz treninga detektor radi veoma dobro. EfficientNet-B0 ima 0,982 na zamjeni
lica, 0,998 na inpaintingu i 0,999 na generisanim licima. Za to je bilo važno prethodno znanje s
ImageNeta, jer mala mreža od nule nije naučila skoro ništa.

**P2.** Na nepoznatim metodama rezultat uglavnom pada na 0,35 do 0,72. Dobar prenos smo dobili
samo s inpaintinga na text2img (0,989), a obje metode koriste Stable Diffusion.

**P3.** Trening na dvije metode štiti od najlošijeg slučaja, ali ni s jednim sjemenom nije bio
bolji od modela treniranog samo na boljoj od njih.

**P4.** Finalni model uglavnom gleda izmijenjeni dio slike, a ne pozadinu. Modeli trenirani na
jednoj metodi to rade slabije, i to uglavnom samo na metodi koju poznaju.

**P5.** Lica iz StyleGAN-a nije prepoznao nijedan od 11 modela (0,49 do 0,62). Kada se takve slike
dodaju u trening, model ih nauči, ali to na ostalim nepoznatim metodama skoro ništa ne mijenja.
CLIP osobine su na zamjeni lica i inpaintingu rezultat podigle sa 0,606 i 0,643 na 0,872 i 0,940,
a na GAN licima na 0,722. Zauzvrat su slabije na poznatim metodama, npr. 0,914 naspram 0,982 na
zamjeni lica.

**P6.** Kompresija i smanjivanje mnogo utiču na detektor. AUC finalnog modela pada na 0,64 do
0,72, a kada se slike obrađuju i u treningu, raste na 0,83 do 0,99.

Najvažnije što smo naučili je da visok rezultat na testu sam po sebi ne govori mnogo. Da smo
testirali samo na poznatim metodama i neobrađenim slikama, mislili bismo da je detektor spreman za
upotrebu.

Projekat bismo nastavili spajanjem finalnog modela i CLIP osobina, jer je svaki bolji na drugoj
vrsti metoda. Voljeli bismo ponoviti E9 s više sjemena, testirati novije generatore i obrade koje
model nije vidio u treningu, te provjeriti pomaže li ako se lice prije klasifikacije izreže iz
slike.

## Reference

[1] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In
*2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE.
https://doi.org/10.1109/CVPR.2016.90

[2] Karras, T., Laine, S., & Aila, T. (2019). A style-based generator architecture for generative
adversarial networks. In *2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition
(CVPR)* (pp. 4396–4405). IEEE. https://doi.org/10.1109/CVPR.2019.00453

[3] Li, L., Bao, J., Zhang, T., Yang, H., Chen, D., Wen, F., & Guo, B. (2020). Face X-ray for more
general face forgery detection. In *2020 IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR)* (pp. 5000–5009). IEEE. https://doi.org/10.1109/CVPR42600.2020.00505

[4] Nightingale, S. J., & Farid, H. (2022). AI-synthesized faces are indistinguishable from real
faces and more trustworthy. *Proceedings of the National Academy of Sciences, 119*(8), Article
e2120481119. https://doi.org/10.1073/pnas.2120481119

[5] Ojha, U., Li, Y., & Lee, Y. J. (2023). Towards universal fake image detectors that generalize
across generative models. In *2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition
(CVPR)* (pp. 24480–24489). IEEE. https://doi.org/10.1109/CVPR52729.2023.02345

[6] Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell,
A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual
models from natural language supervision. In *Proceedings of the 38th International Conference on
Machine Learning* (pp. 8748–8763). PMLR. https://proceedings.mlr.press/v139/radford21a.html

[7] Rothe, R., Timofte, R., & Van Gool, L. (n.d.). *IMDB-WIKI – 500k+ face images with age and
gender labels*. ETH Zürich. Retrieved December 22, 2026, from
https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/

[8] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *2017 IEEE
International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE.
https://doi.org/10.1109/ICCV.2017.74

[9] Song, H., Huang, S., Dong, Y., & Tu, W.-W. (2023). *Robustness and generalizability of
deepfake detection: A study with diffusion models*. arXiv.
https://doi.org/10.48550/arXiv.2309.02218

[10] Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural
networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp.
6105–6114). PMLR. https://proceedings.mlr.press/v97/tan19a.html

[11] TheKernel01. (2026). *140k real and fake faces* [Data set]. Hugging Face.
https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces

[12] Wang, S.-Y., Wang, O., Zhang, R., Owens, A., & Efros, A. A. (2020). CNN-generated images are
surprisingly easy to spot… for now. In *2020 IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR)* (pp. 8692–8701). IEEE. https://doi.org/10.1109/CVPR42600.2020.00872

<!-- pagebreak -->

## Dodatak A: reprodukcija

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

Oba modela iz E1 trenirana su s mješovitom preciznošću (`--amp`), prije nego što smo izmjerili da
je na našoj kartici sporija. Svi ostali eksperimenti su u FP32.
