AUC na testu: prosjek sjemena (najmanji–najveći). Podebljano = metoda viđena u treningu. Sjeme 42 = originalni rezultat iz repozitorija; ostala sjemena: Colab, ista podjela i iste naredbe.

| trening \ test | sjemena | insight | inpainting | text2img | stylegan | prosjek nevidjenih |
|---|---|---:|---:|---:|---:|---:|
| m3_insight | 42, 43, 44 | **0.966 (0.964–0.967)** | 0.514 (0.510–0.522) | 0.359 (0.348–0.376) | 0.479 (0.464–0.491) | 0.437 (0.429–0.449) |
| m3_inpainting | 42, 43, 44 | 0.656 (0.651–0.658) | **0.996 (0.996–0.996)** | 0.988 (0.988–0.989) | 0.606 (0.597–0.623) | 0.822 (0.820–0.823) |
| m3_text2img | 42, 43, 44 | 0.491 (0.483–0.504) | 0.719 (0.713–0.731) | **1.000 (1.000–1.000)** | 0.555 (0.545–0.567) | 0.605 (0.598–0.617) |
| m4_bez_insight | 42, 43, 44 | 0.611 (0.603–0.624) | **0.993 (0.993–0.994)** | **0.999 (0.999–0.999)** | 0.615 (0.608–0.619) |  |
| m4_bez_inpainting | 42, 43, 44 | **0.955 (0.954–0.955)** | 0.641 (0.631–0.650) | **0.998 (0.998–0.999)** | 0.562 (0.531–0.585) |  |
| m4_bez_text2img | 42, 43, 44 | **0.951 (0.950–0.953)** | **0.984 (0.982–0.987)** | 0.961 (0.948–0.968) | 0.581 (0.571–0.594) |  |

Po sjemenima:

| model | sjeme | insight | inpainting | text2img | stylegan |
|---|---:|---:|---:|---:|---:|
| m3_insight | 42 | 0.966 | 0.511 | 0.348 | 0.491 |
| m3_insight | 43 | 0.967 | 0.522 | 0.376 | 0.464 |
| m3_insight | 44 | 0.964 | 0.510 | 0.354 | 0.481 |
| m3_inpainting | 42 | 0.651 | 0.996 | 0.989 | 0.623 |
| m3_inpainting | 43 | 0.658 | 0.996 | 0.988 | 0.597 |
| m3_inpainting | 44 | 0.658 | 0.996 | 0.988 | 0.597 |
| m3_text2img | 42 | 0.485 | 0.715 | 1.000 | 0.554 |
| m3_text2img | 43 | 0.504 | 0.731 | 1.000 | 0.567 |
| m3_text2img | 44 | 0.483 | 0.713 | 1.000 | 0.545 |
| m4_bez_insight | 42 | 0.606 | 0.993 | 0.999 | 0.619 |
| m4_bez_insight | 43 | 0.624 | 0.993 | 0.999 | 0.608 |
| m4_bez_insight | 44 | 0.603 | 0.994 | 0.999 | 0.617 |
| m4_bez_inpainting | 42 | 0.955 | 0.643 | 0.998 | 0.585 |
| m4_bez_inpainting | 43 | 0.954 | 0.650 | 0.999 | 0.570 |
| m4_bez_inpainting | 44 | 0.955 | 0.631 | 0.998 | 0.531 |
| m4_bez_text2img | 42 | 0.953 | 0.982 | 0.948 | 0.571 |
| m4_bez_text2img | 43 | 0.952 | 0.987 | 0.968 | 0.594 |
| m4_bez_text2img | 44 | 0.950 | 0.984 | 0.966 | 0.579 |

Zakljucci (pravila odluke postavljena prije pokretanja):

- m3_insight -> inpainting: 0.511, 0.522, 0.510  =>  iznad 0.5 kod svih sjemena, ali blizu slucajnog
- m3_insight -> text2img: 0.348, 0.376, 0.354  =>  ispod 0.5 kod SVIH sjemena (sistematski obrnuto)
- m3_insight -> stylegan: 0.491, 0.464, 0.481  =>  blizu slucajnog, ne tvrditi smjer (isto sjeme 42 na Colabu daje 0.501)
- m3_inpainting -> insight: 0.651, 0.658, 0.658  =>  iznad 0.5 kod svih sjemena
- m3_inpainting -> text2img: 0.989, 0.988, 0.988  =>  iznad 0.5 kod svih sjemena
- m3_inpainting -> stylegan: 0.623, 0.597, 0.597  =>  iznad 0.5 kod svih sjemena
- m3_text2img -> insight: 0.485, 0.504, 0.483  =>  sjemena se ne slazu: oko 0.5, ne tvrditi smjer
- m3_text2img -> inpainting: 0.715, 0.731, 0.713  =>  iznad 0.5 kod svih sjemena
- m3_text2img -> stylegan: 0.554, 0.567, 0.545  =>  iznad 0.5 kod svih sjemena
- m4_bez_insight -> insight: 0.606, 0.624, 0.603  =>  iznad 0.5 kod svih sjemena
- m4_bez_insight -> stylegan: 0.619, 0.608, 0.617  =>  iznad 0.5 kod svih sjemena
- m4_bez_inpainting -> inpainting: 0.643, 0.650, 0.631  =>  iznad 0.5 kod svih sjemena
- m4_bez_inpainting -> stylegan: 0.585, 0.570, 0.531  =>  iznad 0.5 kod svih sjemena
- m4_bez_text2img -> text2img: 0.948, 0.968, 0.966  =>  iznad 0.5 kod svih sjemena
- m4_bez_text2img -> stylegan: 0.571, 0.594, 0.579  =>  iznad 0.5 kod svih sjemena
- izostavljena insight: M4 0.611 (0.603–0.624), M9 (s GAN-om) 0.619  =>  rasponi se preklapaju: razlika moze biti slucajna (M9 ima samo sjeme 42; za tvrdnju o poboljsanju treba M9 = True)
- izostavljena inpainting: M4 0.641 (0.631–0.650), M9 (s GAN-om) 0.680  =>  rasponi se ne preklapaju (M9 ima samo sjeme 42; za tvrdnju o poboljsanju treba M9 = True)
- izostavljena text2img: M4 0.961 (0.948–0.968), M9 (s GAN-om) 0.947  =>  prakticno isto kao M4 sa sjemenom 42 (0.948); M9 ima samo sjeme 42
- m3_insight, isto sjeme 42, original -> Colab (Tesla T4): insight 0.966 -> 0.967, inpainting 0.511 -> 0.514, text2img 0.348 -> 0.343
