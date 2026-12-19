| Model | Trening | AUC vidjene metode | AUC GAN | Odziv StyleGAN | Lazni alarmi FFHQ |
|---|---|---:|---:|---:|---:|
| M2 mali CNN | insight, inpainting, text2img | 0.614 | **0.531** | 0.937 | 0.939 |
| M2 ResNet-18 | insight, inpainting, text2img | 0.975 | **0.591** | 0.250 | 0.144 |
| M3 samo insight | insight | 0.966 | **0.491** | 0.004 | 0.006 |
| M3 samo inpainting | inpainting | 0.996 | **0.623** | 0.416 | 0.247 |
| M3 samo text2img | text2img | 1.000 | **0.554** | 0.481 | 0.395 |
| M4 inpainting + text2img | inpainting, text2img | 0.996 | **0.619** | 0.601 | 0.425 |
| M4 insight + text2img | insight, text2img | 0.976 | **0.585** | 0.387 | 0.264 |
| M4 insight + inpainting | insight, inpainting | 0.967 | **0.571** | 0.200 | 0.131 |
| finalni ResNet-18 | insight, inpainting, text2img | 0.982 | **0.624** | 0.391 | 0.223 |
| finalni EfficientNet-B0 | insight, inpainting, text2img | 0.993 | **0.620** | 0.254 | 0.125 |
| EfficientNet-B0 uz obradu (M7) | insight, inpainting, text2img | 0.984 | **0.559** | 0.312 | 0.220 |
