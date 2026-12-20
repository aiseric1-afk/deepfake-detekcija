CLIP ViT-L/14 + logisticka regresija, ROC-AUC na testu (podebljano = metoda vidjena u treningu)

| Trening \ test | insight | inpainting | text2img | stylegan |
|---|---:|---:|---:|---:|
| insight | **0.935** | 0.914 | 0.721 | 0.714 |
| inpainting | 0.888 | **0.976** | 0.942 | 0.700 |
| text2img | 0.734 | 0.834 | **0.999** | 0.636 |
| bez insight | 0.872 | **0.968** | **0.994** | 0.682 |
| bez inpainting | **0.914** | 0.940 | **0.992** | 0.730 |
| bez text2img | **0.925** | **0.969** | 0.900 | 0.720 |
| sve tri nase | **0.914** | **0.967** | **0.989** | 0.722 |
| samo StyleGAN | 0.691 | 0.685 | 0.681 | **0.997** |
