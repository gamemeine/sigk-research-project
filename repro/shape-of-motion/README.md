# Reprodukcja [`Shape of Motion`](https://arxiv.org/abs/2407.13764)

## Przygotowanie środowiska i pobranie danych

Wszystkie skrypty wykonujemy z poziomu głównego repozytorium.

1. Tworzenie środowiska wirtualnego, instalacja zależności i pobranie checkpointów
    ```bash
    repro/shape-of-motion/setup.sh
    ```

2. Pobranie danych (zbiory Iphone oraz Nvidia)
    ```bash
    repro/shape-of-motion/download_data.sh
    ```

## Uruchomienie przykładowego checkpointu

W celu uruchomienia przykładowego checkpointu (dla przykładu `repro/shape-of-motion/shape-of-motion/data/iphone/paper-windmill`) wystarczy uruchomić:

```bash
repro/shape-of-motion/run_example.sh
```

na porcie [8890](http://localhost:8890) uruchomi się wizualizacja sceny oraz rekonstrukcja (dynamicznie renderowana podczas poruszania kamerą). Rekonstrukcja jest na tyle szybka że działa w czasie rzeczywistym (60fps+).

## Trening

Trening jest odpalany dla poszczególnego wideo i polega na wyestomowaniu gaussianów oraz innych parametrów niezbędnych przy renderingu / rekonstrukcji. Żeby go uruchomić, należy ustawić zmienne środowiskowe `DATASET` oraz `VIDEO` i uruchomić skrypt `train.sh`. Przykładowo, dla wideo `backpack` ze zbioru `iphone`:

```bash
DATASET=iphone VIDEO=backpack repro/shape-of-motion/train.sh
```

na jednej karcie A100 40GB trening jednego wideo trwa ~1h. Checkpointy zapisują się w `repro/shape-of-motion/shape-of-motion/work_dirs/<VIDEO>`. `run_example.sh` interpretuje `WORK_DIR` względem katalogu submodułu. Po zakończeniu treningu uruchom wizualizację poleceniem `WORK_DIR=work_dirs/backpack repro/shape-of-motion/run_example.sh`.

## Ewaluacja

Z głównego katalogu repozytorium trzeba uruchomić skrypt `evaluate.py`, podając katalog danych sceny i katalog checkpointu. Przykład dla gotowego modelu paper-windmill:

```bash
source repro/shape-of-motion/shape-of-motion/.venv/bin/activate

python repro/shape-of-motion/evaluate.py \
  --data-dir repro/shape-of-motion/shape-of-motion/data/iphone/paper-windmill \
  --work-dir repro/shape-of-motion/shape-of-motion/checkpoints/paper-windmill
```

Skrypt liczy PSNR, SSIM i LPIPS na klatkach walidacyjnych z maską współwidoczności. Dodatkowo, uwzględniana jest metryka [FovVideoVDP (JOD)](https://github.com/gfxdisp/FovVideoVDP) liczona na pełnych kadrach najdłuższego ciągłego fragmentu z jednej kamery.

## Uzyskane wyniki

| Dataset | Scene | Split | Eval cameras | mPSNR ↑ | PSNR ↑ | mSSIM ↑ | SSIM ↑ | mLPIPS ↓ | LPIPS ↓ | FovVideoVDP ↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| iPhone | paper-windmill (released checkpoint)* | val | 1, 2 | 19,48 dB | 19,27 dB | 0,558 | 0,541 | 0,199 | 0,210 | 5,582 JOD |
| NVIDIA | Balloon1 (ours) | val | 1, 2, 3  | 23,96 dB | 23,09 dB | 0,793 | 0,781 | 0,057 | 0,069 | 6,333 JOD |
| NVIDIA | Balloon1 ([authors, Tabela 3](https://arxiv.org/html/2407.13764v2#S4.SS5)) | val |  | 23,90 dB | - | 0,79 | - | 0,058 | - | - |


\* Użyto checkpointu autorów z kroku 17 400. 

## Przykładowe rekonstrukcje

Oryginalne nagranie jest po lewej, rekonstrukcja po prawej.

### `paper-windmill`

[![paper-windmill, split walidacyjny, kamera 2](../../assets/shape-of-motion/paper-windmill_val_cam2_00077-00276_comparision.gif)](../../assets/shape-of-motion/paper-windmill_val_cam2_00077-00276_comparision.mp4)

### `Balloon1`

[![Balloon1, split walidacyjny, kamera 3](../../assets/shape-of-motion/Balloon1_val_cam3_00000-00191_comparison.gif)](../../assets/shape-of-motion/Balloon1_val_cam3_00000-00191_comparison.mp4)
