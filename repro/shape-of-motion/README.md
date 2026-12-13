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

Uruchomiono ewaluację dla udostępnionego checkpointu `paper-windmill` oraz przykładowo wytrenowanego `backpack`. Wyniki przedstawiono w poniższej tabeli.

| Data | Video | Split | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FovVideoVDP ↑ |
|---|---|---|---:|---:|---:|---:|
| iPhone | paper-windmill* | val | 19,48 dB | 0,558 | 0,199 | 5,582 JOD |
| iPhone | backpack** | train | 25,59 dB | 0,868 | 0,154 | 7,531 JOD |

\* Użyto checkpointu autorów z kroku 17 400. PSNR, SSIM i LPIPS policzono na 419 klatkach walidacyjnych z kamer 1 i 2, z maską współwidoczności. FovVideoVDP policzono na tych samych 419 klatkach w pełnym kadrze (720 × 960, 30 FPS, profil standard_fhd). Wyniki fragmentów uśredniono z wagami proporcjonalnymi do liczby klatek.

\*\* Ewaluacja na danych treningowych, nie należy wyników porównywać z innymi wierszami. Video backpack nie zawiera przykładów walidacyjnych, stąd wyniki raportowane są dla klatek treningowych (dla sprawdzenia czy trening działa).

## Przykładowe rekonstrukcje

Oryginalne nagranie jest po lewej, rekonstrukcja po prawej.

### `paper-windmill`

[![paper-windmill, split walidacyjny, kamera 2](../../assets/shape-of-motion/paper-windmill_val_cam2_00077-00276_comparision.gif)](../../assets/shape-of-motion/paper-windmill_val_cam2_00077-00276_comparision.mp4)

### `backpack`

[![backpack, split treningowy, kamera 0](../../assets/shape-of-motion/backpack_train_cam0_00000-00179_comparison.gif)](../../assets/shape-of-motion/backpack_train_cam0_00000-00179_comparison.mp4)
