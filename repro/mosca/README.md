# Reprodukcja [`MoSca`](https://arxiv.org/abs/2405.17421)

## Google Colab

Notebook wymaga środowiska GPU. Domyślna konfiguracja obejmuje `Balloon1` i `paper-windmill` na oryginalnych profilach MoSca. Wyniki w tabeli pochodzą z przebiegów na Tesli T4 z CUDA 11.8. Katalog wyników na T4 to `MyDrive/mosca-results/mosca-repro-v2/cu118-sm75/`. Opcja `DOWNLOAD_ZIP = True` włącza eksport wyników. [Notebook Colab](colab.ipynb)

## Przygotowanie środowiska i pobranie danych

Skrypty są uruchamiane z głównego katalogu repozytorium na Linuksie lub w WSL. Wymagania obejmują `uv`, kartę NVIDIA, CUDA Toolkit 11.8, kompilator zgodny z CUDA, nagłówki GLM, `unzip` i `ffmpeg`.

```bash
bash repro/mosca/setup.sh
bash repro/mosca/download_data.sh
```

Instalator pobiera rewizję `02404d2841b4e0dc2d9074860950bce5da579656` do `external/mosca/`, buduje renderer `native_add3` i pobiera wagi modeli pomocniczych. [Repozytorium autorów](https://github.com/JiahuiLei/MoSca)

## Uruchomienie przykładu

```bash
bash repro/mosca/run_example.sh
```

Skrypt rekonstruuje `duck` z dołączonych klatek. Wyrenderowane klipy zapisują się w `external/mosca/demo/duck/logs/<RUN>/viz/`.

## Trening i ewaluacja

```bash
DATASET=nvidia VIDEO=Balloon1 bash repro/mosca/train.sh
DATASET=iphone VIDEO=paper-windmill bash repro/mosca/train.sh
```

Checkpointy i ewaluacja trafiają do `external/mosca/data/<DATASET>/<VIDEO>/logs/<RUN>/`. Samodzielna ewaluacja korzysta z checkpointów w katalogu `WORK_DIR`.

```bash
DATASET=nvidia VIDEO=Balloon1 \
WORK_DIR=external/mosca/data/nvidia/Balloon1/logs/NAZWA_URUCHOMIENIA \
bash repro/mosca/evaluate.sh
```

## Wyniki

| Zbiór | Scena | Protokół | Klatki | PSNR ↑ | SSIM ↑ | LPIPS ↓ | mPSNR ↑ | mSSIM ↑ | mLPIPS ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA | `Balloon1` | RoDynRF, widok `v000`, TTO | 12 | 23,66 dB | 0,800 | 0,098 | — | — | — |
| iPhone | `paper-windmill` | DyCheck, kamery 1 i 2, TTO | 419 | — | — | — | 22,37 dB | 0,745 | 0,156 |

`Balloon1` oceniono w 480 × 270. Benchmark SHARP w tym repo używa podziału Dynamic Gaussian Marbles z innymi widokami i klatkami. `paper-windmill` oceniono w 360 × 480 z maskami współwidoczności. W tabeli Shape of Motion rozdzielczość dla tej sceny wynosi 720 × 960. FovVideoVDP był wyłączony. [Metryki per klatka, raporty i profile](metrics/)

W widoku testowym `Balloon1` obracający się balon miejscami traci kontur i teksturę. W `paper-windmill` krawędzie obracających się łopatek są rozmyte. Próby `Balloon2` i `Jumping` przerwał błąd braku pamięci GPU na T4.

## Przykładowe rekonstrukcje

Oryginalny obraz jest po lewej, rekonstrukcja po prawej. Kliknięcie GIF-a otwiera MP4.

### `Balloon1` — widok testowy `v000`

[![Balloon1, widok testowy v000, RoDynRF z TTO](../../assets/mosca/balloon1_test_v000_comparison.gif)](../../assets/mosca/balloon1_test_v000_comparison.mp4)

### `Balloon1` — widoki treningowe

[![Balloon1, widoki treningowe](../../assets/mosca/balloon1_train_comparison.gif)](../../assets/mosca/balloon1_train_comparison.mp4)

### `paper-windmill` — kamera testowa 2

[![paper-windmill, DyCheck, kamera 2](../../assets/mosca/paper-windmill_val_cam2_00077-00276_comparison.gif)](../../assets/mosca/paper-windmill_val_cam2_00077-00276_comparison.mp4)

[Kamera testowa 1, klatki 0–139](../../assets/mosca/paper-windmill_val_cam1_00000-00139_comparison.mp4) · [Kamera testowa 1, klatki 198–276](../../assets/mosca/paper-windmill_val_cam1_00198-00276_comparison.mp4)
