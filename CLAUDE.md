# Memoria del proyecto: frame-interpolation (FILM)

> Léelo antes de tocar nada. Actualiza el "Registro" al cerrar cada sesión.

## Qué es
Fork de `chemalongo` de **FILM: Frame Interpolation for Large Motion**
(Google Research, ECCV 2022, TensorFlow 2). Dadas dos fotos casi iguales,
genera los fotogramas intermedios (cámara lenta). Sin flujo óptico ni redes
externas preentrenadas. Licencia Apache 2.0. Upstream:
`google-research/frame-interpolation`.

## Mapa del código
| Ruta | Para qué |
|---|---|
| `models/film_net/` | La red: `feature_extractor`, `pyramid_flow_estimator`, `fusion`, `interpolator`, `options` |
| `eval/interpolator.py` | Clase `Interpolator` (carga un SavedModel y predice) |
| `eval/interpolator_test.py` | Un fotograma intermedio (t=0.5) entre dos imágenes |
| `eval/interpolator_cli.py` | Muchos fotogramas / vídeo; `--block_height/--block_width` para alta resolución |
| `eval/eval_cli.py` + `eval/config/*.gin` | Benchmarks (Vimeo90K, Middlebury, UCF101, Xiph) |
| `training/` + `training/config/*.gin` | Entrenamiento (pérdidas L1, VGG, Style) |
| `losses/` | Pérdidas (VGG19 requiere `imagenet-vgg-verydeep-19.mat`) |
| `datasets/` | Scripts que crean TFRecords |
| `predict.py`, `cog.yaml` | Despliegue en Replicate (Cog) |
| `photos/one.png`, `photos/two.png` | Par de prueba |

Estilo del código: 2 espacios, 80 columnas, PEP8.

## Estado (verificado el 2026-12-09)
- Rama de trabajo: `claude/intelligent-lamport-rjqbqe`. Hasta esta sesión era
  idéntica a `main` (último commit upstream: 13-ene-2023). Sin cambios propios.
- Dependencias fijadas a 2021-22 (`requirements.txt`: tensorflow 2.6.2,
  tensorflow-addons 0.15, Python 3.9 según README).
- Entorno de la sesión (efímero): Python 3.13 por defecto, también 3.11 y 3.12;
  4 CPU, 15 GB RAM, **sin GPU**, `ffmpeg` instalado. TensorFlow **no** venía
  instalado. `pip` funciona; hay TensorFlow 2.20 a 2.22 (probado: la rueda
  `tensorflow-cpu` 2.22 existe para Python 3.11).

## Pesos del modelo (lo que bloquea ejecutar)
- El Drive oficial del README (`drive.google.com/drive/folders/1q8110-...`)
  **devuelve 404** desde el entorno. No sé si es bloqueo de red o carpeta
  retirada.
- Copias en Hugging Face (de terceros, **no verificadas contra las oficiales**):
  - `akhaliq/frame-interpolation-film-style` (SavedModel, ~140 MB, 2022-03)
  - `NimaBoscarino/frame-interpolation_film_l1` (SavedModel, ~140 MB)
  - `NimaBoscarino/frame_interpolation_film_vgg`
- Cargar un SavedModel de un tercero ejecuta su grafo: tratarlo como código no
  confiable (sin credenciales a mano).
- Los pesos van **fuera del repo** (`<pretrained_models>/film_net/{L1,Style,VGG}/saved_model`).

## Cómo ejecutar (según README)
```
python3 -m eval.interpolator_test --frame1 photos/one.png --frame2 photos/two.png \
  --model_path <pretrained_models>/film_net/Style/saved_model \
  --output_frame photos/output_middle.png
```

## Decisiones y trabajo en curso
- 2026-12-09: el usuario eligió 1) crear esta memoria y 2) modernizar para que
  corra con TensorFlow actual en CPU. Criterio: no romper compatibilidad con
  los SavedModel existentes; cambios mínimos y verificables con `photos/`.

## Registro de sesiones
| Fecha | Qué se hizo | Pendiente |
|---|---|---|
| 2026-12-09 | Revisión del repo; sondeo de entorno y de pesos; creado este archivo | Modernizar (ver arriba) |

## Notas
- El índice personal `MOVEST_ARCHIVO/INDICE.html` no existe en este repo ni en
  este entorno; si vive en otro sitio, actualizarlo allí al cerrar sesión.
