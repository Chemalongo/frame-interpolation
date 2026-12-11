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
  instalado; se usa un venv con Python 3.11 (TF 2.22 no se probó en 3.13).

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

## Estado de la modernización (verificado 2026-12-11)
**Inferencia funciona hoy** con Python 3.11 + TensorFlow 2.22 (CPU) + numpy 2.4,
usando el código original sin cambios, con el SavedModel "Style" de la copia de
Hugging Face (el usuario autorizó ejecutarlo; entorno efímero sin credenciales).
- Dependencias verificadas: `requirements-inference.txt`. Probado en un venv
  limpio creado solo desde ese archivo: la salida de `eval.interpolator_test` es
  **idéntica byte a byte** a la del venv de trabajo.
- Salida sensata: 768x1024, sin NaN; PSNR contra cada entrada 23,7 dB frente a
  21,1 dB entre las dos entradas (el fotograma medio se parece más a cada
  entrada que ellas entre sí). Ojo: es una comprobación de cordura, **no** una
  evaluación de calidad contra benchmarks.
- `eval/interpolator_cli.py`: se quitó `apache_beam` (bucle simple por
  directorio; misma lógica). Probado con `--times_to_interpolate 2
  --output_video`: 5 fotogramas (2^2+1) y mp4 h264 1024x768 de 5 frames.
- Tiempo en CPU (4 núcleos): ~11 s por fotograma intermedio a 768x1024.

**Pendiente / no verificado**
- `models/film_net/util.py` y `training/augmentation_lib.py` importan
  `tensorflow_addons` (retirado, sin ruedas para TF actual). Solo afecta a
  construir/entrenar el modelo, no a inferir. Hay que reescribir
  `dense_image_warp` (warp bilineal; ojo con la convención de flujo negado y
  (x, y) vs (y, x) que documenta el propio código). Sin verificar.
- `eval/eval_cli.py`, `training/*` y `datasets/*` (estos aún usan beam):
  **no probados**; requieren datasets y, para entrenar, GPU.
- `predict.py`/`cog.yaml` (Replicate) siguen con TF 2.8 y la API de `cog` vieja;
  no tocados.
- `photos/one.png` lleva un bloque zTXt de 2,8 MB y **Pillow 13 se niega a
  abrirlo** (`MAX_TEXT_CHUNK`). TensorFlow lo lee bien. Cualquier código que lo
  abra con PIL (p. ej. `predict.py`) fallaría con esa imagen.
- Pesos: la copia de Hugging Face no está cotejada con la oficial (sin hash
  oficial). Hashes locales de referencia: `saved_model.pb`
  sha256 `4df311e8...eaaf985`; `variables.data-00000-of-00001`
  sha256 `8c473239...8111f9`.

## Cómo reproducir (entorno nuevo)
```
python3.11 -m venv venv && venv/bin/pip install -r requirements-inference.txt
# bajar el SavedModel (ver "Pesos del modelo") a <pretrained_models>/film_net/Style/saved_model
venv/bin/python -m eval.interpolator_test --frame1 photos/one.png --frame2 photos/two.png \
  --model_path <pretrained_models>/film_net/Style/saved_model --output_frame out.png
```

## Decisiones y trabajo en curso
- 2026-12-09: el usuario eligió 1) crear esta memoria y 2) modernizar para que
  corra con TensorFlow actual en CPU. Criterio: no romper compatibilidad con
  los SavedModel existentes; cambios mínimos y verificables con `photos/`.
- 2026-12-09: el clasificador de permisos denegó la primera ejecución del
  modelo de terceros; el usuario la autorizó el 2026-12-11 (opción A).
- 2026-12-11: no hizo falta portar el código para inferir; solo se quitó beam
  del CLI y se añadió `requirements-inference.txt`. `requirements.txt` original
  intacto (sigue siendo el de entrenamiento/benchmarks, con TF 2.6).

## Registro de sesiones
| Fecha | Qué se hizo | Pendiente |
|---|---|---|
| 2026-12-09 | Revisión del repo; sondeo de entorno y de pesos; creado este archivo; análisis de qué modernizar | (ver abajo) |
| 2026-12-11 | Autorizada la ejecución; inferencia verificada en TF 2.22/CPU; beam fuera del CLI; `requirements-inference.txt`; `.gitignore` | Sustituir `tensorflow_addons` (training); probar eval/training; decidir qué hacer con `predict.py` y el problema de Pillow con `one.png` |

## Notas
- El índice personal `MOVEST_ARCHIVO/INDICE.html` no existe en este repo ni en
  este entorno; si vive en otro sitio, actualizarlo allí al cerrar sesión.
