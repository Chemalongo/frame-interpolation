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

## Estado (verificado el 2026-12-11)
- Rama de trabajo: `claude/intelligent-lamport-rjqbqe`. El PR
  Chemalongo/frame-interpolation#1 (solo `CLAUDE.md`) está cerrado y sus commits
  ya están dentro de `origin/main` (main iba 1 commit por delante). Último commit
  upstream de Google: 13-ene-2023.
- 2026-12-11: sustituido `tfa_image.dense_image_warp` en `models/film_net/util.py`
  y `import gin.tf` -> `import gin` en `models/film_net/options.py`. Ver
  "Modernización: hecho y verificado".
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

## Qué hay que modernizar (análisis estático, 2026-12-09)
- **Inferencia** (`eval/interpolator.py`, `eval/interpolator_test.py`): carga un
  SavedModel con `tf.compat.v2.saved_model.load`. No importa `tensorflow_addons`.
  Debería bastar TF actual + absl (no comprobado: ejecución bloqueada, ver abajo).
- ~~`models/film_net/util.py` usa `tfa_image.dense_image_warp`~~ HECHO el
  2026-12-11 (ver abajo). Pendiente: `training/augmentation_lib.py` sigue usando
  `tfa_image.rotate` (solo entrenamiento).
- Pendiente: 7 archivos de entrenamiento/evaluación hacen `import gin.tf`
  (`eval/eval_cli.py`, `losses/losses.py`, `training/{augmentation_lib,
  build_saved_model_cli,data_lib,model_lib,train}.py`). `gin.tf` falla con
  TF >= 2.16 (`tf.estimator` ya no existe). OJO: `training/config/film_net-
  {Style,VGG}.gin` usan `@tf.keras.optimizers.schedules.PiecewiseConstantDecay`,
  que `gin.tf` registraba; hay que registrarlo a mano con
  `gin.external_configurable` en vez de quitar el import sin más.
- Pendiente: `eval/interpolator_cli.py` usa `apache_beam` (DirectRunner) para
  recorrer directorios: un bucle simple lo sustituye y evita fijar beam 2.34.
  `datasets/*` también usan beam (solo para crear TFRecords).
- Pendiente: `requirements.txt` sigue con las versiones de 2021-22.
- Con TF >= 2.16 Keras 3 es el predeterminado y NO admite el estilo del modelo
  (operaciones sueltas de TF sobre tensores simbólicos de Keras: falla en
  `tf.reshape(..., tf.shape(image))`, línea que no se ha tocado). Solución
  verificada: `pip install tf-keras` y ejecutar con `TF_USE_LEGACY_KERAS=1`.

## Modernización: hecho y verificado (2026-12-11)
- Nueva `util.dense_image_warp` (solo operaciones básicas de TF) y test
  `models/film_net/util_test.py` (8 pruebas con respuesta calculable a mano, sin
  depender de tfa): `python3 -m models.film_net.util_test`. Pasan en TF 2.15 y
  TF 2.22 (+ `TF_USE_LEGACY_KERAS=1`).
- Contra la original (`tensorflow_addons` 0.23, TF 2.15), 7 casos (movimientos
  de hasta ±60 px, fuera de borde, 2x2, no cuadrada, 64 canales): diferencia
  máxima **0.0** en eager, `tf.function` de tamaño dinámico y dentro de un
  `tf.keras.Model`. Control negativo: signo invertido, ejes x/y cambiados y
  `round` en lugar de `floor` dan errores de 0.5 a 1.0, así que el examen
  discrimina.
- Modelo FILM completo (7.6 M parámetros, pesos aleatorios, mismos en ambos
  lados), `photos/one.png` y `two.png` recortadas a 384x512: salida del código
  original (TF 2.15 + tfa) y del nuevo (TF 2.22 + tf-keras) **idéntica bit a
  bit**; ~1.7 s por fotograma en CPU. Límite: con pesos aleatorios el movimiento
  es pequeño; desconectar el warp solo cambia la salida en 2e-2 (máx.), así que
  esa prueba pesa menos que las de ±60 px.
- NO verificado: calidad del resultado con pesos entrenados, ni
  `eval/interpolator_test.py` con un SavedModel real (sigue el bloqueo de abajo).
- Reproducir el entorno (efímero, fuera del repo):
  `python3.11 -m venv /home/user/venvs/new && /home/user/venvs/new/bin/pip
  install tensorflow-cpu absl-py gin-config tf-keras`; para comparar con la
  original, otro venv con `tensorflow-cpu==2.15.1 tensorflow-addons==0.23.0
  "numpy<2" absl-py gin-config` y el código de `git archive HEAD`.
- Los pesos de la sesión anterior (`/home/user/pretrained_models/...`) y
  `/home/user/venv311` YA NO EXISTEN (entorno efímero); no hay pesos descargados.

## Bloqueo actual
- Se intentó ejecutar `eval.interpolator_test` con el SavedModel de terceros;
  el clasificador de permisos de la sesión denegó la acción (modelo no
  verificado = código no confiable). **No se ha ejecutado ni verificado nada.**
  Falta decisión del usuario sobre permitirlo.

## Decisiones y trabajo en curso
- 2026-12-09: el usuario eligió 1) crear esta memoria y 2) modernizar para que
  corra con TensorFlow actual en CPU. Criterio: no romper compatibilidad con
  los SavedModel existentes; cambios mínimos y verificables con `photos/`.

## Registro de sesiones
| Fecha | Qué se hizo | Pendiente |
|---|---|---|
| 2026-12-09 | Revisión del repo; sondeo de entorno y de pesos; creado este archivo; análisis de qué modernizar | Decidir si se ejecuta el modelo de terceros; luego sustituir tfa y beam |
| 2026-12-11 | Sustituido el warp de tfa por uno propio + `util_test.py`; `gin.tf` -> `gin` en `options.py`; verificado contra la original (diferencia 0.0) y modelo completo con pesos aleatorios en TF 2.22 | Decidir pesos de terceros; `gin.tf` en 7 archivos de train/eval; `tfa_image.rotate`; beam; `requirements.txt` |

## Notas
- El índice personal `MOVEST_ARCHIVO/INDICE.html` no existe en este repo ni en
  este entorno; si vive en otro sitio, actualizarlo allí al cerrar sesión.
