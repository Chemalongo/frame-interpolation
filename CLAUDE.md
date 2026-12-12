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
Dos sesiones distintas trabajaron en paralelo; esto reúne ambas. Los entornos
(venv, pesos) son efímeros y **no persisten entre sesiones**: hay que recrearlos.

### A. Inferencia con un SavedModel real (sesión con pesos)
Funciona con Python 3.11 + TensorFlow 2.22 (CPU) + numpy 2.4, con el código de
inferencia original, usando el SavedModel "Style" de la copia de Hugging Face
(el usuario autorizó ejecutarlo; entorno efímero sin credenciales).
- Dependencias verificadas: `requirements-inference.txt`. Probado en un venv
  limpio creado solo desde ese archivo: la salida de `eval.interpolator_test` es
  **idéntica byte a byte** a la del venv de trabajo.
- Salida sensata: 768x1024, sin NaN; PSNR contra cada entrada 23,7 dB frente a
  21,1 dB entre las dos entradas. Es una comprobación de cordura, **no** una
  evaluación de calidad contra benchmarks.
- `eval/interpolator_cli.py`: se quitó `apache_beam` (bucle simple por
  directorio; misma lógica). Probado con `--times_to_interpolate 2
  --output_video`: 5 fotogramas (2^2+1) y mp4 h264 1024x768 de 5 frames.
- Tiempo en CPU (4 núcleos): ~11 s por fotograma intermedio a 768x1024.
- Cargar el SavedModel con Keras 3.16 instalado NO necesitó `tf-keras` (usa
  `tf.saved_model.load`, no construye el modelo).

### B. Warp propio sin `tensorflow_addons` (otra sesión)
- Nueva `util.dense_image_warp` (solo operaciones básicas de TF) y test
  `models/film_net/util_test.py` (8 pruebas con respuesta calculable a mano):
  `python3 -m models.film_net.util_test`. Pasan en TF 2.15 y TF 2.22
  (+ `TF_USE_LEGACY_KERAS=1`).
- Contra la original (`tensorflow_addons` 0.23, TF 2.15), 7 casos (movimientos
  de hasta ±60 px, fuera de borde, 2x2, no cuadrada, 64 canales): diferencia
  máxima **0.0** en eager, `tf.function` de tamaño dinámico y dentro de un
  `tf.keras.Model`. Control negativo: signo invertido, ejes x/y cambiados y
  `round` en lugar de `floor` dan errores de 0.5 a 1.0.
- Modelo FILM completo (7.6 M parámetros, pesos aleatorios), fotos recortadas a
  384x512: salida del código original (TF 2.15 + tfa) y del nuevo (TF 2.22 +
  tf-keras) **idéntica bit a bit**; ~1.7 s por fotograma. Límite: con pesos
  aleatorios el movimiento es pequeño (desconectar el warp solo cambia la salida
  en 2e-2), así que pesa menos que las pruebas de ±60 px.
- `options.py`: `gin.tf` -> `gin`.
- Para comparar con la original: venv aparte con `tensorflow-cpu==2.15.1
  tensorflow-addons==0.23.0 "numpy<2" absl-py gin-config` y el código de
  `git archive HEAD`.
- Con TF >= 2.16 Keras 3 es el predeterminado y NO admite el estilo del modelo
  (operaciones sueltas de TF sobre tensores simbólicos de Keras: falla en
  `tf.reshape(..., tf.shape(image))`). Para **construir** el modelo:
  `pip install tf-keras` y `TF_USE_LEGACY_KERAS=1`.

### Pendiente / no verificado (consolidado)
- La combinación A+B (warp nuevo con pesos entrenados reales) **no se ha
  probado**: el warp nuevo solo se probó con pesos aleatorios y el SavedModel
  real solo se probó por la ruta de inferencia, que no pasa por `util.py`.
- 7 archivos de entrenamiento/evaluación hacen `import gin.tf`
  (`eval/eval_cli.py`, `losses/losses.py`, `training/{augmentation_lib,
  build_saved_model_cli,data_lib,model_lib,train}.py`); `gin.tf` falla con
  TF >= 2.16. OJO: `training/config/film_net-{Style,VGG}.gin` usan
  `@tf.keras.optimizers.schedules.PiecewiseConstantDecay`, que `gin.tf`
  registraba; hay que registrarlo a mano con `gin.external_configurable`.
- `training/augmentation_lib.py` sigue usando `tfa_image.rotate` (solo
  entrenamiento).
- `datasets/*` siguen usando `apache_beam` (solo para crear TFRecords).
- `requirements.txt` sigue con las versiones de 2021-22 (TF 2.6): es el de
  entrenamiento/benchmarks; para inferir usar `requirements-inference.txt`.
- `eval/eval_cli.py`, `training/*` y `datasets/*`: no probados (requieren
  datasets y, para entrenar, GPU).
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
  intacto (sigue siendo el de entrenamiento/benchmarks, con TF 2.6). Otra
  sesión, en paralelo, sustituyó el warp de tfa (ver B).

## Registro de sesiones
| Fecha | Qué se hizo | Pendiente |
|---|---|---|
| 2026-12-09 | Revisión del repo; sondeo de entorno y de pesos; creado este archivo; análisis de qué modernizar | (resuelto después, ver filas siguientes) |
| 2026-12-11 (A) | Autorizada la ejecución; inferencia verificada en TF 2.22/CPU con SavedModel real; beam fuera del CLI; `requirements-inference.txt`; `.gitignore` | Ver "Pendiente consolidado" |
| 2026-12-11 (B) | Warp de tfa sustituido por uno propio + `util_test.py`; `gin.tf` -> `gin` en `options.py`; verificado contra la original (diferencia 0.0) y modelo completo con pesos aleatorios | Ver "Pendiente consolidado" |

## Notas
- El índice personal es `MOVETS_ARCHIVO/INDICE.html` (la grafía correcta es
  MOVETS, no MOVEST). Comprobado el 2026-12-11: **no está** en este repo, ni en
  el disco de la sesión, ni en Google Drive (carpeta `MOVETS` con DOCS, VIDEOS
  LONGO NOISE, BAILARÍN LUMINOSO, BAILARINA DE LUZ y un zip; ningún
  `INDICE.html`). Probablemente vive en el ordenador del usuario, al que esta
  sesión solo accede si el usuario confirma la confianza en la app. Actualizarlo
  allí al cerrar sesión.
