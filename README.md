# servicio-transcripcion-local

[![CI](https://github.com/TheShimmyXD/servicio-transcripcion-local/actions/workflows/ci.yml/badge.svg)](https://github.com/TheShimmyXD/servicio-transcripcion-local/actions/workflows/ci.yml)

Transcripción de voz **local**, sin nube, con [faster-whisper](https://github.com/SYSTRAN/faster-whisper) en una GPU NVIDIA o en la CPU, para Linux y Windows 11 (Python 3.12 o superior). El audio no sale del equipo: lo único que se descarga, una sola vez, es el modelo.

Pensado para transcribir reuniones grabadas **con el permiso de quienes participan** y documentar después los procesos que se cuentan en ellas. Lee MP4, M4A, MP3, WAV, WEBM y demás formatos **sin tener ffmpeg instalado**, así que sirve en equipos corporativos donde no se pueden instalar programas.

Junta en un paquete lo que repetían varios proyectos: dejar cuBLAS y cuDNN de pip al alcance de CTranslate2 (sin CUDA Toolkit ni `sudo`), cargar el modelo eligiendo el dispositivo, transcribir a tramos y a palabras, y medir la GPU con `nvidia-smi`. Lo propio de cada aplicación (captura, VAD en vivo, lotes) se queda en ella.

## Instalación

Desde el wheel adjunto a cada [release](https://github.com/TheShimmyXD/servicio-transcripcion-local/releases) (no necesita git):

```bash
# Con GPU NVIDIA (trae cuBLAS y cuDNN por pip)
pip install "servicio-transcripcion-local[cuda] @ https://github.com/TheShimmyXD/servicio-transcripcion-local/releases/download/v0.2.2/servicio_transcripcion_local-0.2.2-py3-none-any.whl"

# Solo CPU: la misma URL sin [cuda]
```

Cada release lleva también el `.sha256` del wheel. Solo hace falta el driver de NVIDIA; no se instala el CUDA Toolkit.

### En un equipo sin permisos de administrador (Windows corporativo)

Todo va en un entorno virtual del usuario: no pide administrador ni instala programas.

```powershell
git clone https://github.com/TheShimmyXD/servicio-transcripcion-local.git
cd servicio-transcripcion-local
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[cuda]"     # sin GPU NVIDIA: -e .
.venv\Scripts\transcribir --help
```

Probado en un portátil con Windows 11, una NVIDIA T550 de 4 GB y un proxy con inspección TLS (Netskope): pip y la descarga del modelo desde Hugging Face funcionan sin configuración extra y la seguridad del equipo no bloquea las DLL de CUDA. `large-v3-turbo` en `int8` cabe en los 4 GB, carga en unos 4 s desde el caché y transcribe a RTF 0,3: una reunión de una hora tarda unos 20 minutos.

- La primera ejecución descarga el modelo (1,6 GB para `large-v3-turbo`) a `%USERPROFILE%\.cache\huggingface`. Después, `--offline` evita cualquier conexión.
- Sin modo desarrollador, Windows no deja crear enlaces simbólicos y el caché copia los archivos en su lugar. Funciona igual; el comando silencia ese aviso.

## Uso desde la terminal

```powershell
transcribir reunion.mp4
transcribir *.m4a --output-dir transcripciones --hotwords "SAP, radicado, PAC"
transcribir entrevista.mp3 --device cpu --model small --formats txt
python -m transcripcion_local reunion.mp4      # equivalente
```

Carga el modelo una vez y deja junto a cada audio (o en `--output-dir`) un `.txt` con una línea por tramo (`[00:12:05] texto`), que se lee o se pega en otra herramienta para armar los flujos, y un `.srt` para ubicar cada frase junto al video. Si dos audios tienen el mismo nombre con distinta extensión, las salidas llevan la extensión (`reunion_mp4.txt`). Los comodines (`*.m4a`) funcionan también en PowerShell y cmd. Sale con 1 si algún archivo falla, sin detener los demás.

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--model` | `large-v3-turbo` | Modelo; `small` es más rápido y menos preciso |
| `--device` | `auto` | `auto`, `cuda` o `cpu` |
| `--compute-type` | `int8` | Precisión de CTranslate2 |
| `--language` | `es` | Idioma del audio, o `auto` para detectarlo |
| `--hotwords` | ninguna | Vocabulario propio del proceso (siglas, sistemas, nombres), separado por comas. Caben unos 40 tokens (de 10 a 25 términos): se usan los primeros y un aviso dice cuáles se omiten, así que pon primero los más importantes |
| `--formats` | `txt,srt` | Formatos de salida |
| `--output-dir` | carpeta del audio | Dónde escribir las salidas |
| `--no-vad` | VAD activo | Por defecto se saltan los silencios, que en reuniones generan texto inventado |
| `--offline` | descarga si falta | No se conecta: el modelo debe estar en el caché |

## Uso como librería

```python
from pathlib import Path

from transcripcion_local import EngineConfig, load_audio, load_engine, prepare_cuda_libraries

ROOT = Path(__file__).resolve().parent

# En el punto de entrada, antes de cargar el motor. En Linux relanza `python -m main`
# con LD_LIBRARY_PATH; en Windows añade las DLL al proceso.
prepare_cuda_libraries("main", project_root=ROOT)

engine = load_engine(EngineConfig(model="large-v3-turbo", device="auto", compute_type="int8"))
print(engine.device, f"{engine.load_seconds:.1f} s")

for segment in engine.transcribe(load_audio(Path("audio.wav")), language="es", words=True):
    print(f"[{segment.start:6.1f}] {segment.text}")
```

### Configuración (`EngineConfig`)

| Campo | Por defecto | Qué hace |
|---|---|---|
| `model` | `large-v3-turbo` | Nombre de faster-whisper o carpeta de un modelo CTranslate2 |
| `device` | `auto` | `auto` usa la GPU si existe y si no la CPU (con aviso en el log); `cuda` la exige; `cpu` no la toca |
| `device_index` | `0` | Qué GPU usar si hay varias |
| `compute_type` | `int8` | Precisión de CTranslate2; en CPU, `float16` pasa a `int8` |
| `local_files_only` | `False` | `True` no descarga nada: el modelo debe estar en el caché |

### Transcribir (`Engine.transcribe`)

Recibe audio float32 mono a 16 kHz (`load_audio` lo saca de cualquier archivo de audio o video con PyAV y `audio_seconds` da su duración) y devuelve una lista de `Segment(start, end, text, words, avg_logprob)`. Con `words=True`, cada tramo trae sus `Word(start, end, text, probability)`. Opciones: `beam_size`, `vad_filter`, `hotwords` e `initial_prompt` (pistas de vocabulario; `hotwords` se recorta a los primeros términos que caben en 40 tokens, ver `hotwords.py`), `condition_on_previous_text` y `hallucination_silence_threshold` (freno de bucles), y `on_progress`, que recibe el fin de cada tramo en segundos.

### Errores

Todos heredan de `TranscriptionError`:

- `CudaUnavailableError`: se pidió `device="cuda"` (o un índice) y CTranslate2 no ve esa GPU.
- `ModelLoadError`: el modelo no se pudo descargar o cargar.
- `AudioError`: el archivo no existe, no tiene pista de audio o no se puede decodificar.

`to_txt` y `to_srt` (en `transcripcion_local.writers`) convierten la lista de tramos en texto con marcas de tiempo o en subtítulos.

### GPU

`has_nvidia_smi()`, `gpu_identity()`, `memory_used_mib()` y `VramSampler` (un bloque `with` que guarda las muestras de VRAM y su pico) consultan `nvidia-smi`; sin él no fallan, avisan. `engine_versions()` da las versiones del paquete, del motor y de las librerías CUDA, para registrar cada corrida.

## Desarrollo

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/python -m pytest -q
```

En Windows, `.venv\Scripts\` en lugar de `.venv/bin/`.

Las pruebas de audio usan PyAV de verdad (crean M4A y MP4 en una carpeta temporal); las del motor no lo cargan: sustituyen `faster_whisper` y `ctranslate2` por falsos, así corren en el CI sin GPU ni modelo.

## Glosario

| Término | Significado |
|---|---|
| tramo (`Segment`) | Fragmento de texto con su inicio y fin en el audio |
| RTF | Tiempo de cómputo dividido por la duración del audio; menor que 1 es más rápido que el tiempo real |
| `compute_type` | Precisión numérica de CTranslate2 (`int8`, `float16`, `int8_float16`) |

## Licencia

[MIT](LICENSE).
