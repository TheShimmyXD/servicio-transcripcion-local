# servicio-transcripcion-local

[![CI](https://github.com/TheShimmyXD/servicio-transcripcion-local/actions/workflows/ci.yml/badge.svg)](https://github.com/TheShimmyXD/servicio-transcripcion-local/actions/workflows/ci.yml)

Transcripción de voz **local**, sin nube, con [faster-whisper](https://github.com/SYSTRAN/faster-whisper) en una GPU NVIDIA o en la CPU, para Linux y Windows 11 (Python 3.12 o superior).

Junta en un paquete lo que repetían varios proyectos: dejar cuBLAS y cuDNN de pip al alcance de CTranslate2 (sin CUDA Toolkit ni `sudo`), cargar el modelo eligiendo el dispositivo, transcribir a tramos y a palabras, y medir la GPU con `nvidia-smi`. Lo propio de cada aplicación (captura, VAD en vivo, lotes) se queda en ella.

## Instalación

Desde el wheel adjunto a cada [release](https://github.com/TheShimmyXD/servicio-transcripcion-local/releases) (no necesita git):

```bash
# Con GPU NVIDIA (trae cuBLAS y cuDNN por pip)
pip install "servicio-transcripcion-local[cuda] @ https://github.com/TheShimmyXD/servicio-transcripcion-local/releases/download/v0.1.0/servicio_transcripcion_local-0.1.0-py3-none-any.whl"

# Solo CPU: la misma URL sin [cuda]
```

Cada release lleva también el `.sha256` del wheel. Solo hace falta el driver de NVIDIA; no se instala el CUDA Toolkit.

## Uso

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

Recibe audio float32 mono a 16 kHz (`load_audio` lee un WAV PCM de 16 bits) y devuelve una lista de `Segment(start, end, text, words, avg_logprob)`. Con `words=True`, cada tramo trae sus `Word(start, end, text, probability)`. Opciones: `beam_size`, `vad_filter`, `hotwords` e `initial_prompt` (pistas de vocabulario), `condition_on_previous_text` y `hallucination_silence_threshold` (freno de bucles), y `on_progress`, que recibe el fin de cada tramo en segundos.

### Errores

Todos heredan de `TranscriptionError`:

- `CudaUnavailableError`: se pidió `device="cuda"` (o un índice) y CTranslate2 no ve esa GPU.
- `ModelLoadError`: el modelo no se pudo descargar o cargar.
- `AudioError`: el archivo no existe o no es WAV PCM de 16 bits, mono y 16 kHz.

Para otro formato de audio: `ffmpeg -i entrada -ac 1 -ar 16000 -c:a pcm_s16le salida.wav`.

### GPU

`has_nvidia_smi()`, `gpu_identity()`, `memory_used_mib()` y `VramSampler` (un bloque `with` que guarda las muestras de VRAM y su pico) consultan `nvidia-smi`; sin él no fallan, avisan. `engine_versions()` da las versiones del paquete, del motor y de las librerías CUDA, para registrar cada corrida.

## Desarrollo

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/python -m pytest -q
```

Las pruebas no cargan el motor real: sustituyen `faster_whisper` y `ctranslate2` por falsos, así corren en el CI sin GPU ni modelo.

## Glosario

| Término | Significado |
|---|---|
| tramo (`Segment`) | Fragmento de texto con su inicio y fin en el audio |
| RTF | Tiempo de cómputo dividido por la duración del audio; menor que 1 es más rápido que el tiempo real |
| `compute_type` | Precisión numérica de CTranslate2 (`int8`, `float16`, `int8_float16`) |

## Licencia

[MIT](LICENSE).
