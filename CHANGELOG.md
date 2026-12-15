# Changelog

Formato de [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versiones [SemVer](https://semver.org/lang/es/).

## [0.2.1] - 2026-12-15

### Corregido
- `prepare_cuda_libraries` en Windows registra las carpetas de cuBLAS y cuDNN con `os.add_dll_directory` aunque ya estén en el PATH. Un proceso hijo hereda el PATH de un padre ya preparado (un banco que lanza la consola), pero no esas carpetas, y CTranslate2 no encuentra cuBLAS por el PATH: fallaba con «cublas64_12.dll is not found».

## [0.2.0] - 2026-12-15

### Agregado
- Comando `transcribir` (y `python -m transcripcion_local`): una o varias grabaciones a `.txt` con marcas de tiempo y `.srt`, con modelo, dispositivo, idioma, vocabulario (`--hotwords`), VAD y modo sin conexión; expande comodines también en PowerShell y cmd.
- `to_txt`, `to_srt` y `audio_seconds`.

### Cambiado
- `load_audio` lee cualquier formato de audio o video (MP4, M4A, MP3, WEBM, WAV a cualquier frecuencia...) con PyAV y lo convierte a mono 16 kHz: ya no hace falta ffmpeg instalado, que en equipos corporativos no se puede instalar.

## [0.1.0] - 2026-12-15

### Agregado
- `load_engine(EngineConfig)`: carga faster-whisper en `auto`, `cuda` o `cpu`, con índice de GPU y precisión; `auto` sin GPU pasa a CPU con aviso.
- `Engine.transcribe`: tramos y, con `words=True`, palabras con tiempos; pistas de vocabulario y freno de bucles.
- `prepare_cuda_libraries`: cuBLAS y cuDNN de pip al alcance de CTranslate2 en Linux y Windows.
- `load_audio`, `engine_versions` y consultas a `nvidia-smi` (`VramSampler`, `gpu_identity`).
- Errores bajo `TranscriptionError`: `CudaUnavailableError`, `ModelLoadError`, `AudioError`.
