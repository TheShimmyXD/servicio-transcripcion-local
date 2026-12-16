# Changelog

Formato de [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versiones [SemVer](https://semver.org/lang/es/).

## [Sin publicar]

## [0.2.2] - 2026-12-16

### Corregido
- Un vocabulario largo en `--hotwords` (o `hotwords=` de `Engine.transcribe`) hacía fallar la transcripción con «The maximum decoding length must be > 0» a los pocos minutos de audio, y uno algo menor cortaba ventanas enteras sin avisar. faster-whisper suma al prompt hasta 223 tokens de vocabulario y 223 del texto anterior, y Whisper solo admite 448 por ventana. Ahora se usan los primeros términos que caben en 40 tokens y un aviso dice cuáles se omiten. Medido en 22 min de voz: con 326 tokens fallaba; con 80 salía el 86 % de las palabras, con huecos de 20-30 s; con 40, el 97 %, sin huecos.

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
