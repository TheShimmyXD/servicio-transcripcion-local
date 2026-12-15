# Changelog

Formato de [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); versiones [SemVer](https://semver.org/lang/es/).

## [0.1.0] - sin publicar

### Agregado
- `load_engine(EngineConfig)`: carga faster-whisper en `auto`, `cuda` o `cpu`, con índice de GPU y precisión; `auto` sin GPU pasa a CPU con aviso.
- `Engine.transcribe`: tramos y, con `words=True`, palabras con tiempos; pistas de vocabulario y freno de bucles.
- `prepare_cuda_libraries`: cuBLAS y cuDNN de pip al alcance de CTranslate2 en Linux y Windows.
- `load_audio`, `engine_versions` y consultas a `nvidia-smi` (`VramSampler`, `gpu_identity`).
- Errores bajo `TranscriptionError`: `CudaUnavailableError`, `ModelLoadError`, `AudioError`.
