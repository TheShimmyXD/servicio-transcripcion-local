"""Permite `python -m transcripcion_local`, que es lo que relanza prepare_cuda_libraries en Linux."""

from __future__ import annotations

import sys

from transcripcion_local.cli import main

if __name__ == "__main__":
    sys.exit(main())
