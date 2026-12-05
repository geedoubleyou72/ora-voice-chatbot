"""`python -m ora` — start the server."""
from __future__ import annotations

import multiprocessing
import os
import sys


def _main() -> None:
    # Windows + spawn: the worker re-imports this package, so guard everything.
    multiprocessing.freeze_support()
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "cache", "numba"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # CUDA JIT cache: any kernel shipped without native sm_120 (5080) code is
    # compiled from PTX on first use. Keep the results in the project with a
    # 4 GB cap so they survive between runs instead of being recompiled
    # (suspected cause of the 0.3 s vs 20 s STT warm-ups). Inherited by the voice worker.
    os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "cache", "cuda"))
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
    try:
        os.makedirs(os.environ["CUDA_CACHE_PATH"], exist_ok=True)
    except OSError:
        pass
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    if "--check" in sys.argv:
        from . import runcheck
        sys.exit(runcheck.main())
    if "--preflight" in sys.argv:
        from . import preflight
        sys.exit(preflight.main())
    if "--paint" in sys.argv:
        from . import paintcheck
        sys.exit(paintcheck.main(sys.argv))
    if "--fonts" in sys.argv:
        from . import fonts
        sys.exit(fonts.main())
    from .app import main
    main()


if __name__ == "__main__":
    _main()
