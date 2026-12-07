"""Reproducible pipeline stages (run with ``python -m pipelines.<stage>``).

The thread limit is set here, not in ``pipelines.common``: ``python -m
pipelines.train_als`` imports this package before the module body, so OpenBLAS
is configured before numpy/implicit are imported.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
