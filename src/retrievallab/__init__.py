"""retrieval-lab: two-tower retrieval, FAISS serving and off-policy evaluation."""

import os

# implicit/OpenBLAS oversubscribe badly on small CPU boxes; set this before
# numpy is imported so the warning from implicit's BLAS check disappears.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0"
