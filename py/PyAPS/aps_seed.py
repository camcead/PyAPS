"""Seeds for the Monte-Carlo errors, so that two runs on the same data give the same errors."""
import hashlib

import numpy as np


def seed_monte_carlo(*arrays):
    """Seed numpy's global generator from the data of one target (spectrum, errors).

    The same data give the same noise realisations in any process and in any order of the targets.
    Scaled data give other realisations.
    """
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(np.nan_to_num(np.ma.filled(np.ma.asarray(array, dtype="<f8"), 0.0))).tobytes())
    seed = int.from_bytes(digest.digest()[:4], "little")
    np.random.seed(seed)
    return seed
