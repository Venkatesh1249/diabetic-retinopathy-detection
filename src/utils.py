"""Small helpers shared by all phases: seeds, device setup, memory, timing."""
import os
import random
import time
from contextlib import contextmanager

import numpy as np


def set_global_seed(seed):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    """Fix every random number generator used in the project.

    deterministic_ops=True also forces TensorFlow operations to be
    deterministic. It is slower, so it is switched on only where needed.
    """
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if deterministic_ops:
        tf.config.experimental.enable_op_determinism()
    return seed


def configure_gpu():
    """Enable memory growth and return the GPUs TensorFlow can see (may be empty)."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # the GPU was already initialised in this session
    return [gpu.name for gpu in gpus]


def gpu_memory_report():
    """Current and peak GPU memory used by TensorFlow in MB (None on CPU)."""
    import tensorflow as tf

    if not tf.config.list_physical_devices("GPU"):
        return None
    info = tf.config.experimental.get_memory_info("GPU:0")
    return {"current_mb": round(info["current"] / 1e6, 1),
            "peak_mb": round(info["peak"] / 1e6, 1)}


def process_memory_mb():
    """Peak RAM used by this Python process in MB (None where not supported)."""
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:          # the 'resource' module does not exist on Windows
        return None


@contextmanager
def timer(label):
    """Usage:  with timer("feature extraction"): ...   prints the time taken."""
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"[time] {label}: {time.perf_counter() - start:.2f} s")
