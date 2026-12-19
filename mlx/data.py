import mlx.core as mx
import numpy as np
import os

DATA_DIR = "data/fineweb_dclm"
_data_cache = {}


def _get_data(split):
    if split not in _data_cache:
        path = os.path.join(DATA_DIR, f'{split}.bin')
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Run prepare_data.py first:\n"
                f"  pip install datasets tiktoken\n"
                f"  python prepare_data.py"
            )
        _data_cache[split] = np.memmap(path, dtype=np.uint16, mode='r')
    return _data_cache[split]


def get_batch(split, config):
    """
    Random batch from tokenized FineWeb+DCLM data.
    Returns: (x, y) each of shape (batch_size, max_seq_len) as mx.array

    Degenerate-window filter: sequences with fewer than 10% unique tokens
    (ASCII art tables, math grids, non-Latin script walls) produce anomalous
    gradients in the TTT inner loop — collinear token embeddings cause the
    causal dot-product matrix to amplify the correction term ~T/2 times,
    generating GradNorm spikes of 30-95×.  We reject and resample them.
    """
    data = _get_data(split)
    seq_len = config.max_seq_len
    max_pos = len(data) - seq_len - 1
    MIN_UNIQUE_RATIO = 0.10
    MAX_RETRIES = 3

    ix = np.random.randint(0, max_pos, size=(config.batch_size,))

    for b in range(config.batch_size):
        for _ in range(MAX_RETRIES):
            chunk = data[ix[b]:ix[b] + seq_len]
            if len(np.unique(chunk)) / seq_len >= MIN_UNIQUE_RATIO:
                break
            ix[b] = np.random.randint(0, max_pos)

    x = np.stack([data[i:i+seq_len].astype(np.int32) for i in ix])
    y = np.stack([data[i+1:i+1+seq_len].astype(np.int32) for i in ix])
    return mx.array(x), mx.array(y)
