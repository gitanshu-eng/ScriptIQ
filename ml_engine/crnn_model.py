import numpy as np

CRNN_VOCAB = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def decode_ctc_predictions(probs: np.ndarray) -> list:
    """Greedy CTC decoder for CRNN + BiLSTM + CTC probability tensors."""
    results = []
    blank_idx = probs.shape[-1] - 1

    for sample in probs:
        pred_indices = np.argmax(sample, axis=-1)
        decoded_chars = []
        prev_idx = -1
        for idx in pred_indices:
            idx = int(idx)
            if idx != prev_idx and idx != blank_idx and 0 <= idx < len(CRNN_VOCAB):
                decoded_chars.append(CRNN_VOCAB[idx])
            prev_idx = idx
        results.append({"text": "".join(decoded_chars)})

    return results
