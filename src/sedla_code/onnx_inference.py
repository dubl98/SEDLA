"""Bounded-memory ONNX inference. No PyTorch, network definitions or training."""
import numpy as np


def predict_padded(data, session, batch_size=8, block_size=100, halo=10):
    """Map halo-padded features to two central output bands, AOD then IMS.

    Production geometry is 22x1220x1220 -> 144 blocks of 22x120x120 ->
    2x1200x1200. Skip a block if any channel is entirely NaN, zero-fill
    remaining NaNs, and restore the first-input-channel missing-data mask.
    """
    if data.ndim != 3 or data.shape[0] != 22:
        raise ValueError('Expected (22, padded_y, padded_x) float features')
    if halo < 1 or block_size < 1 or batch_size < 1:
        raise ValueError('halo, block_size and batch_size must be positive')
    height, width = data.shape[1]-2*halo, data.shape[2]-2*halo
    if min(height, width) <= 0 or height % block_size or width % block_size:
        raise ValueError('Unpadded dimensions must be positive multiples of block_size')
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != 'tensor(float)':
        raise ValueError('ONNX must have one float32 NCHW input')
    shape = inputs[0].shape
    if len(shape) != 4:
        raise ValueError('ONNX input must be NCHW')
    size = block_size+2*halo
    for actual, expected in zip(shape[1:], [22, size, size]):
        if isinstance(actual, int) and actual != expected:
            raise ValueError(f'ONNX input shape {shape} is incompatible with [N, 22, {size}, {size}]')
    fixed_batch = shape[0] if isinstance(shape[0], int) else None
    count = fixed_batch or batch_size
    if count < 1:
        raise ValueError('Invalid model batch dimension')
    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ValueError('Expected one ONNX output containing [AOD, IMS]')
    result = np.full((2, height, width), np.nan, np.float32)
    blocks, locations = [], []

    def flush():
        if not blocks:
            return
        batch = np.stack(blocks).astype(np.float32)
        real_count = len(batch)
        if fixed_batch and real_count < fixed_batch:
            batch = np.concatenate([batch, np.zeros((fixed_batch-real_count, 22, size, size), np.float32)])
        # Match the archived handling of NaN and infinities at float32 input.
        batch = np.nan_to_num(batch, nan=0.)
        prediction = session.run([outputs[0].name], {inputs[0].name: batch})[0]
        if prediction.shape != (len(batch), 2, block_size, block_size):
            raise ValueError(f'Unexpected ONNX output shape: {prediction.shape}')
        if not np.isfinite(prediction[:real_count]).all():
            raise ValueError('ONNX produced non-finite values for a valid input block')
        for (row, col), values in zip(locations, prediction[:real_count]):
            result[:, row:row+block_size, col:col+block_size] = values
        blocks.clear()
        locations.clear()

    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            block = data[:, row:row+size, col:col+size]
            if np.isnan(block).all(axis=(1, 2)).any():
                continue
            blocks.append(block)
            locations.append((row, col))
            if len(blocks) == count:
                flush()
    flush()
    result[:, np.isnan(data[0, halo:halo+height, halo:halo+width])] = np.nan
    return result
