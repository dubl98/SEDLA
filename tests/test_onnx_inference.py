"""In-memory ONNX geometry tests. No trained model and no ONNX file is saved."""
import numpy as np
import pytest
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

from sedla_code.onnx_inference import predict_padded


def crop_session(block=4, halo=1, batch=None):
    size = block+2*halo
    constants = [helper.make_tensor(name, TensorProto.INT64, [4], values)
                 for name, values in [('starts', [0, 0, halo, halo]),
                                      ('ends', [2147483647, 2, halo+block, halo+block]),
                                      ('axes', [0, 1, 2, 3])]]
    graph = helper.make_graph(
        [helper.make_node('Slice', ['input', 'starts', 'ends', 'axes'], ['output'])],
        'untrained_geometry_fixture',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [batch, 22, size, size])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch, 2, block, block])],
        initializer=constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=9)
    onnx.checker.check_model(model)
    return ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])


@pytest.mark.parametrize('fixed_batch', [None, 3])
def test_exact_spatial_mapping_and_final_short_batch(fixed_batch):
    data = np.arange(22*10*10, dtype='float32').reshape(22, 10, 10)
    result = predict_padded(data, crop_session(batch=fixed_batch), batch_size=3, block_size=4, halo=1)
    np.testing.assert_array_equal(result, data[:2, 1:-1, 1:-1])


def test_missing_central_pixel_masks_both_outputs():
    data = np.ones((22, 6, 6), np.float32)
    data[0, 2, 3] = np.nan
    result = predict_padded(data, crop_session(), block_size=4, halo=1)
    assert np.isnan(result[:, 1, 2]).all()
    assert np.isfinite(result).sum() == 30


def test_one_entirely_missing_channel_skips_block():
    data = np.ones((22, 6, 6), np.float32)
    data[13] = np.nan
    result = predict_padded(data, crop_session(), block_size=4, halo=1)
    assert np.isnan(result).all()


def test_production_size_144_blocks_is_exact():
    # Broadcast avoids materializing 22 independent large feature planes.
    plane = np.arange(1220*1220, dtype='float32').reshape(1220, 1220)
    data = np.broadcast_to(plane, (22, 1220, 1220))
    result = predict_padded(data, crop_session(block=100, halo=10))
    np.testing.assert_array_equal(result[0], plane[10:-10, 10:-10])
    np.testing.assert_array_equal(result[1], plane[10:-10, 10:-10])


def test_wrong_input_channels_are_rejected():
    with pytest.raises(ValueError, match='22'):
        predict_padded(np.ones((18, 6, 6)), crop_session(), block_size=4, halo=1)
