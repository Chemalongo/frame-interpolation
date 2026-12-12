# Copyright 2022 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for the film_net warp utilities.

Every expected value below can be worked out by hand, so the tests do not need
any reference implementation. Run with:
  python3 -m models.film_net.util_test
"""
from absl.testing import absltest
import numpy as np
import tensorflow as tf

from . import util


def _image(height=5, width=6, channels=1, batch=1):
  """A deterministic image whose pixels are all different."""
  values = np.arange(batch * height * width * channels, dtype=np.float32)
  return values.reshape(batch, height, width, channels)


def _flow(dy, dx, like):
  """A constant (dy, dx) flow field with the spatial size of `like`."""
  flow = np.zeros(like.shape[:3] + (2,), np.float32)
  flow[..., 0], flow[..., 1] = dy, dx
  return flow


class DenseImageWarpTest(absltest.TestCase):
  """dense_image_warp: output[y, x] = image[y - flow_y, x - flow_x]."""

  def test_zero_flow_is_identity(self):
    image = _image(channels=3)
    warped = util.dense_image_warp(image, _flow(0, 0, image))
    np.testing.assert_array_equal(warped.numpy(), image)

  def test_integer_flow_shifts_and_replicates_border(self):
    image = _image()
    # Look one row up: rows move down, the first row is repeated.
    warped = util.dense_image_warp(image, _flow(1, 0, image)).numpy()
    expected = np.concatenate([image[:, :1], image[:, :-1]], axis=1)
    np.testing.assert_array_equal(warped, expected)
    # Look two columns to the left: columns move right, first one is repeated.
    warped = util.dense_image_warp(image, _flow(0, 2, image)).numpy()
    expected = np.concatenate([image[:, :, :1]] * 2 + [image[:, :, :-2]],
                              axis=2)
    np.testing.assert_array_equal(warped, expected)

  def test_half_pixel_flow_averages_neighbours(self):
    image = _image()
    warped = util.dense_image_warp(image, _flow(0, 0.5, image)).numpy()
    expected = image.copy()
    expected[:, :, 1:] = 0.5 * (image[:, :, 1:] + image[:, :, :-1])
    np.testing.assert_allclose(warped, expected, atol=1e-6)

  def test_far_out_of_range_lookups_clamp_to_the_corner(self):
    image = _image()
    warped = util.dense_image_warp(image, _flow(-100, -100, image)).numpy()
    np.testing.assert_array_equal(warped, np.full_like(image, image[0, -1, -1]))

  def test_batch_elements_and_channels_are_independent(self):
    image = _image(batch=2, channels=3)
    flow = np.concatenate([_flow(1, 0, image[:1]), _flow(0, -1, image[1:])])
    together = util.dense_image_warp(image, flow).numpy()
    for b in range(2):
      alone = util.dense_image_warp(image[b:b + 1], flow[b:b + 1]).numpy()
      np.testing.assert_array_equal(together[b:b + 1], alone)

  def test_works_with_unknown_spatial_size_in_a_graph(self):
    image = _image(channels=2)
    flow = _flow(0.25, -0.75, image)
    graph_fn = tf.function(
        util.dense_image_warp,
        input_signature=[
            tf.TensorSpec([None, None, None, 2], tf.float32),
            tf.TensorSpec([None, None, None, 2], tf.float32)
        ])
    np.testing.assert_allclose(
        graph_fn(image, flow).numpy(),
        util.dense_image_warp(image, flow).numpy(),
        atol=1e-6)


class WarpTest(absltest.TestCase):
  """warp: output[y, x] = image[y + flow[y, x, 1], x + flow[y, x, 0]]."""

  def test_flow_is_ordered_x_then_y(self):
    image = _image()
    flow = np.zeros(image.shape[:3] + (2,), np.float32)
    flow[..., 0] = 1.0  # dx = +1, dy = 0: look one pixel to the right.
    warped = util.warp(image, flow).numpy()
    expected = np.concatenate([image[:, :, 1:], image[:, :, -1:]], axis=2)
    np.testing.assert_array_equal(warped, expected)

    flow = np.zeros(image.shape[:3] + (2,), np.float32)
    flow[..., 1] = 1.0  # dx = 0, dy = +1: look one pixel down.
    warped = util.warp(image, flow).numpy()
    expected = np.concatenate([image[:, 1:], image[:, -1:]], axis=1)
    np.testing.assert_array_equal(warped, expected)

  def test_keeps_the_shape_of_the_image(self):
    image = _image(batch=3, channels=4)
    warped = util.warp(image, np.zeros(image.shape[:3] + (2,), np.float32))
    self.assertEqual(warped.shape, image.shape)


if __name__ == '__main__':
  absltest.main()
