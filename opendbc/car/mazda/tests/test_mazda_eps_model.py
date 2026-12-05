"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np
import pytest

from opendbc.car.mazda.eps_model import EpsModel, ceiling_counts, ceiling_request, request_for, steady_delivered


class TestStatic:
  # What the 2022 CX-5 was measured to do before the firmware was read (docs/zoompilot/mazda-lateral.md)
  @pytest.mark.parametrize("kph, ceiling", [(10, 1148), (30, 1120), (40, 995), (50, 622), (100, 622)])
  def test_ceiling(self, kph, ceiling):
    assert ceiling_counts(kph) == pytest.approx(ceiling, abs=1)

  @pytest.mark.parametrize("kph, gain", [(20, 1.41), (36, 1.41), (60, 0.94), (120, 0.94)])
  def test_small_request_gain(self, kph, gain):
    assert steady_delivered(300, kph) / 300 == pytest.approx(gain, abs=0.01)

  def test_low_speed_knee(self):
    # past 660 counts the map's slope falls to 0.28; it is flat from 1320
    assert (steady_delivered(990, 20) - steady_delivered(660, 20)) / 330 == pytest.approx(0.28, abs=0.01)
    assert steady_delivered(1321, 20) == pytest.approx(steady_delivered(2000, 20))

  @pytest.mark.parametrize("kph", [10, 30, 38, 42, 45, 48, 60, 100])
  @pytest.mark.parametrize("delivered", [-500, -100, 50, 300, 580])
  def test_request_for_inverts_steady_delivered(self, kph, delivered):
    assert steady_delivered(request_for(delivered, kph), kph) == pytest.approx(delivered, abs=0.5)

  @pytest.mark.parametrize("kph", [10, 36, 40, 45, 50, 80])
  def test_ceiling_request_is_where_delivery_stops(self, kph):
    r = ceiling_request(kph)
    assert steady_delivered(r, kph, 1.) == pytest.approx(ceiling_counts(kph), abs=0.5)
    assert steady_delivered(r - 20, kph, 1.) < ceiling_counts(kph) - 1


class TestDynamic:
  def run(self, model, request, kph, seconds, torque_on=True):
    return [model.step(request, kph, torque_on, 0.01) for _ in range(int(round(seconds / 0.01)))]

  def test_slew_is_933_counts_per_second(self):
    m = EpsModel()
    self.run(m, 0, 80, 3)
    out = self.run(m, 600, 80, 1.0)
    slope = np.diff(out[20:40]).mean() / 0.01
    assert slope == pytest.approx(933, rel=0.02)

  def test_two_second_fade_in(self):
    m = EpsModel()
    out = self.run(m, 300, 80, 3)
    settled = steady_delivered(300, 80, 1.)
    assert out[99] == pytest.approx(0.5 * settled, rel=0.1)  # half way at 1 s
    assert out[-1] == pytest.approx(settled, abs=2)

  def test_fade_out_keeps_delivering_while_blocked(self):
    # LKAS_BLOCK raised, request still held: the torque decays over ~2 s, it does not drop
    m = EpsModel()
    self.run(m, 300, 80, 3)
    out = self.run(m, 300, 80, 1.0, torque_on=False)
    assert 0.5 * out[0] < out[-1] < out[0]

  def test_settles_on_the_speed_limit(self):
    m = EpsModel()
    out = self.run(m, 1200, 80, 4)
    assert out[-1] == pytest.approx(622, abs=1)
