"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
# The camera-torque path of the 2022 CX-5 EPS (application KSD5-3210X-C-00), read from its flash.
# ROM addresses are given so every constant can be checked against the image; the full write-up is
# docs/zoompilot/mazda-lateral.md, "The EPS firmware model".
#
# Path, one 4 ms EPS tick at a time:
#   u = (request) x 1.4297                          LkIn+6
#   first-order low-pass, 55 ms                     k 0x5662C
#   x = u x 3103/1024, 17 x 10 speed map, x4        axis 0x56D00, rows 0x56D22 (+0x200 variant 2)
#   + friction 128 x sign(change), low-pass 0.64 s  0x5677E, k 0x565CC
#   first-order low-pass, 18 ms                     k 0x565D6
#   x fade (0 -> 1 over 2 s on each entry to torque)
#   x hardware scale 344/1024, clamp +-1724         0x55104, 0x56654
#   slew 169490/32768 units per tick                0x56620
#   clamp +-limit(speed)                            axis 0x5665A, values 0x5666C
# 0x241 LKAS_EFFECTIVE = units x 0x1718/32768 raw10, x4 in the DBC: units x 0.7217 counts.

from functools import cache

import numpy as np

from opendbc.car import rate_limit

EPS_TICK = 0.004  # s

REQ_GAIN = 0x5B8 / 1024  # request counts -> internal units
MAP_GAIN = 3103 / 1024   # internal units -> map axis
MAP_OUT_GAIN = 4
MAP_CLAMP = 0x199C       # on map output plus friction
HW_SCALE = 344 / 1024    # computed at init from 0x55104; 344 in the RAM snapshot
FRICTION = 128
OUT_SCALE = MAP_OUT_GAIN * HW_SCALE  # map value -> output units
FRICTION_UNITS = FRICTION * HW_SCALE
UNITS_TO_COUNTS = 0x1718 / 32768 * 4

MAP_X = np.array([0, 715, 1430, 2145, 2860, 4289, 5719, 7149, 8579], dtype=float)
# km/h; the EPS stores 0.5 km/h units [10, 20, 40, 60, 80, 100, 120, 280, 320, 360]
MAP_SPEED = np.array([5., 10., 20., 30., 40., 50., 60., 140., 160., 180.])
_LOW = [0, 240, 480, 720, 960, 1056, 1152, 1152, 1152]
_MID = [0, 160, 320, 480, 640, 704, 768, 768, 768]
MAP_ROWS = np.array([_LOW] * 5 + [_MID] * 3 +
                    [[0, 141, 282, 422, 563, 640, 717, 717, 717],
                     [0, 96, 192, 288, 384, 512, 640, 730, 819]], dtype=float)
_ROW_INDEX = np.arange(len(MAP_SPEED), dtype=float)

LIMIT_SPEED = np.array([10., 20., 30., 40., 50., 60., 80., 100., 120.])  # km/h
LIMIT_UNITS = np.array([1724., 1724., 1552., 1379., 862., 862., 862., 862., 862.])
OUT_CLAMP_UNITS = 1724.

K_IN = 2380 / 32768
K_OUT = 7282 / 32768
K_FRICTION = 206 / 32768
FRICTION_MIN_U = 6  # |filtered request| below this holds no friction sign
SLEW_UNITS = 169490 / 32768
FADE_TICKS = 500
FADE_DECAY = 65 / 32768


def _clip(x: float, lim: float) -> float:
  return min(lim, max(-lim, x))


def _map_row(speed_kph: float) -> np.ndarray:
  """The map's positive half at this speed, blended between rows like the EPS's."""
  f = float(np.interp(speed_kph, MAP_SPEED, _ROW_INDEX))
  i = min(int(f), len(MAP_SPEED) - 2)
  w = f - i
  return MAP_ROWS[i] * (1. - w) + MAP_ROWS[i + 1] * w


def _map_value(x: float, row: np.ndarray) -> float:
  """The odd-symmetric map at one speed's row."""
  return float(np.copysign(np.interp(abs(x), MAP_X, row), x))


def limit_units(speed_kph: float) -> float:
  return float(np.interp(speed_kph, LIMIT_SPEED, LIMIT_UNITS))


def steady_delivered(request: float, speed_kph: float, friction_sign: float = 0.) -> float:
  """Settled LKAS_EFFECTIVE, in counts, for a held request with the fade complete."""
  units = _map_value(request * REQ_GAIN * MAP_GAIN, _map_row(speed_kph)) * OUT_SCALE + friction_sign * FRICTION_UNITS
  return _clip(units, limit_units(speed_kph)) * UNITS_TO_COUNTS


def ceiling_counts(speed_kph: float) -> float:
  """Most torque the EPS will deliver at this speed, friction helping, in counts."""
  return min(_map_row(speed_kph)[-1] * OUT_SCALE + FRICTION_UNITS, limit_units(speed_kph)) * UNITS_TO_COUNTS


def request_for(delivered: float, speed_kph: float, friction_sign: float = 0.) -> float:
  """Smallest request whose settled delivery is `delivered` counts. Past the map's plateau or the
  speed limit it returns the request that first reaches the ceiling, never more."""
  sign = 1. if delivered >= 0 else -1.
  curve = (_map_row(speed_kph) * OUT_SCALE + friction_sign * sign * FRICTION_UNITS) * UNITS_TO_COUNTS
  top = min(curve[-1], limit_units(speed_kph) * UNITS_TO_COUNTS)
  target = min(abs(delivered), top)
  # the map is flat past its plateau: stop at its first point
  first_top = int(np.argmax(curve >= top - 1e-9))
  x = np.interp(target, curve[:first_top + 1], MAP_X[:first_top + 1])
  return sign * x / (REQ_GAIN * MAP_GAIN)


def ceiling_request(speed_kph: float) -> float:
  """The request at which the EPS stops giving more torque, with its friction term helping."""
  return request_for(np.inf, speed_kph, 1.)


class EpsModel:
  """Dynamic model of the EPS's camera torque, stepped at the EPS's own 4 ms tick."""

  def __init__(self):
    self.u_filt = 0.
    self.fric_sign = 0.
    self.fric = 0.
    self.s_filt = 0.
    self.fade = 0.
    self.out = 0.
    self.time_debt = 0.

  def _tick(self, request: float, row: np.ndarray, lim: float, torque_on: bool):
    d = request * REQ_GAIN - self.u_filt
    self.u_filt += K_IN * d
    if abs(self.u_filt) <= FRICTION_MIN_U:
      self.fric_sign = 0.
    elif d:
      self.fric_sign = 1. if d > 0 else -1.
    self.fric += K_FRICTION * (self.fric_sign * FRICTION - self.fric)

    s = _clip(_map_value(self.u_filt * MAP_GAIN, row) * MAP_OUT_GAIN + self.fric, MAP_CLAMP)
    self.s_filt += K_OUT * (s - self.s_filt)

    if torque_on:
      self.fade = min(1., self.fade + 1. / FADE_TICKS)
    else:
      self.fade -= FADE_DECAY * self.fade

    target = _clip(self.fade * self.s_filt * HW_SCALE, OUT_CLAMP_UNITS)
    self.out = _clip(rate_limit(target, self.out, -SLEW_UNITS, SLEW_UNITS), lim)

  def step(self, request: float, speed_kph: float, torque_on: bool, dt: float) -> float:
    """Advance by dt seconds of a held request and speed; returns delivered counts."""
    self.time_debt += dt
    if self.time_debt >= EPS_TICK - 1e-9:
      row, lim = _map_row(speed_kph), limit_units(speed_kph)
      while self.time_debt >= EPS_TICK - 1e-9:
        self._tick(request, row, lim, torque_on)
        self.time_debt -= EPS_TICK
    return self.delivered

  @property
  def delivered(self) -> float:
    return self.out * UNITS_TO_COUNTS


@cache
def ceiling_request_lookup(steer_max: float) -> tuple[tuple[float, ...], tuple[int, ...]]:
  """(speed m/s, request counts): the request past which the EPS delivers no more, by speed,
  no higher than steer_max. 1 km/h steps through the map's 40-50 km/h blend and the limit's fall,
  inner points of flat runs dropped. It holds from 140 km/h, where the map's rows start to flatten
  and the same delivery would need a larger request: the lookup stays monotone and errs low there."""
  kph = [float(k) for k in range(61)] + [140.]
  vals = [int(round(min(steer_max, ceiling_request(k)))) for k in kph]
  keep = [i for i in range(len(kph)) if i in (0, len(kph) - 1) or not (vals[i - 1] == vals[i] == vals[i + 1])]
  return tuple(kph[i] / 3.6 for i in keep), tuple(vals[i] for i in keep)
