"""A0FIX backend wrapper (task card A5 step 1). Thin wrapper: backend.py is NOT edited.

Why: gs_physics/backend.py reads the measured pin profile from a hard-coded literal path
/pscratch/sd/r/olduser/rfr/class_shapes/pin_profile.csv (unreadable here) inside _profile_inertia(), which A0FIX
(--fixed-pins: PIN_PROPS_ON_CAPSULE, PIN_COM 0.0568, PIN_INERTIA 'profile') calls when it builds every pin.
How: backend.py has no path constant, so on import this module
  (1) sets a new module attribute backend.PIN_PROFILE_CSV = our copy (deps_local/class_shapes/pin_profile.csv, sha256 checked),
  (2) replaces backend._profile_inertia by a function with the SAME body that reads backend.PIN_PROFILE_CSV,
      and empties the backend._PI cache. World.build looks _profile_inertia up in the module's globals at call time,
      so every caller (backend, filter, forecaster: all share the one imported `backend` module) uses the copy.
  (3) asserts PIN_HULL_FACETS == 0 (the other reader of the old path, pin_capsule_col's hull branch, is not used by A0FIX).
Import this module BEFORE running anything; then use the forecaster unchanged (a0fix_run.py does).
    import a0fix_backend as AB; AB.set_a0fix()   # = forecaster.py --fixed-pins --rolling-max 0.002
"""
import hashlib
import os
import sys

GS = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/setup/gs_physics'
if GS not in sys.path:
    sys.path.insert(0, GS)
import numpy as _np  # noqa: E402
import backend as B  # noqa: E402

PIN_PROFILE_CSV = '/pscratch/sd/b/bobby/rfr_b/deps_local/class_shapes/pin_profile.csv'
PIN_PROFILE_SHA256 = 'ffd0cc615cf7d15cbbb250f542a4041cc070cfe995d4c62d435afe977607d16a'
assert hashlib.sha256(open(PIN_PROFILE_CSV, 'rb').read()).hexdigest() == PIN_PROFILE_SHA256, 'pin_profile.csv copy changed'
B.PIN_PROFILE_CSV = PIN_PROFILE_CSV


def _profile_inertia(zc):
    """backend._profile_inertia, body unchanged except the file path (backend.PIN_PROFILE_CSV)"""
    if zc not in B._PI:
        pr = _np.loadtxt(B.PIN_PROFILE_CSV, delimiter=",", skiprows=1)
        hh = _np.linspace(0, pr[-1, 0], 4001); rr = _np.interp(hh, pr[:, 0], pr[:, 1]); dm = rr ** 2; tz = _np.trapezoid; M = tz(dm, hh)
        B._PI[zc] = (float(tz((rr ** 2 / 4 + (hh - zc) ** 2) * dm, hh) / M), float(tz(0.5 * rr ** 2 * dm, hh) / M))
    return B._PI[zc]


B._PI.clear()
B._profile_inertia = _profile_inertia
assert B.PIN_HULL_FACETS == 0 and not B.PIN_HULL_DISC

ROLLING_MAX = 0.002
PIN_COM = 0.0568


def set_a0fix():
    """the A0FIX settings exactly as forecaster.main applies --fixed-pins --rolling-max 0.002"""
    B.PRIOR["rolling"] = (0.0, ROLLING_MAX)
    B.PIN_PROPS_ON_CAPSULE = True; B.PIN_COM = PIN_COM; B.PIN_INERTIA = "profile"
    assert B.SPLIT_FIXED is None and B.PIN_HULL_FACETS == 0


def check():
    """values the A0FIX pins get (per unit mass) at the COM: (I horizontal, I axial)"""
    return _profile_inertia(PIN_COM)


if __name__ == '__main__':
    print('csv', B.PIN_PROFILE_CSV, 'inertia per kg at COM', check())
