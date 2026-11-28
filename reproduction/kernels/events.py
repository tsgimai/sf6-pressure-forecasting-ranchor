from __future__ import annotations
import numpy as np
from . import generation
COVERED=('nominal','thermal_period_double','thermal_amplitude_x2','sensor_tau_x2')
STRESS=('nonlinear_surface','nonlinear_surface_colored')
CASES=COVERED+STRESS
B={'COVERED':COVERED,'CASES':CASES}
GEN={'linear_record':generation.linear_record,'nonlinear_record':generation.nonlinear_record}
DURATIONS=(2,6,12,24)
TOTALS=(.001,.003,.006)
SCENARIOS=tuple((d,a) for d in DURATIONS for a in TOTALS)
CONDS=[(0.,0)]+[(a,d) for a in (500.,1000.) for d in (1,2,3)]
H=np.array([1,3,6])
def offsets(d):
    return sorted(set([-6, 0, 1, int(np.ceil(d / 4)), int(np.ceil(d / 2)),
                       int(np.ceil(3 * d / 4)), d - 1, d, d + 1, d + 3, d + 6, d + 12]))

def phase(o, d):
    return "pre" if o < 0 else "onset" if o == 0 else "ongoing" if o < d else "ended"

def specification(seed):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 871]))
    return dict(seed=int(seed), start=int(rng.integers(120, 181)),
                pulse_offsets=[-1, 3, 9, 17, 29, 41],
                signs=rng.choice([-1., 1.], 6).tolist())

def errors(sc):
    out = np.zeros((len(CONDS), 432))
    for ci, (amplitude, duration) in enumerate(CONDS):
        for offset, sign in zip(sc["pulse_offsets"], sc["signs"]):
            t = sc["start"] + offset
            out[ci, t:t + duration] += amplitude * sign
    return out

def record(seed, case):
    sc = specification(seed)
    q = np.zeros((1 + len(SCENARIOS), 432))
    for j, (d, total) in enumerate(SCENARIOS):
        q[j + 1, sc["start"]:sc["start"] + d] = total / d
    fn = GEN["linear_record"] if case in B["COVERED"] else GEN["nonlinear_record"]
    raw, mass, _ = fn(int(seed), case, q, tuple(["normal"] + [f"mass_{j}" for j in range(12)]))
    assert raw.shape == (13, 432, 2)
    np.testing.assert_array_equal(raw[1:, :sc["start"] + 1],
                                  np.repeat(raw[:1, :sc["start"] + 1], 12, axis=0))
    expected = 1 - np.cumsum(q[:, :-1], axis=1) if case in B["COVERED"] else np.exp(-np.cumsum(q[:, :-1], axis=1))
    np.testing.assert_allclose(mass[:, 1:], expected, rtol=0, atol=1e-12)
    return raw, mass, q, sc
