from __future__ import annotations
import numpy as np
from dataclasses import replace
from scipy.linalg import expm
from scipy.signal import lfilter
from . import physics
LEGACY={'draw':physics.draw,'NOM':physics.NOM,'API':physics.API}
def onset(seed):
    return int(np.random.default_rng(np.random.SeedSequence([int(seed), 193])).choice([120, 144, 168]))

def linear_record(seed, case, q, events):
    normal, meta = LEGACY['draw'](int(seed), case)
    p = replace(LEGACY['NOM'], a=meta['a'], b=meta['b'], c=meta['c'],
                tau=meta['tau'], beta=meta['sensor_mix'])
    gen = np.zeros((5, 5))
    gen[1:4, 1:4] = LEGACY['API']['thermal_matrix'](p)
    gen[:4, 4] = [-1., -p.T0*p.chi, 0., 0.]
    trans = expm(gen)
    state = np.zeros((len(events), 4))
    result = np.repeat(normal[None, :, :], len(events), axis=0)
    mass = np.ones((len(events), 432))
    for t in range(1, 432):
        state = state@trans[:4, :4].T + q[:, t-1, None]*trans[:4, 4]
        result[:, t, 0] += p.p0*(state[:, 0]+state[:, 1]/p.T0)
        result[:, t, 1] += state[:, 3]
        mass[:, t] = 1.+state[:, 0]
    expected = 1.-np.cumsum(q[:, :-1], axis=1)
    np.testing.assert_allclose(mass[:, 1:], expected, rtol=0, atol=1e-12)
    return result, mass, dict(meta, mass_model='linearized fractional inventory', onset=onset(seed))

def nonlinear_record(seed, case, q, events):
    """Paired independent nonlinear generator; q enters both mass and heat."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 194]))
    hours = np.arange(600.)
    period = rng.uniform(18, 72)
    phases = rng.uniform(-np.pi, np.pi, 3)
    ambient = rng.uniform(.6, 1.8)*np.sin(2*np.pi*hours/period+phases[0])
    ambient += .4*np.sin(2*np.pi*hours/137+phases[1])
    ambient += lfilter([.04], [1., -.94], rng.normal(size=len(hours)))
    surface_target = ambient+.5*np.maximum(0., np.sin(2*np.pi*hours/24+phases[2]))**2
    tau_g, tau_w, tau_surface, tau_sensor = rng.uniform(3, 10), rng.uniform(10, 24), rng.uniform(2, 6), rng.uniform(.6, 3)
    mix = rng.uniform(.55, .95)
    noise_p, noise_t = rng.normal(size=600), rng.normal(size=600)
    if case.endswith('colored'):
        noise_p = lfilter([np.sqrt(1-.9**2)], [1., -.9], noise_p)
        noise_t = lfilter([np.sqrt(1-.85**2)], [1., -.85], noise_t)
    bias_p, bias_t = rng.uniform(-8, 8), rng.uniform(-.01, .01)
    gas, wall, surface, sensor = [np.zeros(len(events)) for _ in range(4)]
    mass = np.ones(len(events))
    raw, masses = np.empty((len(events), 432, 2)), np.empty((len(events), 432))
    for t in range(600):
        j = t-168
        active = q[:, j-1] if 1 <= j <= 431 else np.zeros(len(events))
        for _ in range(4):
            coupling = 1+.15*abs(gas-wall)
            dg = coupling*(wall-gas)/tau_g-(8.314/88.)*(293.15+gas)*active
            dw = .15*(gas-wall)/tau_g+(ambient[t]-wall)/tau_w+.12*(surface-wall)
            ds = (surface_target[t]-surface)/tau_surface
            target = mix*gas+(1-mix)*wall
            dsen = (target-sensor)/(tau_sensor*(1+.2*abs(target-sensor)))
            gas += .25*dg; wall += .25*dw; surface += .25*ds; sensor += .25*dsen
            mass *= np.exp(-.25*active)
        if j >= 0:
            raw[:, j, 0] = 500000.*mass*(1+gas/293.15)+bias_p+3.*noise_p[t]
            raw[:, j, 1] = 293.15+sensor+bias_t+.004*noise_t[t]
            masses[:, j] = mass
    np.testing.assert_allclose(masses[:, 1:], np.exp(-np.cumsum(q[:, :-1], axis=1)), rtol=0, atol=3e-13)
    meta = dict(seed=int(seed), case=case, tau_g=tau_g, tau_w=tau_w, tau_surface=tau_surface,
                tau_sensor=tau_sensor, sensor_mix=mix, ambient_period_h=period,
                mass_model='exponential fractional inventory', onset=onset(seed))
    return raw, masses, meta
