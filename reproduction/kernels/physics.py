from __future__ import annotations
import numpy as np
from dataclasses import dataclass, replace
from scipy.linalg import expm
@dataclass(frozen=True)
class Config:
    R: float = 8.314
    T0: float = 293.15
    p0: float = 500000.
    cv: float = 88.
    volumes: tuple = (1., .01, .002)
    conductances: tuple = (1e-10, 3e-10)
    gas_wall: tuple = (1., .03, .01)
    wall_environment: tuple = (.2, .01, .003)
    wall_capacity: tuple = (50000., 500., 100.)
    tau_seconds: float = 4320.
    dt_seconds: float = 3600.
    points: int = 169
    nominal_annual_loss: float = .006
    eps_p: float = 8.
    eps_t: float = .01
    simulated_calibration_halfwidth_Pa_day: float = .4
@dataclass(frozen=True)
class LocalParameters:
    a: float
    b: float
    c: float
    tau: float
    beta: float
    chi: float
    K_m: float = 1.0
    K_T: float = 1.0
    p0: float = 500000.0
    T0: float = 293.15
    pressure_scale: float = 8.0
    temperature_scale: float = 0.01

def thermal_matrix(p: LocalParameters) -> np.ndarray:
    return np.array([[-p.a, p.a, 0.0],
                     [p.b, -(p.b + p.c), 0.0],
                     [p.beta / p.tau, (1 - p.beta) / p.tau, -1 / p.tau]])

cfg=Config()
CFG=cfg
N0=cfg.p0*cfg.volumes[0]/(cfg.R*cfg.T0)
NOM=LocalParameters(a=3600*cfg.gas_wall[0]/(N0*cfg.cv),b=3600*cfg.gas_wall[0]/cfg.wall_capacity[0],c=3600*cfg.wall_environment[0]/cfg.wall_capacity[0],tau=cfg.tau_seconds/3600,beta=.75,chi=cfg.R/cfg.cv)
TOTAL=432
ONSET=120
def base_trace(seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,17112026]))
    p=replace(NOM,a=NOM.a*rng.uniform(.95,1.05),b=NOM.b*rng.uniform(.95,1.05),
              c=NOM.c*rng.uniform(.95,1.05),tau=NOM.tau*rng.uniform(.9,1.1),beta=rng.uniform(.5,1))
    A=np.zeros((4,4));A[1:,1:]=thermal_matrix(p)
    gen=np.zeros((6,6));gen[:4,:4]=A;gen[2,4]=p.c;gen[:4,5]=[-1,-p.T0*p.chi,0,0]
    F=expm(gen)
    hours=np.arange(168+TOTAL,dtype=float)
    period=rng.uniform(18,60);amp=rng.uniform(.5,1.5);phase=rng.uniform(-np.pi,np.pi,2)
    ambient=amp*np.sin(2*np.pi*hours/period+phase[0])+.25*np.sin(2*np.pi*hours/(.6*period)+phase[1])
    process=np.zeros(len(hours))
    for t in range(1,len(hours)):process[t]=.92*process[t-1]+rng.normal(0,.04)
    ambient+=process
    state=np.r_[rng.uniform(-30,30)/p.p0,rng.uniform(-.2,.2,3),ambient[0],0.]
    z=np.empty((len(hours),4));z[0]=state[:4]
    for t in range(1,len(hours)):
        state[4]=ambient[t-1];state=F@state;z[t]=state[:4]
    pressure=p.p0*(1+z[:,0]+z[:,1]/p.T0)+rng.uniform(-8,8)
    temperature=p.T0+z[:,3]+rng.uniform(-.01,.01)
    pressure+=.8*cfg.eps_p*np.sin(rng.uniform(.15,.5)*hours+rng.uniform(-np.pi,np.pi))+rng.normal(0,1,len(hours))
    temperature+=.8*cfg.eps_t*np.sin(rng.uniform(.15,.5)*hours+rng.uniform(-np.pi,np.pi))+rng.normal(0,.001,len(hours))
    observed=np.column_stack((pressure,temperature))[168:].copy()
    response=np.zeros((TOTAL,4));dz=np.zeros(6);dz[-1]=1.
    for t in range(ONSET+1,TOTAL):dz=F@dz;response[t]=dz[:4]
    unit_loss=np.column_stack((-p.p0*(response[:,0]+response[:,1]/p.T0),-response[:,3]))
    assert np.max(np.abs(response[ONSET:,0]+np.arange(TOTAL-ONSET)))<1e-9
    assert np.min(unit_loss)>-1e-8 and np.all(np.isfinite(observed))
    metadata={'seed':seed,'a':p.a,'b':p.b,'c':p.c,'tau':p.tau,'beta':p.beta}
    return observed,unit_loss,metadata

API={'thermal_matrix':thermal_matrix,'TOTAL':TOTAL,'base_trace':base_trace}
def draw(seed,case):
    rng=np.random.default_rng(np.random.SeedSequence([seed,17112026]))
    p=replace(NOM,a=NOM.a*rng.uniform(.95,1.05),b=NOM.b*rng.uniform(.95,1.05),
              c=NOM.c*rng.uniform(.95,1.05),tau=NOM.tau*rng.uniform(.9,1.1),beta=rng.uniform(.5,1))
    if case=='sensor_tau_x2': p=replace(p,tau=2*p.tau)
    if case=='sensor_mix_half': p=replace(p,beta=.5*p.beta)
    A=np.zeros((4,4));A[1:,1:]=API['thermal_matrix'](p)
    gen=np.zeros((6,6));gen[:4,:4]=A;gen[2,4]=p.c;gen[:4,5]=[-1,-p.T0*p.chi,0,0]
    F=expm(gen)
    hours=np.arange(168+API['TOTAL'],dtype=float)
    period=rng.uniform(18,60);amp=rng.uniform(.5,1.5);phase=rng.uniform(-np.pi,np.pi,2)
    if case=='thermal_period_half': period*=.5
    if case=='thermal_period_double': period*=2
    if case=='thermal_amplitude_x2': amp*=2
    ambient=amp*np.sin(2*np.pi*hours/period+phase[0])+.25*np.sin(2*np.pi*hours/(.6*period)+phase[1])
    process=np.zeros(len(hours))
    for t in range(1,len(hours)): process[t]=.92*process[t-1]+rng.normal(0,.04)
    ambient+=process
    state=np.r_[rng.uniform(-30,30)/p.p0,rng.uniform(-.2,.2,3),ambient[0],0.]
    z=np.empty((len(hours),4));z[0]=state[:4]
    for t in range(1,len(hours)):
        state[4]=ambient[t-1];state=F@state;z[t]=state[:4]
    pressure=p.p0*(1+z[:,0]+z[:,1]/p.T0)+rng.uniform(-8,8)
    temperature=p.T0+z[:,3]+rng.uniform(-.01,.01)
    pressure+=.8*CFG.eps_p*np.sin(rng.uniform(.15,.5)*hours+rng.uniform(-np.pi,np.pi))+rng.normal(0,1,len(hours))
    temperature+=.8*CFG.eps_t*np.sin(rng.uniform(.15,.5)*hours+rng.uniform(-np.pi,np.pi))+rng.normal(0,.001,len(hours))
    raw=np.column_stack((pressure,temperature))[168:].copy()
    if case=='nominal':
        old,_,_=API['base_trace'](seed)
        assert np.array_equal(old,raw)
    meta={'seed':seed,'case':case,'a':p.a,'b':p.b,'c':p.c,'tau':p.tau,'sensor_mix':p.beta,
          'ambient_period_h':period,'ambient_main_amplitude_K':amp}
    return raw,meta
