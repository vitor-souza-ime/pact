"""Shared actuator calibration and speed tracking (not a certified plant model)."""
import math
import numpy as np

HOLD_ENTER=.35
HOLD_EXIT=.45
HOLD_CANDIDATES=(.15,.08,.30,.05,.50,1.)

class BrakeHold:
    """Physical wheel-brake request with hysteresis; never reset pose or velocity."""
    def __init__(self,power=1.):
        if not 0<power<=1:raise ValueError('invalid holding brake')
        self.power=float(power);self.active=False
    def command(self,v,stop_requested):
        if not stop_requested:
            self.active=False;return None
        self.active=v<(HOLD_EXIT if self.active else HOLD_ENTER)
        return -self.power if self.active else None

class Actuator:
    def __init__(self, accel_gain=2.85, brake_gain=12., kp=.4,hold_brake=1.):
        self.accel_gain=accel_gain;self.brake_gain=brake_gain;self.kp=kp
        self.previous_target=None;self.hold=BrakeHold(hold_brake)
    def command(self,a,v,target,emergency=False):
        if not all(math.isfinite(float(z)) for z in (a,v,target)): raise ValueError('nonfinite command')
        hold=self.hold.command(v,emergency or (target<=.03 and a<=0))
        if hold is not None:
            self.previous_target=0.;return hold
        if emergency:
            self.previous_target=0.;return -1.
        correction=0. if self.previous_target is None else self.kp*(self.previous_target-v)/.1
        self.previous_target=target
        desired=a+correction
        if a<=0: desired=min(0.,desired) # feedback cannot turn a requested deceleration into acceleration
        return float(np.clip(desired/(self.accel_gain if desired>=0 else self.brake_gain),-1,.7))

def fit_calibration(samples):
    """Through-origin robust median response, using moving samples only."""
    plus=[a/u for u,v,a in samples if u>.1 and v>.3 and a>0]
    minus=[a/u for u,v,a in samples if u<-.1 and v>.4 and a<0]
    if len(plus)<4 or len(minus)<4:raise RuntimeError('Insufficient moving calibration samples')
    ag,bg=float(np.median(plus)),float(np.median(minus))
    if not (.2<=ag<=20 and .5<=bg<=40):raise RuntimeError(f'Unexpected actuator gains {ag}, {bg}')
    return dict(accel_gain=ag,brake_gain=bg,kp=.4)
