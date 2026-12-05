"""Shared map-assisted lateral controller; independent of lane-coordinate convention.
Parameters are engineering choices, not a certified physical model.
"""
import math
import numpy as np
from route import angle_delta

# A conservative engineering envelope (m lateral drift / m travelled).
# Separate from the longitudinal governor, common to all methods on MetaDrive.
DRIFT_PER_SPEED = .15

def left_sign(route, s):
    s=float(np.clip(s,0.,route.remaining-.001))
    center,h,lane=route.at(s)
    local,_=lane.local_coordinates(center)
    p=np.asarray(lane.position(local,1.),dtype=float)[:2]-np.asarray(center,dtype=float)[:2]
    cross=math.cos(h)*p[1]-math.sin(h)*p[0]
    if not math.isfinite(cross) or abs(cross)<.5:
        raise RuntimeError('Cannot determine signed lane-offset convention')
    return 1. if cross>0 else -1.

def lateral_command(route,s,heading,offset,v):
    s=float(np.clip(s,0.,route.remaining-.001))
    _,h,_=route.at(s)
    ahead=min(route.remaining-.001,s+max(2.,v))
    _,future_h,_=route.at(ahead)
    curvature=angle_delta(future_h,h)/max(.001,ahead-s)
    left_offset=left_sign(route,s)*offset
    # Positive steering is positive heading rotation (as observed in MetaDrive).
    # Convert the native offset into a world-oriented cross-track error first.
    steer=1.8*angle_delta(h,heading)-.65*left_offset+3.5*curvature
    return float(np.clip(steer,-.5,.5))
