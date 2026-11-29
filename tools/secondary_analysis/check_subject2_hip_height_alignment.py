"""Descriptive hip-height alignment; never changes primary synchronization."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from pathlib import Path
import numpy as np
from tools.secondary_analysis.bootstrap_student_peak_icc import table,run_check
from tools.secondary_analysis.check_upright_z_omission import bounded_interp

def offset_grid():return np.arange(-140,161,dtype=int)/100.

def compute():
    root=Path('outputs/lab_validation/v4/squats1/subject2');rows=[];maxima=[];expected=(.06,.12,.09,.05,.15)
    for ci in range(5):
        camera=f'Cam{ci}';mp=table(root/camera/'mediapipe_biomechanical_angles.csv');lab=table(root/camera/'lab_mot_biomechanical.csv')
        selected=[r for r in mp if 1.4-1e-10<=float(r['time'])<=6.4+1e-10];t=np.array([float(r['time']) for r in selected]);y=-np.array([float(r['midpoint_hip_y_px']) for r in selected]);lt=np.array([float(r['time']) for r in lab]);ly=np.array([float(r['lab_hip_midpoint_y_m']) for r in lab]);assert len(t)==301 and abs(t[0]-1.4)<1e-10 and abs(t[-1]-6.4)<1e-10
        local=[]
        for off in offset_grid():
            z=bounded_interp(t+off,lt,ly);valid=np.isfinite(y)&np.isfinite(z);assert valid.sum()==301
            correlation=float(np.corrcoef(y[valid],z[valid])[0,1]);assert np.isfinite(correlation)
            r=dict(subject='subject2',camera=camera,offset_seconds=float(off),paired_frames=int(valid.sum()),pearson_r=correlation);local.append(r);rows.append(r)
        best=max(local,key=lambda r:r['pearson_r']);assert abs(best['offset_seconds']-expected[ci])<1e-12
        maxima.append(dict(**best,first_frame=int(selected[0]['frame']),last_frame=int(selected[-1]['frame']),first_time=float(t[0]),last_time=float(t[-1])))
    summary=dict(frames_per_camera=301,offset_candidates_per_camera=301,offset_sign='laboratory time = numeric camera time + offset',image_vertical_sign='negative image hip-midpoint y',interpolation='bounded linear; no extrapolation',maxima=maxima,primary_synchronization_changed=False)
    return dict(schema_version=1,analysis='subject2_hip_height_alignment',summary=summary,rows=rows),rows

if __name__=='__main__':run_check(compute,'subject2_hip_height_alignment')
