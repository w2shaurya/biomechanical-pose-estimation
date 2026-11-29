"""Participant-clustered percentile CIs from saved student recording means."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
import argparse,csv,io,json,math,os,re
from pathlib import Path
import numpy as np
PUBLIC_ROOT=Path(__file__).resolve().parents[2]
MEASURES=('right_knee','left_knee','right_hip','left_hip','trunk_inclination','squat_depth')
GROUPS={'straight_on':('Base1','Base2','Base3'),'45_degree':('Base4','Base5','Base6')}
TARGETS={'straight_on':((.788,.957),(.695,.953),(.691,.918),(.674,.928),(.592,.894),(.959,.994)),
         '45_degree':((.863,.988),(.950,.988),(.944,.993),(.910,.993),(.936,.985),(.954,.994))}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))

def table(path):
    with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def sanitize(v):
    if isinstance(v,dict):return {str(k):sanitize(w) for k,w in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [sanitize(w) for w in v]
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(float,np.floating)):return float(v) if math.isfinite(v) else None
    if isinstance(v,Path):
        if v.is_absolute() or '..' in v.parts:raise ValueError('Path must be repository-relative')
        return v.as_posix()
    if isinstance(v,str) and (re.search(r'\b[A-Za-z]:[\\/]',v) or v.startswith(('/', '\\\\'))):raise ValueError('Absolute path rejected')
    return v

def encoded(v):return (json.dumps(sanitize(v),allow_nan=False,indent=2)+'\n').encode('utf-8')

def csv_bytes(rows):
    rows=sanitize(rows);fields=list(dict.fromkeys(k for r in rows for k in r));buf=io.StringIO(newline='');w=csv.DictWriter(buf,fields);w.writeheader()
    for r in rows:w.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    return buf.getvalue().encode('utf-8')

def save_outputs(destination,name,payload,rows):
    destination=Path(destination);paths=[destination/(name+ext) for ext in ('.json','.csv')]
    if any(p.exists() for p in paths):raise FileExistsError('Refusing existing manuscript-check export')
    destination.mkdir(parents=True,exist_ok=True)
    for p,data in zip(paths,(encoded(payload),csv_bytes(rows))):
        with p.open('xb') as f:f.write(data)

def install_guard(destination,name):
    allowed={ (Path(destination)/(name+ext)).resolve() for ext in ('.json','.csv')} if destination else set()
    directory=Path(destination).resolve() if destination else None
    def audit(event,args):
        if event=='open':
            p,mode,flags=args
            if isinstance(p,int) or p is None:return
            writing=(mode and any(x in mode for x in 'wax+')) or (flags and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing and Path(p).resolve() not in allowed:raise PermissionError('Write outside manuscript exports')
            if not writing and Path(p).suffix.lower() in {'.mov','.avi','.mp4','.m4v','.mkv','.webm'}:raise PermissionError('Video access forbidden')
        elif event=='os.mkdir':
            if directory is None or Path(args[0]).resolve()!=directory:raise PermissionError('Unexpected directory creation')
        elif event in {'os.remove','os.rmdir','os.rename','os.chmod','os.utime','os.link','os.symlink'}:raise PermissionError('Input mutation forbidden')
    sys.addaudithook(audit)

def run_check(compute,name):
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--output-dir',type=Path);args=parser.parse_args()
    destination=args.output_dir.resolve() if args.output_dir else None
    canonical=PUBLIC_ROOT/'outputs/secondary_analyses/manuscript_checks'
    if destination and destination.is_relative_to(PUBLIC_ROOT) and destination!=canonical:raise ValueError('Protected public output path')
    main=PUBLIC_ROOT.parent/'Biomechanical Pose Estimation'
    if destination and (destination==main or destination.is_relative_to(main)):raise ValueError('Main folder is read-only')
    os.chdir(PUBLIC_ROOT);install_guard(destination,name);payload,rows=compute()
    if args.verify:
        assert read_json(canonical/(name+'.json'))==sanitize(payload),'Bundled JSON differs from numerical reproduction'
        assert (canonical/(name+'.csv')).read_bytes()==csv_bytes(rows),'Bundled CSV differs from reproduction'
        print(json.dumps(dict(status='passed',analysis=name,summary=sanitize(payload['summary'])),allow_nan=False,indent=2))
    else:save_outputs(destination,name,payload,rows);print(name+': exports created')

def icc_batch(scores):
    scores=np.asarray(scores,float)
    if scores.ndim!=3 or scores.shape[1]<3 or scores.shape[2]<2 or not np.isfinite(scores).all():raise ValueError('Complete participant-by-recording matrices required')
    n,k=scores.shape[1:];gm=scores.mean(axis=(1,2));tm=scores.mean(axis=2);om=scores.mean(axis=1)
    st=k*((tm-gm[:,None])**2).sum(axis=1);so=n*((om-gm[:,None])**2).sum(axis=1);total=((scores-gm[:,None,None])**2).sum(axis=(1,2));error=total-st-so
    error=np.where((error<0)&np.isclose(error,0),0,error);mt=st/(n-1);mo=so/(k-1);me=error/((n-1)*(k-1));den=mt+(k-1)*me+k*(mo-me)/n
    return np.divide(mt-me,den,out=np.full_like(den,np.nan),where=np.isfinite(den)&~np.isclose(den,0))

def cluster_indices(rng,n,resamples):return rng.integers(0,n,size=(resamples,n))

def compute():
    reports={f'participant{i}':read_json(Path('outputs/statistical_analysis')/f'participant{i}'/'repeatability.json') for i in range(1,22)}
    rng=np.random.default_rng(2026);rows=[]
    for group,trials in GROUPS.items():
        for mi,m in enumerate(MEASURES):
            canonical=reports['participant1']['cohort_peak_icc'][group][m];included=canonical['included_participants'];n=len(included)
            assert n==(20 if group=='straight_on' else 19)
            matrix=np.array([[reports[p]['baseline_groups'][group]['peaks'][m]['by_trial'][t]['summary']['mean'] for t in trials] for p in included],float)
            point=float(icc_batch(matrix[None])[0]);assert abs(point-canonical['ICC_A1'])<=1e-12
            values=icc_batch(matrix[cluster_indices(rng,n,10000)]);undefined=int((~np.isfinite(values)).sum());assert undefined==0,'Undefined bootstrap draws; no replacement draws are allowed'
            lower,upper=np.percentile(values,[2.5,97.5],method='linear');expected=TARGETS[group][mi]
            assert (round(float(lower),3),round(float(upper),3))==expected,'Manuscript CI mismatch'
            rows.append(dict(geometry=group,measurement=m,n=n,recordings_per_participant=3,ICC_A1=point,lower_95=float(lower),upper_95=float(upper),target_lower_95=expected[0],target_upper_95=expected[1],undefined_draws=undefined,included_participants=included,recording_means=matrix.tolist()))
    summary=dict(outcomes=12,matched_manuscript_intervals=12,resamples_per_outcome=10000,seed=2026,generator='numpy.random.default_rng (PCG64)',geometry_order=list(GROUPS),measurement_order=list(MEASURES),interval_method='linear percentile 2.5 and 97.5; no redraws')
    return dict(schema_version=1,analysis='bootstrap_student_peak_icc',summary=summary,rows=rows),rows

if __name__=='__main__':run_check(compute,'bootstrap_student_peak_icc')
