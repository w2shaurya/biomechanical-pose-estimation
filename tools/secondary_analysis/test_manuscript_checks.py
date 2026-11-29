"""Numerical manuscript reproduction, public isolation, and Markdown integrity."""
from __future__ import annotations
import json,re,subprocess,sys,tempfile,unicodedata
from pathlib import Path
from urllib.parse import unquote,urlsplit
import numpy as np
import pytest
from tools.secondary_analysis import bootstrap_student_peak_icc as B,check_upright_z_omission as U,check_subject2_hip_height_alignment as H
ROOT=Path(__file__).resolve().parents[2]

@pytest.fixture(scope='module')
def bootstrap_result():return B.compute()
@pytest.fixture(scope='module')
def upright_result():return U.compute()
@pytest.fixture(scope='module')
def hip_result():return H.compute()

@pytest.mark.parametrize('group,mi',[(g,i) for g in B.GROUPS for i in range(6)])
def test_manuscript_intervals(bootstrap_result,group,mi):
    row=next(r for r in bootstrap_result[1] if r['geometry']==group and r['measurement']==B.MEASURES[mi])
    assert (round(row['lower_95'],3),round(row['upper_95'],3))==B.TARGETS[group][mi]
    assert row['n']==(20 if group=='straight_on' else 19) and row['undefined_draws']==0
    assert np.array(row['recording_means']).shape==(row['n'],3)

def test_cluster_draws_keep_recording_rows_together():
    matrix=np.arange(60).reshape(20,3);idx=B.cluster_indices(np.random.default_rng(2026),20,7);resampled=matrix[idx]
    assert resampled.shape==(7,20,3)
    assert np.array_equal(np.diff(resampled,axis=2),np.ones((7,20,2)))
    assert np.array_equal(idx,B.cluster_indices(np.random.default_rng(2026),20,7))

def test_bootstrap_rng_order_and_known_endpoint(bootstrap_result):
    result=bootstrap_result[0]
    assert result['summary']['geometry_order']==['straight_on','45_degree']
    assert result['summary']['measurement_order']==list(B.MEASURES)
    assert bootstrap_result[1][0]['lower_95']==pytest.approx(.788020024168845,abs=1e-12)

def test_icc_matches_independent_anova():
    x=np.array([[1.,2.,1.5],[2.,3.,2.5],[4.,5.,4.5],[8.,9.,8.5]])
    from src.smartphone_experiments.analysis_common import icc_a1
    assert B.icc_batch(x[None])[0]==pytest.approx(icc_a1(x),abs=1e-12)
    assert np.isnan(B.icc_batch(np.ones((1,4,3)))[0])

def test_invalid_icc_matrix_is_rejected():
    with pytest.raises(ValueError):B.icc_batch(np.zeros((1,2,3)))
    with pytest.raises(ValueError):B.icc_batch(np.array([[[np.nan]*3]*4]))

def test_upright_selection_and_medians(upright_result):
    p,rows=upright_result
    assert len(p['selected_frames'])==28 and len(rows)==56
    assert len({(r['subject'],r['frame']) for r in rows})==28
    assert len({r['subject'] for r in rows})==9
    assert p['summary']['median_absolute_difference_3d']==pytest.approx(54.332493897294285,abs=1e-10)
    assert p['summary']['median_absolute_difference_xy']==pytest.approx(9.670199413329556,abs=1e-10)
    assert max(r['saved_angle_absolute_delta'] for r in rows)<1e-10

def test_z_omission_geometry_uses_scaled_axes():
    assert U.angle(np.array([0.,0.,0.]),np.array([1.,0.,0.]),np.array([2.,0.,0.]))==180.
    assert np.isnan(U.angle(np.zeros(2),np.zeros(2),np.ones(2)))
    a=np.array([1.,1.,1.])*np.array([200.,100.,200.]);b=np.array([0.,1.,0.])*np.array([200.,100.,200.]);c=np.array([1.,0.,0.])*np.array([200.,100.,200.])
    assert abs(U.angle(a,b,c)-U.angle(a[:2],b[:2],c[:2]))>1.

def test_bounded_interpolation_preserves_out_of_range_nan():
    result=U.bounded_interp([-1.,.5,2.],[0.,1.],[0.,2.]);assert np.isnan(result[[0,2]]).all() and result[1]==1.

@pytest.mark.parametrize('ci,offset',enumerate((.06,.12,.09,.05,.15)))
def test_hip_alignment_maxima(hip_result,ci,offset):
    r=hip_result[0]['summary']['maxima'][ci]
    assert r['camera']==f'Cam{ci}' and r['paired_frames']==301 and r['offset_seconds']==offset
    assert r['first_time']==1.4 and r['last_time']==6.4 and r['pearson_r']>.97

def test_offset_grid_and_sign(hip_result):
    grid=H.offset_grid();assert len(grid)==301 and grid[0]==-1.4 and grid[-1]==1.6
    assert np.allclose(np.diff(grid),.01,atol=1e-14,rtol=0)
    assert len(hip_result[1])==1505 and ' + offset' in hip_result[0]['summary']['offset_sign']

@pytest.mark.parametrize('name,fixture',[('bootstrap_student_peak_icc','bootstrap_result'),('upright_z_omission','upright_result'),('subject2_hip_height_alignment','hip_result')])
def test_bundled_exports_exactly_reproduce(name,fixture,request):
    p,rows=request.getfixturevalue(fixture);base=ROOT/'outputs/secondary_analyses/manuscript_checks'
    assert B.read_json(base/(name+'.json'))==B.sanitize(p)
    assert (base/(name+'.csv')).read_bytes()==B.csv_bytes(rows)

def test_json_nulls_and_path_hygiene():
    assert json.loads(B.encoded({'x':[np.nan,np.inf,2.]}))=={'x':[None,None,2.]}
    with pytest.raises(ValueError):B.encoded({'p':ROOT.resolve()})
    with pytest.raises(ValueError):B.encoded({'p':Path('../outside')})
    assert B.sanitize(Path('outputs/safe.json'))=='outputs/safe.json'

def test_manuscript_export_overwrite_refusal():
    with tempfile.TemporaryDirectory() as d:
        B.save_outputs(Path(d),'check',{'summary':{}},[{'x':1}]);before=(Path(d)/'check.json').read_bytes()
        with pytest.raises(FileExistsError):B.save_outputs(Path(d),'check',{},[])
        assert (Path(d)/'check.json').read_bytes()==before

@pytest.mark.parametrize('runner',['run_all_secondary_analyses.py','analyze_lab_sync_qc.py'])
def test_runner_rejects_existing_and_protected_destinations(runner):
    with tempfile.TemporaryDirectory() as d:
        for target in (Path(d),ROOT/'src',ROOT.parent/'Biomechanical Pose Estimation'):
            result=subprocess.run([sys.executable,'-B',str(ROOT/'tools/secondary_analysis'/runner),'--output-dir',str(target)],capture_output=True,text=True)
            assert result.returncode!=0

def without_code(text):
    text=re.sub(r'(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[^\n]*(?:\n|$)','',text)
    return re.sub(r'(`+).*?\1','',text)

def headings(text):
    counts={};anchors=set(re.findall(r'<(?:a|\w+)\b[^>]*\bid=["\']([^"\']+)',text))
    for raw in re.findall(r'(?m)^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$',text):
        raw=re.sub(r'\[([^]]+)\]\([^)]*\)',r'\1',raw);slug=re.sub(r'[^\w\- ]','',raw.lower()).replace(' ','-');n=counts.get(slug,0);counts[slug]=n+1;anchors.add(slug+(f'-{n}' if n else ''))
    return anchors

def markdown_links(text):
    text=without_code(text);refs={k.strip().casefold():v for k,v in re.findall(r'(?m)^ {0,3}\[([^]]+)\]:\s*<?([^\s>]+)>?',text)}
    links=re.findall(r'!?\[[^]\n]*\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+["\'][^\n]*["\'])?\s*\)',text)
    targets=[a or b for a,b in links]
    for title,key in re.findall(r'!?\[([^]\n]+)\]\[([^]\n]*)\]',text):targets.append(refs.get((key or title).strip().casefold(),'UNDEFINED_REFERENCE'))
    for key,value in refs.items():targets.append(value)
    return targets

def check_markdown_links(root):
    root=Path(root).resolve();failures=[];checked=0
    for source in sorted(root.rglob('*.md')):
        if any(x in source.relative_to(root).parts for x in ('.git','.venv','venv','_runtime','__pycache__')):continue
        for target in markdown_links(source.read_text(encoding='utf-8-sig')):
            parsed=urlsplit(target)
            if parsed.scheme or parsed.netloc:continue
            checked+=1;path=(source.parent/unquote(parsed.path)).resolve() if parsed.path else source
            if not path.is_relative_to(root) or not path.exists():failures.append((source.relative_to(root).as_posix(),target));continue
            if parsed.fragment:
                if path.is_dir():path=path/'README.md'
                if path.suffix.lower()=='.md':valid=path.is_file() and unquote(parsed.fragment) in headings(without_code(path.read_text(encoding='utf-8-sig')))
                else:valid=bool(re.fullmatch(r'L\d+(?:-L\d+)?',parsed.fragment))
                if not valid:failures.append((source.relative_to(root).as_posix(),target))
    return dict(checked_links=checked,broken_links=failures)

def test_markdown_link_checker_handles_encoded_paths_references_and_fragments():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);(root/'my file.md').write_text('# A heading\n# A heading\n',encoding='utf-8')
        (root/'README.md').write_text('[one](my%20file.md#a-heading)\n![image](my%20file.md)\n[two][ref]\n[ref]: my%20file.md#a-heading-1\n```\n[ignored](missing.md)\n```\n[web](https://example.invalid)\n',encoding='utf-8')
        assert check_markdown_links(root)['broken_links']==[]
        (root/'README.md').write_text('[bad](missing.md)\n[bad](my%20file.md#absent)\n',encoding='utf-8');assert len(check_markdown_links(root)['broken_links'])==2

def test_public_markdown_links_and_excluded_references():
    result=check_markdown_links(ROOT);assert result['checked_links']>30 and result['broken_links']==[]
    for p in (ROOT/'outputs/secondary_analyses/SECONDARY_ANALYSIS_SUMMARY.md',ROOT/'outputs/secondary_analyses/lab_validation_sync_qc/LAB_SYNC_QC_SUMMARY.md'):
        assert 'verification/' not in p.read_text(encoding='utf-8')
    assert not (ROOT/'outputs/secondary_analyses/verification').exists()
    assert not (ROOT/'outputs/secondary_analyses/lab_validation_sync_qc/verification').exists()

def test_readme_documents_all_eight_commands():
    text=(ROOT/'README.md').read_text(encoding='utf-8')
    for script in ('bootstrap_student_peak_icc.py','check_upright_z_omission.py','check_subject2_hip_height_alignment.py','run_all_secondary_analyses.py','analyze_lab_sync_qc.py'):
        assert f'python -B tools/secondary_analysis/{script} --verify' in text
    for script in ('run_all_secondary_analyses.py','analyze_lab_sync_qc.py'):assert f'python -B tools/secondary_analysis/{script} --output-dir' in text
    assert '--pytest-target tools/secondary_analysis/test_manuscript_checks.py' in text


def test_export_comparison_keys_only_set_derived_maxima():
    from tools.secondary_analysis import analyze_lab_sync_qc as Q
    rows=[dict(unit='degrees',metric='MAE',phase_method='peak_anchored',value=3.),dict(unit='fraction',metric='outside_baseline_sd_fraction',phase_method='uniform_time',value=.2)]
    left=dict(maximum_median_shifts=rows,ordered=[1.,2.]);right=dict(maximum_median_shifts=list(reversed(rows)),ordered=[1.,2.])
    assert Q.comparable_export(left)==Q.comparable_export(right)
    right['maximum_median_shifts'][0]=dict(right['maximum_median_shifts'][0],value=7.)
    assert Q.comparable_export(left)!=Q.comparable_export(right)
    assert Q.comparable_export(dict(ordered=[2.,1.]))!=Q.comparable_export(dict(ordered=[1.,2.]))
    with pytest.raises(AssertionError):Q.comparable_export(dict(maximum_median_shifts=[rows[0],rows[0]]))
