"""Reproduce public secondary analyses from frozen numeric inputs."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import argparse,json
from tools.secondary_analysis import analyze_lab_sync_qc as Q

def main():
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--verify',action='store_true');g.add_argument('--output-dir',type=Path);args=parser.parse_args()
    output=args.output_dir.resolve() if args.output_dir else None
    try:
        shared=Q.configure(output);C=Q.bootstrap(shared)
        from tools.secondary_analysis import analyze_student_extensions as student,analyze_lab_extensions as lab,analyze_smoothing_sensitivity as smoothing
        student.run();lab.run();verified=smoothing.verify_locked();smoothing.run(verified)
        # Render the final polished student layout from the newly computed values.
        student.refresh_student_figures(overwrite_figures=True)
        checks=Q.compare_exports(C.OUT,('student_cohort','lab_validation','smoothing_sensitivity'))
        C.write_bytes(C.OUT/'SECONDARY_ANALYSIS_SUMMARY.md',(Q.BUNDLED/'SECONDARY_ANALYSIS_SUMMARY.md').read_bytes())
        report=dict(status='passed',analysis='unfiltered_secondary',analytical_exports=len(checks),comparisons=checks,
            locked_replay=verified['fidelity'],note='Public numeric inputs only; bundled files unchanged.')
        C.write_json(C.OUT/'reproduction_report.json',report)
        print(json.dumps(dict(status='passed',analysis='unfiltered_secondary',analytical_exports=len(checks),max_absolute_delta=max(r['max_absolute_delta'] for r in checks)),allow_nan=False,indent=2))
    finally:Q.cleanup()

if __name__=='__main__':main()
