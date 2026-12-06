"""Export Figures 1, 2 and S1 from frozen JSON outputs; never rerun analyses.

Usage (examples from the repository root; inputs are independent of cwd)::

    python -B tools/secondary_analysis/export_publication_figures.py
    python -B tools/secondary_analysis/export_publication_figures.py --output-dir outputs/figure_reproduction

Relative destinations are repository-relative. Destinations must resolve inside
this repository. Existing target files are always refused, including symlinks.
No existing plotting/analysis helper is imported (some create runtime folders).

Provenance: analyze_lab_sync_qc.py's render() and
analyze_student_extensions.py's plot_phase_deviations(). Figure 1's original
in-memory trial array is reproduced by selecting saved MAE_degrees values and
inserting the QC NaNs; no numerical metric is recalculated. Figure 2's pointwise
median/q25/q75 and S1's bias/range/nRMSE are already saved. There is no filtering
by outcome, smoothing, synchronization fitting, or percentile recomputation.
"""
from __future__ import annotations

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sys.path.insert(0, str(_PublicPath(__file__).resolve().parents[2]))
from tools.secondary_analysis import assemble_publication_figures as PUBLIC_RELEASE

import argparse
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
# tools/secondary_analysis/<script> is two directories below the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path("outputs/publication_figures")
DPI = 300
SPECS = {
    "lab_paired_camera_errors_publication.png": (6.11, 4.00, 1833, 1200),
    "student_signed_phase_deviations_publication.png": (6.11, 5.60, 1833, 1680),
    "lab_depth_bias_and_range_publication.png": (5.85, 6.40, 1755, 1920),
}
CAMERAS = {"Cam0": -70, "Cam1": -45, "Cam2": 0, "Cam3": 45, "Cam4": 70}
SUBJECTS = ("subject2", "subject3", "subject4", "subject5", "subject7",
            "subject8", "subject9", "subject10", "subject11")
EXCLUDED = {("subject2", "Cam1"), ("subject2", "Cam3"), ("subject2", "Cam4")}
PANELS = (
    ("right_hip", "Height1", "Low camera (right hip estimate)"),
    ("left_hip", "Height1", "Low camera (left hip estimate)"),
    ("right_knee", "Distance2", "Far distance (right knee)"),
    ("left_knee", "Distance2", "Far distance (left knee)"),
)
SOURCES = {
    "manifest": "outputs/secondary_analyses/lab_validation_sync_qc/qc_exclusion_manifest.json",
    "knees": "outputs/secondary_analyses/lab_validation/paired_camera_errors.json",
    "phase": "outputs/secondary_analyses/student_cohort/phase_and_tempo_diagnostics.json",
    "depth": "outputs/secondary_analyses/lab_validation_sync_qc/depth_bias_and_ranges_qc.json",
}


def _read_json(relative_path):
    def reject(token):
        raise ValueError(f"Nonstandard JSON numeric token: {token}")
    return json.loads((REPO_ROOT / relative_path).read_text(encoding="utf-8"), parse_constant=reject)


def _index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"Duplicate saved record: {key}")
        result[key] = row
    return result


def _number(value, *, nullable=False):
    if value is None and nullable:
        return float("nan")
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Expected a finite saved number, got {value!r}")
    return float(value)


def load_figure_data():
    """Select saved values and preserve QC gaps, without importing pipelines."""
    docs = {name: _read_json(path) for name, path in SOURCES.items()}
    manifest = docs["manifest"]
    if ["subject2", *manifest["complete_subjects"]] != list(SUBJECTS):
        raise ValueError("Unexpected QC subject order/cohort")
    retained = _index(manifest["retained_trials"], ("subject", "camera"))
    expected = {(s, c) for s in SUBJECTS for c in CAMERAS} - EXCLUDED
    if set(retained) != expected:
        raise ValueError("Saved QC retained trials do not match the fixed 42-trial cohort")
    if {(r["subject"], r["camera"]) for r in manifest["excluded_trials"]} != EXCLUDED:
        raise ValueError("Unexpected saved QC exclusion set")
    if docs["knees"]["camera_angles"] != CAMERAS:
        raise ValueError("Unexpected saved camera angles")
    knee_rows = _index(
        (r for r in docs["knees"]["trials"] if r["measurement"] in ("left_knee", "right_knee")
         and r["metric"] == "MAE_degrees"), ("subject", "camera", "measurement"))
    knees = {
        (m, s): [_number(knee_rows[s, c, m]["value"]) if (s, c) in retained else float("nan")
                 for c in CAMERAS]
        for m in ("left_knee", "right_knee") for s in SUBJECTS
    }
    phase = docs["phase"]
    grid = [_number(v) for v in phase["phase_percent"]]
    if grid != list(range(101)):
        raise ValueError("Expected the saved 101-point 0-100% phase grid")
    summary_index = _index(phase["phase_summaries"], ("measurement", "condition", "phase_method"))
    curves = {}
    for measurement, condition, _ in PANELS:
        points = summary_index[measurement, condition, "peak_anchored"]["points"]
        if len(points) != len(grid):
            raise ValueError("Saved phase curve length differs from phase grid")
        curves[measurement, condition] = {
            key: [_number(p[key], nullable=True) for p in points] for key in ("median", "q25", "q75")
        }
    depth = [r for r in docs["depth"]["trials"] if r["cohort"] == "camera_balanced_42"]
    depth_index = _index(depth, ("subject", "camera"))
    if set(depth_index) != expected:
        raise ValueError("Saved depth cohort differs from the retained QC trials")
    for row in depth:
        for key in ("mean_bias", "laboratory_range", "nRMSE_percent"):
            _number(row[key])
    return dict(knees=knees, phase_grid=grid, phase_curves=curves, depth=depth,
                depth_index=depth_index)


def subject_label(subject):
    return "subject2 (−70°, 0° only)" if subject == "subject2" else subject


def _view_label(camera):
    value = CAMERAS[camera]
    return (f"{value:+d}°" if value else "0°").replace("-", "−")


@contextmanager
def build_figures():
    """Yield named Matplotlib Figures, keeping all cache writes in a new folder.

    Importing this module alone performs no filesystem writes. Callers should
    consume/render the figures within this context. All styling is process-local
    and scoped with rc_context; the temporary cache is removed on exit.
    """
    data = load_figure_data()
    runtime_parent = Path(os.environ.get("BIOMECH_PUBLIC_FIXTURE", str(REPO_ROOT / "outputs")))
    runtime_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publication_figures_runtime_", dir=runtime_parent) as folder:
        runtime = Path(folder).resolve()
        if not runtime.is_relative_to(runtime_parent.resolve()) or not runtime.name.startswith(".publication_figures_runtime_"):
            raise PermissionError("Unsafe publication runtime path")
        previous = {key: os.environ.get(key) for key in ("MPLCONFIGDIR", "MPLBACKEND")}
        os.environ.update(MPLCONFIGDIR=str(runtime), MPLBACKEND="Agg")
        figures = {}
        try:
            import matplotlib
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            def new(name):
                fig = Figure(figsize=SPECS[name][:2], dpi=DPI)
                FigureCanvasAgg(fig)
                figures[name] = fig
                return fig

            style = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
                     "axes.labelsize": 10, "axes.titlesize": 10, "axes.titleweight": "normal",
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                     "legend.title_fontsize": 9, "savefig.bbox": None, "figure.autolayout": False,
                     "figure.constrained_layout.use": False, "lines.linewidth": 1.5}
            with matplotlib.rc_context(style):
                colors = matplotlib.colormaps["tab10"]
                x = list(CAMERAS.values())
                fig = new(next(iter(SPECS)))
                axes = fig.subplots(1, 2)
                fig.subplots_adjust(left=.105, right=.985, bottom=.38, top=.91, wspace=.32)
                for ax, measurement in zip(axes, ("left_knee", "right_knee")):
                    for i, subject in enumerate(SUBJECTS):
                        ax.plot(x, data["knees"][measurement, subject], marker="o", lw=1.1, ms=3.5,
                                color=colors(i), label=subject_label(subject))
                    ax.set(title=measurement.replace("_", " ").title(), xlabel="Camera view (degrees)",
                           ylabel="Frame MAE (degrees)", xticks=x, ylim=(5, 70), yticks=list(range(10, 71, 10)))
                    ax.grid(alpha=.15)
                fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .025),
                           ncol=3, title="Subject", handlelength=1.5, columnspacing=1)

                fig = new("student_signed_phase_deviations_publication.png")
                axes = [fig.add_axes(rect) for rect in ((.115, .59, .355, .315), (.625, .59, .355, .315),
                                                       (.115, .15, .355, .315), (.625, .15, .355, .315))]
                for i, (ax, (measurement, condition, title)) in enumerate(zip(axes, PANELS)):
                    curve = data["phase_curves"][measurement, condition]
                    ax.plot(data["phase_grid"], curve["median"], label="Participant median", color="#176B87")
                    ax.fill_between(data["phase_grid"], curve["q25"], curve["q75"], alpha=.22,
                                    color="#176B87", label="Participant IQR")
                    ax.axhline(0, color="black", lw=.6)
                    ax.axvline(50, color="gray", lw=.7, ls=":")
                    ax.set(title=title, xlabel="Knee-peak-anchored cycle (%)", ylabel="Signed deviation (degrees)",
                           ylim=(-52, 34) if i < 2 else (-42, 6), xticks=list(range(0, 101, 20)),
                           yticks=list(range(-50, 31, 10)) if i < 2 else list(range(-40, 1, 10)))
                fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .01), ncol=2)

                fig = new("lab_depth_bias_and_range_publication.png")
                axes = [fig.add_axes(rect) for rect in ((.13, .645, .35, .265), (.63, .645, .35, .265),
                                                       (.13, .285, .85, .245))]
                for i, subject in enumerate(SUBJECTS):
                    for ax, key in zip(axes[:2], ("mean_bias", "laboratory_range")):
                        y = [data["depth_index"][subject, c][key] if (subject, c) in data["depth_index"]
                             else float("nan") for c in CAMERAS]
                        ax.plot(x, y, marker="o", lw=1, ms=3.5, color=colors(i), label=subject_label(subject))
                for i, camera in enumerate(CAMERAS):
                    rows = [r for r in data["depth"] if r["camera"] == camera]
                    axes[2].scatter([r["laboratory_range"] for r in rows], [r["nRMSE_percent"] for r in rows],
                                    s=28, color=colors(i), label=_view_label(camera))
                axes[0].axhline(0, color="black", lw=.6)
                axes[0].set(title="Signed peak-depth bias", ylabel="MediaPipe − lab (ratio)",
                            yticks=[-.08, -.06, -.04, -.02, 0, .02])
                axes[1].set(title="Laboratory peak-depth range", ylabel="Reference range (ratio)",
                            yticks=[.01, .02, .03, .04, .05, .06])
                for ax in axes[:2]:
                    ax.set(xlabel="Camera view (degrees)", xticks=x)
                    ax.grid(alpha=.15)
                axes[2].set(title="Range and normalized error", xlabel="Laboratory peak-depth range (ratio)",
                            ylabel="nRMSE (%)", xticks=[.01, .02, .03, .04, .05, .06], yticks=list(range(0, 701, 100)))
                fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .085),
                           ncol=3, title="Subject", handlelength=1.5, columnspacing=1)
                fig.legend(*axes[2].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .005),
                           ncol=5, title="View", handlelength=1, columnspacing=1.2)
                yield figures
        finally:
            for fig in figures.values():
                fig.clear()
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def drawn_text(fig):
    """Return visible text, excluding ticks that lie outside the axis limits."""
    from matplotlib.text import Text
    hidden = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(limits)
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not ax.axison or not axis.get_visible() or not lo <= tick.get_loc() <= hi:
                    hidden.update((id(tick.label1), id(tick.label2)))
    return [t for t in fig.findobj(Text) if id(t) not in hidden and t.get_visible() and t.get_text()]


def validate_layout(fig, name):
    """Fail before saving if drawn text clips/overlaps or is smaller than 9 pt."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = drawn_text(fig)
    bounds = [(t, t.get_window_extent(renderer)) for t in texts]
    for text, box in bounds:
        if text.get_fontsize() < 9:
            raise ValueError(f"Text smaller than 9 pt: {text.get_text()}")
        if box.x0 < -.1 or box.y0 < -.1 or box.x1 > fig.bbox.x1 + .1 or box.y1 > fig.bbox.y1 + .1:
            raise ValueError(f"Clipped text: {text.get_text()}")
    for i, (first, a) in enumerate(bounds):
        for second, b in bounds[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > .5 and min(a.y1, b.y1) - max(a.y0, b.y0) > .5:
                raise ValueError(f"Overlapping text: {first.get_text()!r}, {second.get_text()!r}")
    result = dict(minimum_font_pt=min(t.get_fontsize() for t in texts), text_clipped=False, text_overlapping=False)
    if name == "student_signed_phase_deviations_publication.png":
        legend_top = fig.legends[0].get_window_extent(renderer).y1
        gap = min(ax.xaxis.label.get_window_extent(renderer).y0 - legend_top for ax in fig.axes[2:]) / fig.dpi * 72
        if gap < 6:
            raise ValueError(f"Figure 2 label/legend clearance is only {gap:.3f} pt")
        result["xlabel_legend_clearance_pt"] = gap
    return result


def resolve_output_dir(output_dir=None):
    path = DEFAULT_OUTPUT_DIR if output_dir is None else Path(output_dir)
    resolved = (path if path.is_absolute() else REPO_ROOT / path).resolve()
    if not resolved.is_relative_to(REPO_ROOT):
        raise ValueError("Output directory must resolve inside this repository")
    return resolved


def export_figures(output_dir=None):
    """Validate all PNGs in memory before exclusively creating any target file."""
    from PIL import Image
    destination = resolve_output_dir(output_dir)
    targets = {name: destination / name for name in SPECS}
    collisions = [name for name, path in targets.items() if os.path.lexists(path)]
    if collisions:
        raise FileExistsError("Refusing existing publication figures: " + ", ".join(collisions))
    payloads, reports = {}, []
    with build_figures() as figures:
        for name, fig in figures.items():
            layout = validate_layout(fig, name)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=300, bbox_inches=None, facecolor="white")
            payloads[name] = buf.getvalue()
            buf.seek(0)
            with Image.open(buf) as im:
                if im.size != SPECS[name][2:] or any(abs(v - DPI) >= .01 for v in im.info.get("dpi", (0, 0))):
                    raise ValueError(f"Incorrect PNG geometry or DPI: {name}")
                reports.append(dict(filename=name, inches=list(SPECS[name][:2]), pixels=list(im.size),
                                    dpi=list(im.info["dpi"]), **layout))
    destination.mkdir(parents=True, exist_ok=True)
    # Recheck after rendering; open('xb') also prevents replacement in a race.
    if any(os.path.lexists(path) for path in targets.values()):
        raise FileExistsError("Publication destination changed while rendering")
    for name, path in targets.items():
        with path.open("xb") as handle:
            handle.write(payloads[name])
    return reports


def main(argv=None):
    if '--verify' in (sys.argv[1:] if argv is None else argv):
        return PUBLIC_RELEASE.public_verify('test_publication_figures.py')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Fresh repository-relative (or absolute in-repository) destination; no overwrites")
    args = parser.parse_args(argv)
    try:
        reports = export_figures(args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Publication export failed: {error}\n")
    print(json.dumps(dict(output_dir=resolve_output_dir(args.output_dir).relative_to(REPO_ROOT).as_posix(),
                          figures=reports), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
