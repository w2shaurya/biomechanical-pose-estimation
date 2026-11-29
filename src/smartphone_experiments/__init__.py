"""Smartphone-only robustness and repeatability experiment modules.

Pipeline role:
    Namespace for the original-smartphone cohort, independent of laboratory
    validation. Concrete modules extract condition-named recordings, preserve
    versioned repetition decisions, compute within-subject reference statistics,
    plot saved results, and copy publication scalars. This initializer has no
    input files, output artifacts, or execution side effects.

Notes:
    The final cohort is N=21; analysis-specific inclusion counts can be smaller.
    Numerical processing is locked and the two baseline geometries stay separate.
"""
