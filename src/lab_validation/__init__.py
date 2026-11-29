"""Laboratory-reference validation pipeline modules.

Pipeline role:
    Namespace for laboratory-reference parsing, held-out temporal alignment,
    raw agreement metrics, and schema-v4 reporting. Shared MediaPipe geometry
    feeds this study arm, while smartphone-only segmentation/statistics remain
    separate. This initializer reads no inputs and creates no output files.

Notes:
    Primary outputs live under outputs/lab_validation/v4. Earlier schema-v3
    and staged audit artifacts are preserved; OpenCap comparisons are supplementary.
"""
