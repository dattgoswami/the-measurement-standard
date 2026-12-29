"""fsp — reference implementation of the Frozen-Suite Protocol (FSP-1).

Computes the FSP-1 metric suite (SPEC.md §4) from a run record
(`fsp/run/v1`, SPEC.md §3), grades runs against legality rules L1–L12
(SPEC.md §5), and ships adapters for real systems (cl-agent run-1,
learning-layer stores).

Stdlib only. Python >= 3.10.
"""

__version__ = "0.1.0"
PROTOCOL = "FSP-1-draft-0.1"

from .metrics import Evaluation, RunMetrics, compute_metrics  # noqa: F401
from .records import load_record, validate_record  # noqa: F401
from .legality import check_legality  # noqa: F401
