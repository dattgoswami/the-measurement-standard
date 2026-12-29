"""Adapters: real systems → fsp/run/v1 records (SPEC.md Appendix B)."""

from . import cl_agent_v1, learning_layer  # noqa: F401

INGESTERS = {
    "cl-agent-v1": cl_agent_v1.ingest,
    "learning-layer": learning_layer.ingest,
}
