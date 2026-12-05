"""Independent stage-event reference model for the PP validation gate
(docs/design/pp.md §8.3 item 3). See README.md and DECISIONS.md."""
from .sim import SCHEMA, Sim, dispatch_rows, run_spec, summarize, wire_bytes
from .spec import load, parse

__all__ = ["SCHEMA", "Sim", "dispatch_rows", "load", "parse", "run_spec", "summarize", "wire_bytes"]
