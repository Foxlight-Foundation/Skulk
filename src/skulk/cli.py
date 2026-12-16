"""Lightweight CLI entrypoint for Skulk.

Keeping this module strictly standard-library-only achieves two things:
1. Under CPython's ``multiprocessing`` ``"spawn"`` start method, every spawned
   runner re-executes the parent console script (``__main__``). Importing
   ``skulk.cli`` instead of ``skulk.main`` avoids importing ``skulk.api.main``,
   FastAPI, Master, Worker, Store, and Extensions (~83 MB RSS and ~1.5 s) in
   every runner subprocess.
2. Lightweight administration subcommands (``preservation``, ``operator``,
   ``engines``, ``doctor``) dispatch directly without importing the full node.
"""

from __future__ import annotations

import sys


def main() -> None:
    """Dispatch lightweight CLI subcommands or start the full Skulk node."""
    if len(sys.argv) > 1:
        subcommand = sys.argv[1]
        if subcommand == "_preservation-worker":
            from skulk.store.preservation_worker import main as worker_main

            del sys.argv[1]
            worker_main()
            return
        if subcommand == "preservation":
            from skulk.store.preservation_cli import main as preservation_main

            sys.exit(preservation_main(sys.argv[2:]))
        if subcommand == "operator":
            from skulk.operator.cli import main as operator_main

            sys.exit(operator_main(sys.argv[2:]))
        if subcommand == "engines":
            from skulk.engines.cli import main as engines_main

            sys.exit(engines_main(sys.argv[2:]))
        if subcommand == "doctor":
            from skulk.doctor.cli import main as doctor_main

            sys.exit(doctor_main(sys.argv[2:]))

    from skulk.utils.memory_tuning import apply_linux_malloc_arena_cap

    apply_linux_malloc_arena_cap()

    from skulk.main import main as node_main

    node_main()
