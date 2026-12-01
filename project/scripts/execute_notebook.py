"""Execute a notebook in one local process and retain its visible output.

Usage: python scripts/execute_notebook.py notebooks/01_human_annotation_agreement.ipynb
IPython executes the actual cells; no networked Jupyter kernel is required.
Each invocation starts with a fresh namespace. The executor stops at the
first failed cell, preserves its error, and records the execution status.
Use a separate process for each notebook. Full training notebooks fit models.
"""
from pathlib import Path
import argparse
import os
import sys
import time
import nbformat
import matplotlib
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Run cells sequentially and write their genuine captured outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    path = args.notebook.resolve()
    notebook = nbformat.read(path, as_version=4)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    matplotlib.use("module://matplotlib_inline.backend_inline")
    shell = InteractiveShell.instance()
    started = time.perf_counter()
    count, failed = 0, False
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    for number, cell in enumerate(notebook.cells):
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        # The inline backend is configured above without a kernel GUI event loop.
        source = "\n".join(line for line in cell.source.splitlines() if line.strip() != "%matplotlib inline")
        count += 1
        with capture_output() as captured:
            result = shell.run_cell(source, store_history=True)
        cell.execution_count = count
        for name, value in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
            if value:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=value))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
        error = result.error_before_exec or result.error_in_exec
        if error:
            failed = True
            cell.outputs.append(nbformat.v4.new_output("error", ename=type(error).__name__, evalue=str(error),
                                                       traceback=captured.stdout.splitlines()))
        print(f"{path.name}: cell {number + 1} {'failed' if failed else 'completed'}", flush=True)
        if failed:
            print(captured.stdout, captured.stderr, flush=True)
            break
    record = {"status": "failed" if failed else "completed", "executed_code_cells": count,
              "total_code_cells": sum(c.cell_type == "code" for c in notebook.cells),
              "elapsed_seconds": time.perf_counter() - started, "executor": "IPython in a fresh local process"}
    notebook.metadata["execution_record"] = record
    nbformat.write(notebook, path)
    print(record, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
