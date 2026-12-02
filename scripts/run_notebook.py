"""Restart-and-run-all equivalent: execute the notebook in a fresh kernel and save outputs."""
import sys, time
import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
t = time.time()
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, path)
errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
print(f"executed {sum(c.cell_type == 'code' for c in nb.cells)} code cells in {time.time() - t:.1f}s, errors: {len(errors)}")
