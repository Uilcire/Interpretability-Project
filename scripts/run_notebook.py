"""Run a notebook's code cells in order as a plain Python program, on a GPU machine that is not Colab.

    python scripts/run_notebook.py notebooks/litbench_steering_colab.ipynb

Run it from the folder that holds notebooks/, data/ and splits/ (the notebooks use "." as their data folder outside
Colab). It does what "Run all" does: every cell runs once, in order, in one shared set of variables, and the run
stops at the first error. Output goes to the screen; add `> name.log 2>&1` to keep it in a file.
Running the same command again continues a run that stopped, because the notebooks skip the files already saved.
"""
import json
import sys
import time

path = sys.argv[1]
nb = json.load(open(path))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__"}
t0 = time.time()
for i, c in enumerate(cells):
    tag = c.get("metadata", {}).get("tag", "")
    print(f"\n######## cell {i + 1} of {len(cells)}: {tag} | {(time.time() - t0) / 60:.1f} min since the start", flush=True)
    exec(compile("".join(c["source"]), f"{path} [cell {i + 1}: {tag}]", "exec"), ns)
print(f"\n######## all {len(cells)} cells ran | {(time.time() - t0) / 60:.1f} min", flush=True)
