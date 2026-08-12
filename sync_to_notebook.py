#!/usr/bin/env python3
"""Sync the local speculative_decoding_temperature.py into cell 1 of the
matching .ipynb, preserving the %%writefile magic line.

Usage:
    python3 sync_to_notebook.py            # sync default pair
    python3 sync_to_notebook.py foo.py foo.ipynb
"""
import json
import sys

PY = sys.argv[1] if len(sys.argv) > 1 else "speculative_decoding_temperature.py"
NB = sys.argv[2] if len(sys.argv) > 2 else "speculative_decoding_temperature.ipynb"

code = open(PY).read().rstrip("\n")

nb = json.load(open(NB))

# Find the code cell whose first line is a %%writefile magic.
target = None
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = cell["source"]
    first = (src[0] if src else "")
    if first.lstrip().startswith("%%writefile"):
        target = cell
        magic = first.rstrip("\n")
        break

if target is None:
    sys.exit("No %%writefile cell found in the notebook.")

# nbformat stores source as a list of lines, each ending in \n except the last.
new_lines = [magic + "\n"]
body_lines = code.split("\n")
for i, line in enumerate(body_lines):
    new_lines.append(line + ("\n" if i < len(body_lines) - 1 else ""))

target["source"] = new_lines
target["outputs"] = []
target["execution_count"] = None

with open(NB, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")

print(f"Synced {PY} -> cell with `{magic}` in {NB}")
