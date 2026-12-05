"""Run all validation checks and write validation_results.json."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from waste_rod.validation import run_all

out = pathlib.Path(__file__).resolve().parent.parent / "validation_results.json"
res = run_all()
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res["c_comparison"], indent=1))
for k, v in res["gaussian"].items():
    print(k, [round(o, 3) for o in v["orders"]])
for k, v in res["steady"].items():
    print("steady", k, [round(o, 3) for o in v["orders"]])
