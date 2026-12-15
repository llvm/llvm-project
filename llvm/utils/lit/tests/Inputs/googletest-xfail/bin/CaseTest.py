import json
import os
import sys

mode = os.environ["CASE_MODE"]
names = ["First", "Second"] if mode == "mixed" else ["First"]
if "--gtest_list_tests" in sys.argv:
    print("Pair.")
    for name in names:
        print("  " + name)
    sys.exit(0)

cases = []
for name in names:
    case = {"name": name, "result": "COMPLETED", "time": "0.001s"}
    if mode != "pass":
        case["failures"] = [{"failure": name + " failed"}]
        print("[ RUN      ] Pair." + name)
        print("[  FAILED  ] Pair." + name)
    cases.append(case)

with open(os.environ["GTEST_OUTPUT"].split(":", 1)[1], "w", encoding="utf-8") as f:
    suite = {"name": "Pair", "testsuite": cases}
    json.dump({"random_seed": 123, "testsuites": [suite]}, f)
sys.exit(0 if mode == "pass" else 1)
