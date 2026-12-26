#!/usr/bin/env python3

import json
import subprocess

env = {}
find_atos_cmd = "xcrun -sdk iphonesimulator -f atos"
atos_path = (
    subprocess.run(
        find_atos_cmd.split(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    .stdout.decode()
    .strip()
)
for san in ["ASAN", "TSAN", "UBSAN", "LSAN"]:
    env[f"SIMCTL_CHILD_{san}_SYMBOLIZER_PATH"] = atos_path

print(json.dumps({"env": env}))
