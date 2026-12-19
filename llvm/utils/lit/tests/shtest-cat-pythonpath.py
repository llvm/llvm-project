## Test that out-of-process builtin commands (e.g., cat) do not overwrite
## PYTHONPATH in the shared shell environment.

# RUN: %{lit} -v %{inputs}/shtest-cat-pythonpath | FileCheck %s
# END.

# CHECK: PASS: shtest-cat-pythonpath :: test.txt
# CHECK: Total Discovered Tests: 1
# CHECK: Passed: 1
