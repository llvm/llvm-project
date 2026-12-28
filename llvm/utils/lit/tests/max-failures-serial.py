# With -j1 a test reported as skipped must not have run. Request a batch
# of two so that running ahead would be observable without relying on timing.
# RUN: rm -rf %t && mkdir -p %t
# RUN: cp %{inputs}/max-failures/lit.cfg %t/lit.cfg
# RUN: echo 'RUN: %{python} -c "raise SystemExit(1)"' > %t/first.txt
# RUN: echo 'RUN: echo ran > "%%S/status"' > %t/second.txt
# RUN: echo untouched > %t/status
# RUN: not env LIT_BATCH_SIZE=2 %{lit} --max-failures=1 %t | FileCheck %s
# RUN: FileCheck %s --check-prefix=STATUS < %t/status

# CHECK: FAIL: max-failures :: first.txt
# CHECK: Skipped: 1
# CHECK: Failed : 1
# STATUS: untouched
