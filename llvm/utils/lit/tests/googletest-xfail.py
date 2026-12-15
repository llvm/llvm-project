# Submit one test at a time so --max-failures can skip true.txt.
# RUN: env LIT_SUBMISSION_WINDOW=1 %{lit} --max-failures=1 \
# RUN:   --filter-out 'FirstTest/subTestD' \
# RUN:   --xfail 'googletest-format :: DummySubDir/OneTest.py/FirstTest/subTestB' \
# RUN:   %{inputs}/googletest-format %{inputs}/xfail-cl/true.txt > %t.out
# RUN: FileCheck %s --check-prefix=EXPECTED < %t.out
# EXPECTED: {{X}}FAIL: googletest-format :: DummySubDir/OneTest.py/0/
# EXPECTED: PASS: top-level-suite :: true.txt
# EXPECTED: Skipped{{ *}}: 1
# EXPECTED: Passed{{ *}}: 4
# EXPECTED: Expectedly Failed{{ *}}: 1

# RUN: env LIT_SUBMISSION_WINDOW=1 not %{lit} --max-failures=1 \
# RUN:   --xfail 'googletest-format :: DummySubDir/OneTest.py/FirstTest/subTestB' \
# RUN:   %{inputs}/googletest-format %{inputs}/xfail-cl/true.txt > %t.out 2>&1
# RUN: FileCheck %s --check-prefix=UNRES < %t.out
# UNRES-DAG: UNRESOLVED: googletest-format :: DummySubDir/OneTest.py/0/
# UNRES-DAG: reached maximum number of test failures
# UNRES: Unresolved Tests (1):
# UNRES-NEXT: googletest-format :: DummySubDir/OneTest.py/FirstTest/subTestD

# RUN: env LIT_SUBMISSION_WINDOW=1 not %{lit} -D mode=fail --max-failures=1 \
# RUN:   --xfail 'googletest-xfail :: bin/CaseTest.py/0/1' \
# RUN:   --xfail-not 'googletest-xfail :: bin/CaseTest.py/Pair/First' \
# RUN:   %{inputs}/googletest-xfail %{inputs}/xfail-cl/true.txt > %t.out
# RUN: FileCheck %s --check-prefix=OVERRIDE < %t.out
# OVERRIDE: {{^}}FAIL: googletest-xfail :: bin/CaseTest.py/0/1
# OVERRIDE: Failed Tests (1):
# OVERRIDE-NEXT: googletest-xfail :: bin/CaseTest.py/Pair/First
# OVERRIDE: Skipped{{ *}}: 1

# RUN: env LIT_SUBMISSION_WINDOW=1 LIT_XFAIL='bin%{fs-sep}CaseTest.py%{fs-sep}Pair%{fs-sep}First' \
# RUN:   not %{lit} -D mode=pass --max-failures=1 \
# RUN:   %{inputs}/googletest-xfail %{inputs}/xfail-cl/true.txt > %t.out
# RUN: FileCheck %s --check-prefix=UNEXPECTED < %t.out
# UNEXPECTED: XPASS: googletest-xfail :: bin/CaseTest.py/0/1
# UNEXPECTED: Unexpectedly Passed Tests (1):
# UNEXPECTED-NEXT: googletest-xfail :: bin/CaseTest.py/Pair/First
# UNEXPECTED: Skipped{{ *}}: 1

# RUN: not %{lit} -D mode=mixed --no-gtest-sharding \
# RUN:   --xfail 'googletest-xfail :: Pair/First' %{inputs}/googletest-xfail > %t.out
# RUN: FileCheck %s --check-prefix=MIXED < %t.out
# MIXED: {{^}}FAIL: googletest-xfail :: bin/CaseTest.py
# MIXED: Failed Tests (1):
# MIXED-NEXT: googletest-xfail :: Pair/Second
# MIXED: Expectedly Failed{{ *}}: 1
# MIXED: Failed{{ *}}: 1

# Empty shards in this fixture omit the random seed.
# RUN: env LIT_XFAIL='googletest-format :: DummySubDir/OneTest.py/FirstTest/subTestA' \
# RUN:   not %{lit} --order=random --filter-out 'FirstTest/subTestD' \
# RUN:   %{inputs}/googletest-format > %t.out
# RUN: FileCheck %s --check-prefix=BOTH < %t.out
# BOTH: Failed Tests (1):
# BOTH-NEXT: googletest-format :: DummySubDir/OneTest.py/FirstTest/subTestB
# BOTH: Unexpectedly Passed Tests (1):
# BOTH-NEXT: googletest-format :: DummySubDir/OneTest.py/FirstTest/subTestA
# BOTH-NOT: Unresolved{{ *}}:

# RUN: not %{lit} --no-gtest-sharding --filter-out 'FirstTest/subTestD' \
# RUN:   --xfail 'googletest-no-sharding :: DummySubDir/OneTest.py' \
# RUN:   --xfail-not 'googletest-no-sharding :: FirstTest/subTestB' \
# RUN:   %{inputs}/googletest-no-sharding > %t.out
# RUN: FileCheck %s --check-prefix=UNSHARDED < %t.out
# UNSHARDED: Failed Tests (1):
# UNSHARDED-NEXT: googletest-no-sharding :: FirstTest/subTestB

# RUN: not %{lit} --xfail 'googletest-sanitizer-error :: DummySubDir/OneTest.py/FirstTest/subTestA' \
# RUN:   %{inputs}/googletest-sanitizer-error > %t.out
# RUN: FileCheck %s --check-prefix=PROCESS < %t.out
# PROCESS: Failed Tests (1):
# PROCESS-NEXT: googletest-sanitizer-error :: DummySubDir/OneTest.py/0/1
# PROCESS: Unexpectedly Passed Tests (1):
# PROCESS-NEXT: googletest-sanitizer-error :: DummySubDir/OneTest.py/FirstTest/subTestA
