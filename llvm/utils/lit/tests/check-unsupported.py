# Report only unexpected UNSUPPORTED results, including with a UTF-8 BOM.
# RUN: %{python} -c "import codecs, sys; sys.stdout.buffer.write(codecs.BOM_UTF8)" > %t
# RUN: echo "shtest-format :: requires-missing.txt" >> %t
# RUN: not %{lit} -q --check-unsupported %t \
# RUN:   %{inputs}/shtest-format/requires-missing.txt \
# RUN:   %{inputs}/shtest-format/unsupported-expr-true.txt 2>&1 | FileCheck %s
# CHECK: Unexpectedly unsupported tests:
# CHECK-NEXT:   shtest-format :: unsupported-expr-true.txt
# CHECK-NOT: requires-missing.txt

# A shared list can include tests that are filtered out or now supported.
# RUN: echo "shtest-format :: requires-present.txt" >> %t
# RUN: %{lit} --check-unsupported %t --filter requires- \
# RUN:   %{inputs}/shtest-format/requires-missing.txt \
# RUN:   %{inputs}/shtest-format/requires-present.txt \
# RUN:   %{inputs}/shtest-format/unsupported-expr-true.txt \
# RUN:   | FileCheck %s --check-prefix=ALLOWED
# ALLOWED: PASS: shtest-format :: requires-present.txt

# An empty list rejects all unsupported results.
# RUN: echo > %t
# RUN: not %{lit} --check-unsupported %t %{inputs}/shtest-format/requires-missing.txt
# RUN: %{lit} --check-unsupported %t --ignore-fail %{inputs}/shtest-format/requires-missing.txt

# A missing list is a configuration error, not an empty list.
# RUN: not %{lit} --check-unsupported %t.missing %{inputs}/shtest-format/requires-present.txt \
# RUN:   2>&1 | FileCheck %s --check-prefix=ERROR
# ERROR: argument --check-unsupported: cannot read
