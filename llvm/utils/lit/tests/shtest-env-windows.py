# REQUIRES: system-windows

## Import the host value under the spelling requested by lit.
# RUN: env lit_test_var=one %{lit} -a %{inputs}/pass-env --pass-env=Lit_Test_Var \
# RUN:   | FileCheck --check-prefix=IMPORT %s
# IMPORT: Lit_Test_Var=one

## Windows children cannot observe conflicting variables, even when one
## spelling was explicitly unset. Equal values can share a single entry.
# RUN: not %{lit} -a %{inputs}/shtest-env-windows | FileCheck %s
# CHECK: FAIL: shtest-env-windows :: conflict.txt
# CHECK: cannot pass 'Foo' and 'FOO' with different values to a Windows process
# CHECK: PASS: shtest-env-windows :: distinct.txt
# CHECK: PASS: shtest-env-windows :: equal.txt
# CHECK: FAIL: shtest-env-windows :: unicode.txt
# CHECK: cannot pass 'LIT_{{.*}}pfel' and 'LIT_{{.*}}pfel' with different values to a Windows process
# CHECK: FAIL: shtest-env-windows :: unset.txt
# CHECK: cannot both set 'Foo' and unset 'FOO' for a Windows process
