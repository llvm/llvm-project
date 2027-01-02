# REQUIRES: x86
# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/aliases.s -o %t/aliases.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/definitions.s -o %t/definitions.o
# RUN: %lld -lSystem %t/aliases.o %t/definitions.o -alias_list %t/aliases.txt -o %t/out
# RUN: llvm-objdump --macho --syms %t/out | FileCheck %s

## -alias_list entries behave like -alias options: '#'-comments and blank
## lines are ignored, and each line pairs a symbol with an alternate name.
# CHECK-DAG: [[#%.16x,FOO:]] g     F __TEXT,__text _foo
# CHECK-DAG: [[#FOO]]         g     F __TEXT,__text _foo_list_alias
# CHECK-DAG: [[#FOO]]         g     F __TEXT,__text _asm_alias

# RUN: not %lld -lSystem %t/aliases.o %t/definitions.o \
# RUN:     -alias_list %t/bad.txt -o /dev/null 2>&1 \
# RUN:     | FileCheck %s --check-prefix=ERR
# ERR: error: alias list file {{.*}}bad.txt: expected "{{.*}}<symbol_name> <alternate_name>{{.*}}", got '_bar'

# RUN: not %lld -lSystem %t/aliases.o %t/definitions.o \
# RUN:     -alias_list %t/bad2.txt -o /dev/null 2>&1 \
# RUN:     | FileCheck %s --check-prefix=ERR2
# ERR2: error: alias list file {{.*}}bad2.txt: alias name 'bar goo' contains whitespace

#--- definitions.s
.globl _foo, _main
_foo:
  ret

_main:
  ret

#--- aliases.s
.globl _asm_alias
_asm_alias = _foo

#--- aliases.txt
# a comment line
_foo _foo_list_alias

#--- bad.txt
_bar

#--- bad2.txt
_foo bar goo
