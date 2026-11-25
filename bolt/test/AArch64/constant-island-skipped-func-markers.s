## Check that a non-emitted function with a constant island keeps its input
## mapping symbols.

# RUN: llvm-mc -filetype=obj -triple aarch64-unknown-unknown %s -o %t.o
# RUN: ld.lld %t.o -o %t.exe -q
# RUN: llvm-bolt %t.exe -o %t.bolt --skip-funcs=foo
# RUN: llvm-readelf -sW %t.exe %t.bolt | FileCheck %s \
# RUN:   --implicit-check-not='{{ 0+ 0 NOTYPE LOCAL DEFAULT [0-9]+ \$[dx]$}}'

# CHECK: File: {{.*}}.exe
# CHECK: [[#%x,DATA:]] 0 NOTYPE LOCAL DEFAULT [[#]] $d
# CHECK: [[#%x,CODE:]] 0 NOTYPE LOCAL DEFAULT [[#]] $x
# CHECK: File: {{.*}}.bolt
# CHECK-DAG: [[#DATA]] 0 NOTYPE LOCAL DEFAULT [[#]] $d
# CHECK-DAG: [[#CODE]] 0 NOTYPE LOCAL DEFAULT [[#]] $x

  .text
  .globl foo
  .type foo, %function
foo:
  ldr x0, .Lconst
  b .Lcode
.Lconst:
  .xword 0x1234
.Lcode:
  ret
  .size foo, .-foo

  .globl _start
  .type _start, %function
_start:
  bl foo
  ret
  .size _start, .-_start
