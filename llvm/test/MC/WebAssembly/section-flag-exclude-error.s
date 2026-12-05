# RUN: split-file %s %t
# RUN: not llvm-mc -triple=wasm32-unknown-unknown %t/changed.s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHANGED
# RUN: not llvm-mc -triple=wasm32-unknown-unknown %t/segment-flags.s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEGMENT

#--- changed.s
  .section .foo,"e",@
  .int8 1

# CHANGED: error: changed section flags for .foo: 'e' must be used consistently
  .section .foo,"",@
  .int8 2

#--- segment-flags.s
# SEGMENT: error: 'e' cannot be combined with 'p', 'S' or 'T'
  .section .foo,"eS",@
# SEGMENT: error: 'e' cannot be combined with 'p', 'S' or 'T'
  .section .bar,"eT",@
# SEGMENT: error: 'e' cannot be combined with 'p', 'S' or 'T'
  .section .baz,"pe",@
