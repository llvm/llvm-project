# RUN: llvm-mc -triple=riscv32 -show-encoding --mattr=+experimental-zvbec %s \
# RUN:   | FileCheck %s --check-prefixes=CHECK-INST,CHECK-ENCODING
# RUN: llvm-mc -triple=riscv64 -show-encoding --mattr=+experimental-zvbec %s \
# RUN:   | FileCheck %s --check-prefixes=CHECK-INST,CHECK-ENCODING
# RUN: not llvm-mc -triple=riscv64 -show-encoding %s 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-ERROR
# RUN: llvm-mc -triple=riscv64 -filetype=obj --mattr=+experimental-zvbec %s \
# RUN:   | llvm-objdump -d --mattr=+experimental-zvbec --no-print-imm-hex - \
# RUN:   | FileCheck %s --check-prefix=CHECK-INST

vbcompress.vv v10, v9, v8
# CHECK-INST: vbcompress.vv v10, v9, v8
# CHECK-ENCODING: [0x57,0x05,0x94,0x22]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbcompress.vv v10, v9, v8, v0.t
# CHECK-INST: vbcompress.vv v10, v9, v8, v0.t
# CHECK-ENCODING: [0x57,0x05,0x94,0x20]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbcompress.vx v10, v9, a6
# CHECK-INST: vbcompress.vx v10, v9, a6
# CHECK-ENCODING: [0x57,0x45,0x98,0x22]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbcompress.vx v10, v9, a6, v0.t
# CHECK-INST: vbcompress.vx v10, v9, a6, v0.t
# CHECK-ENCODING: [0x57,0x45,0x98,0x20]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbexpand.vv v10, v9, v8
# CHECK-INST: vbexpand.vv v10, v9, v8
# CHECK-ENCODING: [0x57,0x05,0x94,0x36]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbexpand.vv v10, v9, v8, v0.t
# CHECK-INST: vbexpand.vv v10, v9, v8, v0.t
# CHECK-ENCODING: [0x57,0x05,0x94,0x34]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbexpand.vx v10, v9, a6
# CHECK-INST: vbexpand.vx v10, v9, a6
# CHECK-ENCODING: [0x57,0x45,0x98,0x36]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

vbexpand.vx v10, v9, a6, v0.t
# CHECK-INST: vbexpand.vx v10, v9, a6, v0.t
# CHECK-ENCODING: [0x57,0x45,0x98,0x34]
# CHECK-ERROR: instruction requires the following: 'Zvbec' (Vector Bit Expansion and Compression){{$}}

# Same-width source and destination groups may overlap.
vbcompress.vv v8, v8, v8
# CHECK-INST: vbcompress.vv v8, v8, v8
# CHECK-ENCODING: [0x57,0x04,0x84,0x22]

vbexpand.vv v8, v8, v8
# CHECK-INST: vbexpand.vv v8, v8, v8
# CHECK-ENCODING: [0x57,0x04,0x84,0x36]
