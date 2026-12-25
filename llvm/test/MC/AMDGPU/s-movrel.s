// RUN: not llvm-mc -triple=amdgpu13.10 %s 2>&1 | FileCheck %s
// RUN: llvm-mc -triple=amdgpu12.50 %s -o /dev/null

s_movrels_b32 s0, s1
// CHECK: error: instruction not supported on this GPU {{.*}}: s_movrels_b32

s_movrels_b64 s[0:1], s[2:3]
// CHECK: error: instruction not supported on this GPU {{.*}}: s_movrels_b64

s_movreld_b32 s0, s1
// CHECK: error: instruction not supported on this GPU {{.*}}: s_movreld_b32

s_movreld_b64 s[0:1], s[2:3]
// CHECK: error: instruction not supported on this GPU {{.*}}: s_movreld_b64

s_movrelsd_2_b32 s0, s1
// CHECK: error: instruction not supported on this GPU {{.*}}: s_movrelsd_2_b32
