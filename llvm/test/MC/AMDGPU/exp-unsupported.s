// RUN: not llvm-mc -triple=amdgpu9.0a %s -filetype=null 2>&1 | FileCheck --implicit-check-not=error: %s
// RUN: not llvm-mc -triple=amdgpu9.42 %s -filetype=null 2>&1 | FileCheck --implicit-check-not=error: %s
// RUN: not llvm-mc -triple=amdgpu9.50 %s -filetype=null 2>&1 | FileCheck --implicit-check-not=error: %s
// RUN: not llvm-mc -triple=amdgpu9.4 %s -filetype=null 2>&1 | FileCheck --implicit-check-not=error: %s
// RUN: not llvm-mc -triple=amdgpu12.50 %s -filetype=null 2>&1 | FileCheck --implicit-check-not=error: %s
// RUN: not llvm-mc -triple=amdgpu12.5 %s -filetype=null 2>&1 | FileCheck --implicit-check-not=error: %s

exp mrt0 off, off, off, off
// CHECK: :[[@LINE-1]]:1: error: instruction not supported on this GPU

s_wait_expcnt 0
// CHECK: :[[@LINE-1]]:1: error: instruction not supported on this GPU

s_wait_event 0x1
// CHECK: :[[@LINE-1]]:1: error: instruction not supported on this GPU
