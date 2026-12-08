// In ARM64EC and ARM64X images, the Guest flag identifies an AMD64 relocation
// encoding. An ARM64EC relocation to an AMD64 target still uses ARM64 encoding.

// REQUIRES: aarch64, x86
// RUN: split-file %s %t.dir && cd %t.dir
// RUN: llvm-mc -filetype=obj -triple=aarch64-windows arm64.s -o arm64.obj
// RUN: llvm-mc -filetype=obj -triple=arm64ec-windows arm64ec.s -o arm64ec.obj
// RUN: llvm-mc -filetype=obj -triple=x86_64-windows amd64.s -o amd64.obj
// RUN: llvm-mc -filetype=obj -triple=aarch64-windows %S/Inputs/loadconfig-arm64.s -o loadconfig-arm64.obj
// RUN: llvm-mc -filetype=obj -triple=arm64ec-windows %S/Inputs/loadconfig-arm64ec.s -o loadconfig-arm64ec.obj
// RUN: lld-link -machine:arm64ec -dll -noentry -debug -debugtype:cv,fixup \
// RUN:   -out:ec.dll -pdb:ec.pdb arm64ec.obj amd64.obj loadconfig-arm64ec.obj
// RUN: llvm-pdbutil dump --fixups ec.pdb | FileCheck %s
// RUN: lld-link -machine:arm64x -dll -noentry -debug -debugtype:cv,fixup \
// RUN:   -out:x.dll -pdb:x.pdb arm64.obj arm64ec.obj amd64.obj loadconfig-arm64.obj loadconfig-arm64ec.obj
// RUN: llvm-pdbutil dump --fixups x.pdb | FileCheck %s --check-prefixes=CHECK,ARM64X

// CHECK:      Fixup Data
// CHECK-DAG:  | .text | {{[0-9A-F]+}} | .x64fix | AMD64_REL32 | 0x1000 | GUEST
// CHECK-DAG:  | .ecfix | [[#%X,X64_FN:]] | .text | ARM64_ADDR32NB | 0x4000 | CODE{{$}}
// CHECK-DAG:  | .x64fix | [[#%.8X,X64_FN]] | .text | AMD64_ADDR32NB | 0x5000 | CODE GUEST
// ARM64X-DAG: | .armfix | {{[0-9A-F]+}} | .text | ARM64_ADDR32NB | 0x4000 | CODE{{$}}

#--- arm64.s
        .text
arm_fn:
        ret

        .section .armfix,"dr"
        .rva arm_fn

#--- arm64ec.s
        .section .ecfix,"dr"
        .rva x64_fn

#--- amd64.s
        .text
        .globl x64_fn
x64_fn:
        leaq x64_ptr(%rip), %rax
        retq

        .section .x64fix,"dr"
x64_ptr:
        .rva x64_fn
