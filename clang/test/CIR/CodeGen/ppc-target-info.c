// Smoke test for the PowerPC TargetCIRGenInfo selection in
// CIRGenModule::getTargetCIRGenInfo(). PowerPC used to fall through to the
// x86_64 target info, so check that every PowerPC triple still emits CIR
// and keeps its triple. There is no PowerPC-specific CIR yet (ABI lowering is
// not implemented), so the function is emitted without any ABI adjustments.

// RUN: %clang_cc1 -triple powerpc64le-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC64LE
// RUN: %clang_cc1 -triple powerpc64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC64
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC32
// RUN: %clang_cc1 -triple powerpcle-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC32LE
// RUN: %clang_cc1 -triple powerpc64-ibm-aix -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,AIX64
// RUN: %clang_cc1 -triple powerpc-ibm-aix -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,AIX32

// PPC64LE: cir.triple = "powerpc64le-unknown-linux-gnu"
// PPC64: cir.triple = "powerpc64-unknown-linux-gnu"
// PPC32: cir.triple = "powerpc-unknown-linux-gnu"
// PPC32LE: cir.triple = "powerpcle-unknown-linux-gnu"
// AIX64: cir.triple = "powerpc64-ibm-aix"
// AIX32: cir.triple = "powerpc-ibm-aix"

// CIR: cir.func {{.*}}@add(
// CIR:   cir.add
int add(int a, int b) { return a + b; }
