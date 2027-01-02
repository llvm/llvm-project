// Smoke test for the PowerPC TargetCIRGenInfo selection in
// CIRGenModule::getTargetCIRGenInfo(). PowerPC used to fall through to the
// x86_64 target info, so check that every PowerPC ELF triple still emits CIR
// and keeps its triple. There is no PowerPC-specific CIR yet (ABI lowering is
// not implemented), so the function is emitted without any ABI adjustments.
// AIX is not covered: it needs the XL C++ ABI, which CIR doesn't support yet.

// RUN: %clang_cc1 -triple powerpc64le-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC64LE
// RUN: %clang_cc1 -triple powerpc64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC64
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC32
// RUN: %clang_cc1 -triple powerpcle-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,PPC32LE

// PPC64LE: cir.triple = "powerpc64le-unknown-linux-gnu"
// PPC64: cir.triple = "powerpc64-unknown-linux-gnu"
// PPC32: cir.triple = "powerpc-unknown-linux-gnu"
// PPC32LE: cir.triple = "powerpcle-unknown-linux-gnu"

// CIR: cir.func {{.*}}@add(
// CIR:   cir.add
int add(int a, int b) { return a + b; }
