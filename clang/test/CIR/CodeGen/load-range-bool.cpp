// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// No range or noundef at -O0, with a non-strict bool load mode, or when
// -fsanitize=bool checks the loaded value.
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O0 -fclangir -emit-cir %s -o %t-O0.cir
// RUN: FileCheck --input-file=%t-O0.cir %s -check-prefix=CIR-NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O0 -fclangir -emit-llvm %s -o %t-O0-cir.ll
// RUN: FileCheck --input-file=%t-O0-cir.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O0 -emit-llvm %s -o %t-O0.ll
// RUN: FileCheck --input-file=%t-O0.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -load-bool-from-mem=nonzero -fclangir -emit-llvm %s -o %t-nonzero-cir.ll
// RUN: FileCheck --input-file=%t-nonzero-cir.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -load-bool-from-mem=nonzero -emit-llvm %s -o %t-nonzero.ll
// RUN: FileCheck --input-file=%t-nonzero.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -load-bool-from-mem=truncate -fclangir -emit-llvm %s -o %t-truncate-cir.ll
// RUN: FileCheck --input-file=%t-truncate-cir.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -load-bool-from-mem=truncate -emit-llvm %s -o %t-truncate.ll
// RUN: FileCheck --input-file=%t-truncate.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fsanitize=bool -fclangir -emit-llvm %s -o %t-ubsan-cir.ll
// RUN: FileCheck --input-file=%t-ubsan-cir.ll %s -check-prefix=NONE
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fsanitize=bool -emit-llvm %s -o %t-ubsan.ll
// RUN: FileCheck --input-file=%t-ubsan.ll %s -check-prefix=NONE

// CIR-NONE-NOT: range<
// CIR-NONE-NOT: noundef align
// NONE-NOT: !range
// NONE-NOT: !noundef

bool gb;

bool load_local() {
  bool b = true;
  return b;
}

// CIR-LABEL: cir.func {{.*}} @_Z10load_localv
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z10load_localv
// LLVM:         %[[V:.*]] = load i8, ptr %{{.*}}, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL:[0-9]+]], !noundef ![[NOUNDEF:[0-9]+]]
// LLVM:         trunc i8 %[[V]] to i1

bool load_global() { return gb; }

// CIR-LABEL: cir.func {{.*}} @_Z11load_globalv
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z11load_globalv
// LLVM:         load i8, ptr @gb, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]

bool load_ptr(bool *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z8load_ptrPb
// CIR:         %[[P:.*]] = cir.load deref align(8) %{{.*}} : !cir.ptr<!cir.ptr<!cir.bool>>, !cir.ptr<!cir.bool>
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %[[P]] : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z8load_ptrPb
// LLVM:         %[[P:.*]] = load ptr, ptr %{{.*}}, align 8, !tbaa !{{[0-9]+}}{{$}}
// LLVM:         load i8, ptr %[[P]], align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]

struct S { int i; bool b; };
bool load_member(S *s) { return s->b; }

// CIR-LABEL: cir.func {{.*}} @_Z11load_memberP1S
// CIR:         cir.load noundef align(4) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z11load_memberP1S
// LLVM:         load i8, ptr %{{.*}}, align 4, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]

bool load_volatile(volatile bool *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z13load_volatilePVb
// CIR:         cir.load volatile noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z13load_volatilePVb
// LLVM:         load volatile i8, ptr %{{.*}}, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]

// An enum with bool as its underlying type has a boolean representation.
enum BE : bool { BF, BT };
BE load_bool_enum(BE *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z14load_bool_enumP2BE
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z14load_bool_enumP2BE
// LLVM:         load i8, ptr %{{.*}}, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]

unsigned _BitInt(1) load_bitint1(unsigned _BitInt(1) *p) { return *p; }

// CIR-LABEL: cir.func {{.*}} @_Z12load_bitint1PDU1_
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.int<u, 1, bitint>>, !cir.int<u, 1, bitint>

// LLVM-LABEL: define {{.*}} i1 @_Z12load_bitint1PDU1_
// LLVM:         %[[V:.*]] = load i8, ptr %{{.*}}, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]
// LLVM:         trunc i8 %[[V]] to i1

bool load_atomic(bool *p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }

// CIR-LABEL: cir.func {{.*}} @_Z11load_atomicPb
// CIR:         cir.load noundef align(1) syncscope(system) atomic(seq_cst) range<i8, 0, 2> %{{.*}} : !cir.ptr<!u8i>, !u8i
// CIR:         cir.load noundef align(1) range<i8, 0, 2> %{{.*}} : !cir.ptr<!cir.bool>, !cir.bool

// LLVM-LABEL: define {{.*}} i1 @_Z11load_atomicPb
// LLVM:         load atomic i8, ptr %{{.*}} seq_cst, align 1, !range ![[BOOL]], !noundef ![[NOUNDEF]]
// LLVM:         load i8, ptr %{{.*}}, align 1, !tbaa !{{[0-9]+}}, !range ![[BOOL]], !noundef ![[NOUNDEF]]

// LLVM-DAG: ![[BOOL]] = !{i8 0, i8 2}
// LLVM-DAG: ![[NOUNDEF]] = !{}
