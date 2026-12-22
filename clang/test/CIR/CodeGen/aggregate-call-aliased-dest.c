// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fno-clangir-call-conv-lowering -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM

struct Value { long first, second, third; };
extern struct Value dest;
struct Value build(void);
void consume(const struct Value *);

// build() can read dest while constructing its result.
void assign(void) { dest = build(); }

// CIR-LABEL: cir.func {{.*}}@assign(
// CIR: %[[TMP:.*]] = cir.alloca {{.*}} : !cir.ptr<!rec_Value>
// CIR: %[[DEST:.*]] = cir.get_global @dest
// CIR: %[[R:.*]] = cir.call @build()
// CIR: cir.store {{.*}}%[[R]], %[[TMP]] :
// CIR: cir.copy %[[TMP]] {{.*}}to %[[DEST]]

// LLVM-LABEL: define {{.*}}@assign(
// LLVM: %[[TMP:.*]] = alloca %struct.Value
// LLVM: call void @build(ptr {{.*}}sret(%struct.Value) align 8 %[[TMP]])
// LLVM: call void @llvm.memcpy{{.*}}(ptr align 8 @dest, ptr align 8 %[[TMP]], i64 24, i1 false)

// Initialization can still use the local as the return slot.
void init(void) {
  struct Value local = build();
  consume(&local);
}

// CIR-LABEL: cir.func {{.*}}@init(
// CIR-NOT: cir.copy
// CIR: %[[LOCAL:.*]] = cir.alloca "local" {{.*}} : !cir.ptr<!rec_Value>
// CIR-NOT: cir.copy
// CIR: %[[RESULT:.*]] = cir.call @build()
// CIR-NEXT: cir.store {{.*}}%[[RESULT]], %[[LOCAL]] :
// CIR-NEXT: cir.call @consume(%[[LOCAL]])
// CIR-NEXT: cir.return

// LLVM-LABEL: define {{.*}}@init(
// LLVM: %[[LOCAL:.*]] = alloca %struct.Value
// LLVM: call void @build(ptr {{.*}}sret(%struct.Value) align 8 %[[LOCAL]])
// LLVM: call void @consume(ptr {{.*}}%[[LOCAL]])
