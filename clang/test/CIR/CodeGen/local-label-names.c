// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

// GNU local labels let distinct labels of one function share a name. Each
// label gets its own CIR name, so every goto and block address reaches the
// label of its own expansion.

#define SKIP_IF(c)                                                             \
  do {                                                                         \
    __label__ skip;                                                            \
    if (c)                                                                     \
      goto skip;                                                               \
    r += 1;                                                                    \
  skip:                                                                        \
    r *= 2;                                                                    \
  } while (0)

int twice(int a, int b) {
  int r = 0;
  SKIP_IF(a);
  SKIP_IF(b);
  return r;
}

// CIR-LABEL: cir.func {{.*}} @twice
// CIR:         cir.goto "skip"
// CIR:         cir.label "skip"
// CIR:         cir.goto "skip.1"
// CIR:         cir.label "skip.1"

// LLVM-LABEL: define dso_local i32 @twice(
// LLVM:         br i1 %{{.*}}, label %[[GOTO1:[a-z0-9.]+]], label %[[ADD1:[a-z0-9.]+]]
// LLVM:       [[GOTO1]]:
// LLVM-NEXT:    br label %[[SKIP1:[a-z0-9.]+]]
// LLVM:       [[ADD1]]:
// LLVM:         br label %[[SKIP1]]
// LLVM:       [[SKIP1]]:
// LLVM:         br i1 %{{.*}}, label %[[GOTO2:[a-z0-9.]+]], label %[[ADD2:[a-z0-9.]+]]
// LLVM:       [[GOTO2]]:
// LLVM-NEXT:    br label %[[SKIP2:[a-z0-9.]+]]
// LLVM:       [[ADD2]]:
// LLVM:         br label %[[SKIP2]]
// LLVM:       [[SKIP2]]:

// A function-scope label with the same name as a local label.
int shadow(int a) {
  int r = 0;
  SKIP_IF(a);
  if (r)
    goto skip;
  r = 7;
skip:
  return r;
}

// CIR-LABEL: cir.func {{.*}} @shadow
// CIR:         cir.goto "skip"
// CIR:         cir.label "skip"
// CIR:         cir.goto "skip.1"
// CIR:         cir.label "skip.1"

// LLVM-LABEL: define dso_local i32 @shadow(
// LLVM:         br i1 %{{.*}}, label %[[GOTO1:[a-z0-9.]+]], label %[[ADD1:[a-z0-9.]+]]
// LLVM:       [[GOTO1]]:
// LLVM-NEXT:    br label %[[SKIP1:[a-z0-9.]+]]
// LLVM:       [[ADD1]]:
// LLVM:         br label %[[SKIP1]]
// LLVM:       [[SKIP1]]:
// LLVM:         br i1 %{{.*}}, label %[[GOTO2:[a-z0-9.]+]], label %[[SET7:[a-z0-9.]+]]
// LLVM:       [[GOTO2]]:
// LLVM-NEXT:    br label %[[SKIP2:[a-z0-9.]+]]
// LLVM:       [[SET7]]:
// LLVM-NEXT:    store i32 7
// LLVM-NEXT:    br label %[[SKIP2]]
// LLVM:       [[SKIP2]]:
// LLVM:         ret i32

#define ADDR_OF_LOCAL(out)                                                     \
  do {                                                                         \
    __label__ here;                                                            \
    out = &&here;                                                              \
  here:;                                                                       \
  } while (0)

void *addrs(int sel) {
  void *p, *q;
  ADDR_OF_LOCAL(p);
  ADDR_OF_LOCAL(q);
  return sel ? p : q;
}

// CIR-LABEL: cir.func {{.*}} @addrs
// CIR:         cir.block_address <@addrs, "here">
// CIR:         cir.label "here"
// CIR:         cir.block_address <@addrs, "here.1">
// CIR:         cir.label "here.1"

// LLVM-LABEL: define dso_local ptr @addrs(
// LLVM:         store ptr blockaddress(@addrs, %[[HERE1:[a-z0-9.]+]]), ptr
// LLVM-NEXT:    br label %[[HERE1]]
// LLVM:       [[HERE1]]:
// LLVM:         store ptr blockaddress(@addrs, %[[HERE2:[a-z0-9.]+]]), ptr
// LLVM-NEXT:    br label %[[HERE2]]
// LLVM:       [[HERE2]]:
