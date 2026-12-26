// RUN: %clang_cc1 -emit-llvm %s -o - -O | FileCheck %s

// CHECK-LABEL: @sad16_sse2(
// CHECK-NOT: alloca
// CHECK: call { i32, ptr, ptr } asm sideeffect "$0 $1 $2 $3", "=r,=r,=r,r,0,1,2{{.*}}"(
// CHECK-NEXT: extractvalue { i32, ptr, ptr } %{{.*}}, 1
// CHECK-NEXT: call i32 asm sideeffect "set $0 $1", "=r,r{{.*}}"(ptr %{{.*}})
// CHECK-NEXT: ret i32

// PR2094

int sad16_sse2(void *v, unsigned char *blk2, unsigned char *blk1,
               int stride, int h) {
    int ret;
    asm volatile( "%0 %1 %2 %3"
        : "+r" (h), "+r" (blk1), "+r" (blk2)
        : "r" ((long)stride));
    asm volatile("set %0 %1" : "=r"(ret) : "r"(blk1));
    return ret;
}
