/* RUN: %clang_cc1 %s -emit-llvm -o - | FileCheck %s

// CHECK: %struct.OptionDef = type { ptr, i32, %union.anon }
// CHECK: @options = {{.*}}constant [3 x %struct.OptionDef] [%struct.OptionDef { ptr @{{.*}}, i32 0, %union.anon { i32 3 } }, %struct.OptionDef { ptr @{{.*}}, i32 0, %union.anon { i32 4 } }, %struct.OptionDef zeroinitializer]
// CHECK-NOT: zeroinitializer

The FE must not generate padding here between array elements.  PR 2533. */

typedef struct {
 const char *name;
 int flags;
 union {
   int x;
 } u;
} OptionDef;

const OptionDef options[] = {
 /* main options */
 { "a", 0, {3} },
 { "b", 0, {4} },
 { 0, },
};
