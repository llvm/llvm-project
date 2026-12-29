// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefixes=LLVMCIR,LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefixes=OGCG,LLVM

// The flexible array member argument used to be emitted as a scalar by the
// target-specific builtin fallback, which crashed (issue #231059). Check other
// targets too, since each of them took a different fallback path.
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s -check-prefix=CIR
// RUN: %clang_cc1 -triple riscv64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s -check-prefix=CIR

struct S {
  char c;
  int arr[] __attribute__((counted_by(c)));
};

void test_issue_231059(struct S *s, int size) {
  *__builtin_counted_by_ref(s->arr) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_issue_231059(
// CIR:   %[[S_ADDR:.*]] = cir.alloca "s"
// CIR:   %[[SIZE_ADDR:.*]] = cir.alloca "size"
// CIR:   %[[SIZE:.*]] = cir.load {{.*}} %[[SIZE_ADDR]] : !cir.ptr<!s32i>, !s32i
// CIR:   %[[SIZE_TRUNC:.*]] = cir.cast integral %[[SIZE]] : !s32i -> !s8i
// CIR:   %[[S:.*]] = cir.load {{.*}} %[[S_ADDR]] : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[S]][0] {name = "c"} : !cir.ptr<!rec_S> -> !cir.ptr<!s8i>
// CIR:   cir.store {{.*}} %[[SIZE_TRUNC]], %[[COUNT_PTR]] : !s8i, !cir.ptr<!s8i>

// LLVM-LABEL: define {{.*}} void @test_issue_231059(
// LLVM:   %[[SIZE:.*]] = load i32, ptr %{{.*}}
// LLVM:   %[[SIZE_TRUNC:.*]] = trunc i32 %[[SIZE]] to i8
// LLVM:   %[[S:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[S]], i64 0
// LLVM:   store i8 %[[SIZE_TRUNC]], ptr %[[COUNT_PTR]], align 1

void test_conditional(int cond, struct S *p, struct S *q, int size) {
  *__builtin_counted_by_ref((cond ? p : q)->arr) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_conditional(
// CIR:   %[[SIZE_TRUNC:.*]] = cir.cast integral %{{.*}} : !s32i -> !s8i
// CIR:   %[[BASE:.*]] = cir.ternary(
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[BASE]][0] {name = "c"} : !cir.ptr<!rec_S> -> !cir.ptr<!s8i>
// CIR:   cir.store {{.*}} %[[SIZE_TRUNC]], %[[COUNT_PTR]] : !s8i, !cir.ptr<!s8i>

// LLVM-LABEL: define {{.*}} void @test_conditional(
// LLVM:   %[[SIZE_TRUNC:.*]] = trunc i32 %{{.*}} to i8
// LLVM:   %[[BASE:.*]] = phi ptr
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[BASE]], i64 0
// LLVM:   store i8 %[[SIZE_TRUNC]], ptr %[[COUNT_PTR]], align 1

struct a {
  char x;
  short count;
  int array[] __attribute__((counted_by(count)));
};

void test_basic(struct a *p, int size) {
  *__builtin_counted_by_ref(p->array) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_basic(
// CIR:   %[[SIZE_TRUNC:.*]] = cir.cast integral %{{.*}} : !s32i -> !s16i
// CIR:   %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_a>>, !cir.ptr<!rec_a>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[P]][1] {name = "count"} : !cir.ptr<!rec_a> -> !cir.ptr<!s16i>
// CIR:   cir.store {{.*}} %[[SIZE_TRUNC]], %[[COUNT_PTR]] : !s16i, !cir.ptr<!s16i>

// LLVM-LABEL: define {{.*}} void @test_basic(
// LLVM:   %[[SIZE_TRUNC:.*]] = trunc i32 %{{.*}} to i16
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[P]], i64 2
// LLVM:   store i16 %[[SIZE_TRUNC]], ptr %[[COUNT_PTR]], align 2

// The count field is reached through several anonymous structs.
struct b {
  int _filler;
  struct {
    int __filler;
    struct {
      int ___filler;
      struct {
        char count;
      };
    };
  };
  struct {
    int filler_;
    struct {
      int filler__;
      struct {
        long array[] __attribute__((counted_by(count)));
      };
    };
  };
};

void test_nested_anon(struct b *p, int size) {
  *__builtin_counted_by_ref(p->array) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_nested_anon(
// CIR:   %[[SIZE_TRUNC:.*]] = cir.cast integral %{{.*}} : !s32i -> !s8i
// CIR:   %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_b>>, !cir.ptr<!rec_b>
// CIR:   %[[ANON0:.*]] = cir.get_member %[[P]][1] {name = ""} : !cir.ptr<!rec_b> -> !cir.ptr<![[REC_ANON0:.*]]>
// CIR:   %[[ANON1:.*]] = cir.get_member %[[ANON0]][1] {name = ""} : !cir.ptr<![[REC_ANON0]]> -> !cir.ptr<![[REC_ANON1:.*]]>
// CIR:   %[[ANON2:.*]] = cir.get_member %[[ANON1]][1] {name = ""} : !cir.ptr<![[REC_ANON1]]> -> !cir.ptr<![[REC_ANON2:.*]]>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[ANON2]][0] {name = "count"} : !cir.ptr<![[REC_ANON2]]> -> !cir.ptr<!s8i>
// CIR:   cir.store {{.*}} %[[SIZE_TRUNC]], %[[COUNT_PTR]] : !s8i, !cir.ptr<!s8i>

// LLVM-LABEL: define {{.*}} void @test_nested_anon(
// LLVM:   %[[SIZE_TRUNC:.*]] = trunc i32 %{{.*}} to i8
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// FIXME: Fold the nested CIR member accesses into a single LLVM GEP.
// LLVMCIR:   %[[ANON0:.*]] = getelementptr inbounds nuw i8, ptr %[[P]], i64 4
// LLVMCIR:   %[[ANON1:.*]] = getelementptr inbounds nuw i8, ptr %[[ANON0]], i64 4
// LLVMCIR:   %[[ANON2:.*]] = getelementptr inbounds nuw i8, ptr %[[ANON1]], i64 4
// LLVMCIR:   %[[COUNT_PTR:.*]] = getelementptr inbounds nuw i8, ptr %[[ANON2]], i64 0
// OGCG:   %[[COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[P]], i64 12
// LLVM:   store i8 %[[SIZE_TRUNC]], ptr %[[COUNT_PTR]], align 1

// Without a counted_by attribute, the builtin returns '(void *) 0'.
struct c {
  char x;
  short count;
  int array[];
};

int test_no_counted_by(struct c *p) {
  if (__builtin_counted_by_ref(p->array))
    return 1;
  return 0;
}

// CIR-LABEL: cir.func {{.*}} @test_no_counted_by(
// CIR:   %[[NULL:.*]] = cir.const #cir.ptr<null> : !cir.ptr<!void>
// CIR:   %[[COND:.*]] = cir.cast ptr_to_bool %[[NULL]] : !cir.ptr<!void> -> !cir.bool
// CIR:   cir.if %[[COND]]

// LLVM-LABEL: define {{.*}} i32 @test_no_counted_by(
// LLVM:   br i1 false

// The usual idiom to set the count only when there is one.
void test_generic(struct c *p, int size) {
  unsigned long int __ignored;

  *_Generic(
    __builtin_counted_by_ref(p->array),
      void *: &__ignored,
      default: __builtin_counted_by_ref(p->array)) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_generic(
// CIR:   %[[IGNORED:.*]] = cir.alloca "__ignored"
// CIR:   %[[SIZE_EXT:.*]] = cir.cast integral %{{.*}} : !s32i -> !u64i
// CIR:   cir.store {{.*}} %[[SIZE_EXT]], %[[IGNORED]] : !u64i, !cir.ptr<!u64i>

// LLVM-LABEL: define {{.*}} void @test_generic(
// LLVM:   %[[IGNORED:.*]] = alloca i64
// LLVM:   %[[SIZE_EXT:.*]] = sext i32 %{{.*}} to i64
// LLVM:   store i64 %[[SIZE_EXT]], ptr %[[IGNORED]]

// The count belongs to p even when p->ptr points to the same type.
struct d {
  int x;
  short count;
  struct d *ptr __attribute__((counted_by(count)));
};

void test_pointer_member(struct d *p, int size) {
  *__builtin_counted_by_ref(p->ptr) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_pointer_member(
// CIR:   %[[SIZE_TRUNC:.*]] = cir.cast integral %{{.*}} : !s32i -> !s16i
// CIR:   %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_d>>, !cir.ptr<!rec_d>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[P]][1] {name = "count"} : !cir.ptr<!rec_d> -> !cir.ptr<!s16i>
// CIR:   cir.store {{.*}} %[[SIZE_TRUNC]], %[[COUNT_PTR]] : !s16i, !cir.ptr<!s16i>

// LLVM-LABEL: define {{.*}} void @test_pointer_member(
// LLVM:   %[[SIZE_TRUNC:.*]] = trunc i32 %{{.*}} to i16
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[P]], i64 4
// LLVM:   store i16 %[[SIZE_TRUNC]], ptr %[[COUNT_PTR]], align 2

// Both subobjects have the same count declaration. Preserve the selected one.
struct pair {
  struct d first, second;
};

short test_second(struct pair *p) {
  return *__builtin_counted_by_ref((*p).second.ptr);
}

// CIR-LABEL: cir.func {{.*}} @test_second(
// CIR:   %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_pair>>, !cir.ptr<!rec_pair>
// CIR:   %[[SECOND:.*]] = cir.get_member %[[P]][1] {name = "second"} : !cir.ptr<!rec_pair> -> !cir.ptr<!rec_d>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[SECOND]][1] {name = "count"} : !cir.ptr<!rec_d> -> !cir.ptr<!s16i>
// CIR:   cir.load {{.*}} %[[COUNT_PTR]] : !cir.ptr<!s16i>, !s16i

// LLVM-LABEL: define {{.*}} i16 @test_second(
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[SECOND:.*]] = getelementptr inbounds nuw i8, ptr %[[P]], i64 16
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[SECOND]], i64 4
// LLVM:   load i16, ptr %[[COUNT_PTR]], align 2

// The flexible array member's struct is named and nested in another struct
// (issue #182575).
struct outer {
  struct inner {
    int counter;
    int ent[] __attribute__((counted_by(counter)));
  } *entries;
};

void test_named_nested(struct inner *entries, int count) {
  *__builtin_counted_by_ref(entries->ent) = count;
}

// CIR-LABEL: cir.func {{.*}} @test_named_nested(
// CIR:   %[[ENTRIES:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_inner>>, !cir.ptr<!rec_inner>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[ENTRIES]][0] {name = "counter"} : !cir.ptr<!rec_inner> -> !cir.ptr<!s32i>
// CIR:   cir.store {{.*}} %{{.*}}, %[[COUNT_PTR]] : !s32i, !cir.ptr<!s32i>

// LLVM-LABEL: define {{.*}} void @test_named_nested(
// LLVM:   %[[ENTRIES:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[ENTRIES]], i64 0
// LLVM:   store i32 %{{.*}}, ptr %[[COUNT_PTR]], align 4

// The base is not a pointer, so it is emitted as an lvalue.
void test_dot(int size) {
  struct a s;
  *__builtin_counted_by_ref(s.array) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_dot(
// CIR:   %[[S:.*]] = cir.alloca "s" {{.*}} : !cir.ptr<!rec_a>
// CIR:   %[[SIZE_TRUNC:.*]] = cir.cast integral %{{.*}} : !s32i -> !s16i
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[S]][1] {name = "count"} : !cir.ptr<!rec_a> -> !cir.ptr<!s16i>
// CIR:   cir.store {{.*}} %[[SIZE_TRUNC]], %[[COUNT_PTR]] : !s16i, !cir.ptr<!s16i>

// LLVM-LABEL: define {{.*}} void @test_dot(
// LLVM:   %[[S:.*]] = alloca %struct.a
// LLVM:   %[[SIZE_TRUNC:.*]] = trunc i32 %{{.*}} to i16
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[S]], i64 2
// LLVM:   store i16 %[[SIZE_TRUNC]], ptr %[[COUNT_PTR]], align 2

// The count field is addressed from 'p->next', not from 'p'.
struct n {
  struct n *next;
  int count;
  int array[] __attribute__((counted_by(count)));
};

void test_member_base(struct n *p, int size) {
  *__builtin_counted_by_ref(p->next->array) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_member_base(
// CIR:   %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_n>>, !cir.ptr<!rec_n>
// CIR:   %[[NEXT_ADDR:.*]] = cir.get_member %[[P]][0] {name = "next"} : !cir.ptr<!rec_n> -> !cir.ptr<!cir.ptr<!rec_n>>
// CIR:   %[[NEXT:.*]] = cir.load {{.*}} %[[NEXT_ADDR]] : !cir.ptr<!cir.ptr<!rec_n>>, !cir.ptr<!rec_n>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[NEXT]][1] {name = "count"} : !cir.ptr<!rec_n> -> !cir.ptr<!s32i>
// CIR:   cir.store {{.*}} %{{.*}}, %[[COUNT_PTR]] : !s32i, !cir.ptr<!s32i>

// LLVM-LABEL: define {{.*}} void @test_member_base(
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// LLVM:   %[[NEXT_ADDR:.*]] = getelementptr inbounds nuw i8, ptr %[[P]], i64 0
// LLVM:   %[[NEXT:.*]] = load ptr, ptr %[[NEXT_ADDR]]
// LLVM:   %[[COUNT_PTR:.*]] = getelementptr inbounds{{( nuw)?}} i8, ptr %[[NEXT]], i64 8
// LLVM:   store i32 %{{.*}}, ptr %[[COUNT_PTR]], align 4

// The count field is in a struct inside an anonymous union.
struct u {
  int x;
  union {
    struct {
      long count;
    };
    int i;
  };
  int array[] __attribute__((counted_by(count)));
};

void test_union(struct u *p, int size) {
  *__builtin_counted_by_ref(p->array) = size;
}

// CIR-LABEL: cir.func {{.*}} @test_union(
// CIR:   %[[SIZE_EXT:.*]] = cir.cast integral %{{.*}} : !s32i -> !s64i
// CIR:   %[[P:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!rec_u>>, !cir.ptr<!rec_u>
// CIR:   %[[UNION:.*]] = cir.get_member %[[P]][1] {name = ""} : !cir.ptr<!rec_u> -> !cir.ptr<![[REC_UNION:.*]]>
// CIR:   %[[STRUCT:.*]] = cir.get_member %[[UNION]][0] {name = ""} : !cir.ptr<![[REC_UNION]]> -> !cir.ptr<![[REC_STRUCT:.*]]>
// CIR:   %[[COUNT_PTR:.*]] = cir.get_member %[[STRUCT]][0] {name = "count"} : !cir.ptr<![[REC_STRUCT]]> -> !cir.ptr<!s64i>
// CIR:   cir.store {{.*}} %[[SIZE_EXT]], %[[COUNT_PTR]] : !s64i, !cir.ptr<!s64i>

// LLVM-LABEL: define {{.*}} void @test_union(
// LLVM:   %[[SIZE_EXT:.*]] = sext i32 %{{.*}} to i64
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// LLVMCIR:   %[[UNION:.*]] = getelementptr inbounds nuw i8, ptr %[[P]], i64 8
// LLVMCIR:   %[[COUNT_PTR:.*]] = getelementptr inbounds nuw i8, ptr %[[UNION]], i64 0
// OGCG:   %[[COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[P]], i64 8
// LLVM:   store i64 %[[SIZE_EXT]], ptr %[[COUNT_PTR]], align 8

// Preserve field annotations when taking the address of the count.
struct annotated {
  int count __attribute__((annotate("count")));
  int array[] __attribute__((counted_by(count)));
};

int test_annotated_count(struct annotated *p) {
  return *__builtin_counted_by_ref(p->array);
}

// CIR-LABEL: cir.func {{.*}} @test_annotated_count(
// CIR:   %[[FIELD:.*]] = cir.get_member %{{.*}}[0] {name = "count"} : !cir.ptr<!rec_annotated> -> !cir.ptr<!s32i>
// CIR:   %[[ANN:.*]] = cir.ptr_annotation %[[FIELD]] [#cir.annotation<"count">] : !cir.ptr<!s32i>
// CIR:   cir.load {{.*}} %[[ANN]] : !cir.ptr<!s32i>, !s32i

// LLVM-LABEL: define {{.*}} i32 @test_annotated_count(
// LLVM:   %[[P:.*]] = load ptr, ptr %{{.*}}
// LLVMCIR:   %[[FIELD:.*]] = getelementptr inbounds nuw i8, ptr %[[P]], i64 0
// LLVMCIR:   %[[COUNT_PTR:.*]] = call ptr @llvm.ptr.annotation.{{.*}}(ptr %[[FIELD]],
// OGCG:   %[[COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[P]], i64 0
// LLVM:   load i32, ptr %[[COUNT_PTR]], align 4
