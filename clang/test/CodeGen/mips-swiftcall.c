// RUN: %clang_cc1 -no-enable-noundef-analysis -triple mips-unknown-linux-gnu -emit-llvm -o - %s \
// RUN:   | FileCheck %s -DINT=i32
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple mipsel-unknown-linux-gnu -emit-llvm -o - %s \
// RUN:   | FileCheck %s -DINT=i32
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple mips64-unknown-linux-gnuabin32 -target-abi n32 -emit-llvm -o - %s \
// RUN:   | FileCheck %s -DINT=i32
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple mips64-unknown-linux-gnuabi64 -target-abi n64 -emit-llvm -o - %s \
// RUN:   | FileCheck %s -DINT=i64
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple mips64el-unknown-linux-gnuabi64 -target-abi n64 -emit-llvm -o - %s \
// RUN:   | FileCheck %s -DINT=i64

#define SWIFTCALL __attribute__((swiftcall))
#define CONTEXT __attribute__((swift_context))
#define ERROR __attribute__((swift_error_result))

// INT in the check lines is the pointer-sized integer type.
typedef __INTPTR_TYPE__ intptr;

SWIFTCALL void context(CONTEXT void *self) {}
// CHECK-LABEL: define{{.*}} swiftcc void @context(ptr swiftself %self)

SWIFTCALL void context_error(CONTEXT void *self, ERROR void **error) {
  *error = self;
}
// CHECK-LABEL: define{{.*}} swiftcc void @context_error(
// CHECK-SAME:    ptr swiftself %self, ptr swifterror [[ERROR:%.*]])
// CHECK:         [[TEMP:%.*]] = alloca ptr, align
// CHECK:         [[RESULT:%.*]] = load ptr, ptr [[TEMP]], align
// CHECK-NEXT:    store ptr [[RESULT]], ptr [[ERROR]], align
// CHECK-NEXT:    ret void

void call_context_error(void *self) {
  void *error = 0;
  context_error(self, &error);
}
// CHECK-LABEL: define{{.*}} void @call_context_error(
// CHECK:         [[TEMP:%.*]] = alloca swifterror ptr, align
// CHECK:         call swiftcc void @context_error(ptr swiftself {{%.*}}, ptr swifterror [[TEMP]])

// Up to four pointer-sized values are passed and returned directly.
typedef struct { intptr a, b, c, d; } four_words;

SWIFTCALL four_words return_four(void) { return (four_words){1, 2, 3, 4}; }
// CHECK-LABEL: define{{.*}} swiftcc {{.*}} @return_four()
// CHECK:         ret { [[INT]], [[INT]], [[INT]], [[INT]] }

SWIFTCALL void take_four(four_words s) {}
// CHECK-LABEL: define{{.*}} swiftcc void @take_four(
// CHECK-SAME:    [[INT]] %{{.*}}, [[INT]] %{{.*}}, [[INT]] %{{.*}}, [[INT]] %{{.*}})

// Anything larger is indirect.
typedef struct { intptr a, b, c, d, e; } five_words;

SWIFTCALL five_words return_five(void) { return (five_words){1, 2, 3, 4, 5}; }
// CHECK-LABEL: define{{.*}} swiftcc void @return_five(ptr {{.*}}sret(%struct.five_words)

SWIFTCALL void take_five(five_words s) {}
// CHECK-LABEL: define{{.*}} swiftcc void @take_five(ptr {{[^,]*}})
