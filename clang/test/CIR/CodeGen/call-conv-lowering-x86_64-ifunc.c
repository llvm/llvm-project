// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fclangir-call-conv-lowering -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s

typedef struct {
  long a;
  long b;
  long c;
} Record;

typedef Record (*FunctionPointer)(Record);

static Record implementation(Record input) {
  input.a += 1;
  input.b += 2;
  input.c += 3;
  return input;
}

static FunctionPointer resolver(void) {
  return implementation;
}

Record calculate(Record input)
    __attribute__((ifunc("resolver")));

Record caller(Record input) {
  return calculate(input);
}

// CHECK: @calculate = ifunc void (ptr, ptr), ptr @resolver

// CHECK-DAG: call void @calculate(ptr{{.*}}sret(%struct.Record) align 8 {{.*}}, ptr{{.*}}byval(%struct.Record) align 8
// CHECK-DAG: define internal ptr @resolver()
// CHECK-DAG: define internal void @implementation(ptr{{.*}}sret(%struct.Record) align 8 {{.*}}, ptr{{.*}}byval(%struct.Record) align 8
