// RUN: %clang_cc1 -triple wasm32-unknown-unknown-wasm -Werror=unsequenced -emit-llvm -o - %s | FileCheck %s --implicit-check-not=addrspacecast
// RUN: %clang_cc1 -triple wasm32-unknown-unknown-wasm -O1 -emit-llvm -o - %s | FileCheck %s --check-prefix=VALUE --implicit-check-not=addrspacecast
// RUN: %clang_cc1 -triple wasm32-unknown-unknown-wasm -O1 -S -o - %s | FileCheck %s --check-prefix=ASM
// RUN: %clang_cc1 -triple wasm32-unknown-unknown-wasm -emit-pch -o %t %s
// RUN: %clang_cc1 -triple wasm32-unknown-unknown-wasm -include-pch %t -x c++ -emit-llvm -o - /dev/null | FileCheck %s --check-prefix=PCH --implicit-check-not=addrspacecast

extern "C" {
int initialize_value();
int exported_g [[clang::wasm_global]] = 0;
unsigned char narrow_g [[clang::wasm_global]] = 0;

extern int redeclared_g [[clang::wasm_global]];
auto redeclared_g = 0;
int *pointer_g [[clang::wasm_global]];

extern const int imported_g [[clang::wasm_global]]
    __attribute__((import_module("env"), import_name("imported_g")));

int dynamic_g [[clang::wasm_global]] = initialize_value();

int get_import(void) { return imported_g; }

void write_pointee(int value) {
  *pointer_g = value;
}

int get_static_global() {
  static int value [[clang::wasm_global]] = initialize_value();
  return ++value;
}
}

template <class T> struct Counter {
  static T value [[clang::wasm_global]];
};
template <class T> T Counter<T>::value = T{};
Counter<int> &get_counter();
extern "C" int get_class_global() {
  return get_counter().value;
}

extern "C" int update_class_global() {
  return get_counter().value += initialize_value();
}

extern "C" int update_global() {
  return exported_g += 1;
}
extern "C" int update_narrow_global(int value) {
  return narrow_g += value;
}
extern "C" int copy_reference() {
  const int &value = exported_g;
  exported_g = 7;
  return value;
}
// CHECK-DAG: @exported_g = addrspace(1) global i32 0
// CHECK-DAG: @narrow_g = addrspace(1) global i8 0
// CHECK-DAG: @redeclared_g = addrspace(1) global i32 0
// CHECK-DAG: @pointer_g = addrspace(1) global ptr null
// CHECK-DAG: @imported_g = external addrspace(1) constant i32{{.*}} #[[IMPORT_ATTR:[0-9]+]]
// CHECK-DAG: @dynamic_g = addrspace(1) global i32 0
// CHECK-DAG: [[STATIC:@[^ ]+]] = internal addrspace(1) global i32 0
// CHECK-DAG: @_ZN7CounterIiE5valueE = {{.*}}addrspace(1) global i32 0
// CHECK: [[INITIAL:%.*]] = call {{.*}}i32 @initialize_value()
// CHECK: store i32 [[INITIAL]], ptr addrspace(1) @dynamic_g
// CHECK-LABEL: define{{.*}} @get_import()
// CHECK: load i32, ptr addrspace(1) @imported_g
// CHECK-LABEL: define{{.*}} @write_pointee(
// CHECK: [[POINTER:%.*]] = load ptr, ptr addrspace(1) @pointer_g
// CHECK: store i32 {{.*}}, ptr [[POINTER]]
// CHECK-LABEL: define{{.*}} @get_static_global(
// CHECK: call i32 @initialize_value()
// CHECK: store i32 {{.*}}, ptr addrspace(1) [[STATIC]]
// CHECK: load i32, ptr addrspace(1) [[STATIC]]
// CHECK: store i32 {{.*}}, ptr addrspace(1) [[STATIC]]
// CHECK-LABEL: define{{.*}} @get_class_global(
// CHECK: load i32, ptr addrspace(1) @_ZN7CounterIiE5valueE
// CHECK-LABEL: define{{.*}} @update_global()
// CHECK: load i32, ptr addrspace(1) @exported_g
// CHECK: store i32 {{.*}}, ptr addrspace(1) @exported_g
// CHECK: attributes #[[IMPORT_ATTR]] = { {{.*}}"wasm-import-module"="env"{{.*}}"wasm-import-name"="imported_g"

// VALUE-LABEL: define{{.*}} @get_class_global(
// VALUE: call {{.*}}ptr @_Z11get_counterv()
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: [[MEMBER:%.*]] = load i32, ptr addrspace(1) @_ZN7CounterIiE5valueE
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: ret i32 [[MEMBER]]
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: }
// VALUE-LABEL: define{{.*}} @update_class_global(
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: call {{.*}}i32 @initialize_value()
// VALUE: call {{.*}}ptr @_Z11get_counterv()
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: store i32 [[UPDATED:%[^,]+]], ptr addrspace(1) @_ZN7CounterIiE5valueE
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: ret i32 [[UPDATED]]
// VALUE-NOT: call {{.*}}@_Z11get_counterv
// VALUE: }
// VALUE-LABEL: define{{.*}} @update_global(
// VALUE: [[OLD:%.*]] = load i32, ptr addrspace(1) @exported_g
// VALUE: [[NEW:%.*]] = add {{.*}}i32 [[OLD]], 1
// VALUE: store i32 [[NEW]], ptr addrspace(1) @exported_g
// VALUE: ret i32 [[NEW]]

// VALUE-LABEL: define{{.*}} @copy_reference(
// VALUE: [[COPY:%.*]] = load i32, ptr addrspace(1) @exported_g
// VALUE: store i32 7, ptr addrspace(1) @exported_g
// VALUE: ret i32 [[COPY]]

// PCH-LABEL: define{{.*}} @update_global()
// PCH: load i32, ptr addrspace(1) @exported_g
// PCH: store i32 {{.*}}, ptr addrspace(1) @exported_g

// ASM-LABEL: update_global:
// ASM: global.get exported_g
// ASM: global.set exported_g

// ASM-LABEL: update_narrow_global:
// ASM: global.get narrow_g
// ASM-NOT: i32.load
// ASM: i32.add
// ASM: i32.const 255
// ASM: i32.and
// ASM: global.set narrow_g
// ASM-NOT: i32.store
// ASM: end_function