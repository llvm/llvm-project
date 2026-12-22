// RUN: %clang_cc1 -fopenmp -Wno-openmp-mapping -x c++ \
// RUN:   -triple x86_64-pc-windows-msvc \
// RUN:   -fopenmp-targets=x86_64-pc-windows-msvc -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -Wno-openmp-mapping -x c++ \
// RUN:   -triple x86_64-pc-windows-msvc -aux-triple x86_64-pc-windows-msvc \
// RUN:   -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc \
// RUN:   -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp -Wno-openmp-mapping -x c++ \
// RUN:   -triple x86_64-pc-windows-msvc -aux-triple x86_64-pc-windows-msvc \
// RUN:   -fopenmp-is-target-device -fcxx-exceptions -fexceptions \
// RUN:   -fopenmp-host-ir-file-path %t-host.bc -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// expected-no-diagnostics

// On the device, mapped dynamic classes have their vtables emitted for
// target data directives too. Under the MS ABI that also emits the deleting
// destructor, so Sema has to prepare it. This used to crash.

class EnterData { public: virtual ~EnterData(); };
class Data { public: virtual ~Data(); };
class Target { public: virtual ~Target(); };

extern EnterData ED;
extern Data D;
extern Target T;

// CHECK-DAG: define {{.*}}@"??_GEnterData@@{{[^"]*}}"(
// CHECK-DAG: define {{.*}}@"??_GData@@{{[^"]*}}"(
// CHECK-DAG: define {{.*}}@"??_GTarget@@{{[^"]*}}"(
void test() {
#pragma omp target enter data map(to: ED)
#pragma omp target data map(to: D)
  {
  }
#pragma omp target map(to: T)
  {
  }
}
