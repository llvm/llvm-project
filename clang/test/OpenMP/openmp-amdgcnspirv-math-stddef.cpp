// RUN: %clang_cc1 -x c++ -internal-isystem %S/../Headers/Inputs/include -fopenmp \
// RUN:   -triple x86_64-unknown-linux-gnu -fopenmp-targets=spirv64-amd-amdhsa \
// RUN:   -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -x c++ -include __clang_openmp_device_functions.h \
// RUN:   -internal-isystem %S/../../lib/Headers/openmp_wrappers \
// RUN:   -internal-isystem %S/../Headers/Inputs/include -fopenmp \
// RUN:   -triple spirv64-amd-amdhsa -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -fopenmp-targets=spirv64-amd-amdhsa -fopenmp-is-target-device \
// RUN:   -fopenmp-host-ir-file-path %t-host.bc -fsyntax-only -verify %s

// expected-no-diagnostics

// spirv64-amd-amdhsa defines __AMDGCN__ but does not match arch(amdgcn). The
// math wrappers must not include headers such as <stddef.h> (via <omp.h>) in
// a declare variant region whose declarations are discarded, otherwise later
// includes see their guards already defined and the declarations are missing.
#include <cmath>

#include <cstddef>

int main() { return 0; }