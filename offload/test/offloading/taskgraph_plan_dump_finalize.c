// RUN: %libomptarget-compile-generic -fopenmp-version=60 && \
// RUN: env LIBOMPTARGET_TASKGRAPH_TRACE=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic

// REQUIRES: omp_taskgraph_experimental

// The data plan of a graph of target constructs, as dumped when the graph is
// finalized: the ranges the maps were gathered into, each argument's place in
// them, and the operations of each leaf.  Nothing here depends on a replay, so
// the dump shows no device addresses and does not say which copies run.
//
//   - Two leaves mapping parts of one array share a range.  Each leaf's map
//     balances by itself, so each is on the perimeter: it is the one that
//     copies if the graph creates the mapping.
//   - `always` is carried by the argument.
//   - A scalar passed by value is a literal, as is the last argument of each
//     leaf, which stands for the kernel's launch environment.
//
// Range ids follow host addresses, so they are matched by size.

#include <stdio.h>

int A[64], B[32], C[16];

int main(void) {
  int K = 3;
  for (int It = 0; It < 3; ++It) {
#pragma omp taskgraph
    {
#pragma omp target map(tofrom : A[0 : 64])
      A[0] += K;
#pragma omp target map(to : A[8 : 8]) map(from : B[0 : 32])
      B[0] = A[8] + 1;
#pragma omp target map(always, to : C[0 : 16])
      C[0] += 1;
    }
  }

  // CHECK-LABEL: Target graph plan:
  // CHECK: Ranges:
  // CHECK-DAG: Id: [[A:[0-9]+]], Host addr: 0x{{[0-9a-f]+}}, Size: 256{{$}}
  // CHECK-DAG: Id: [[B:[0-9]+]], Host addr: 0x{{[0-9a-f]+}}, Size: 128{{$}}
  // CHECK-DAG: Id: [[C:[0-9]+]], Host addr: 0x{{[0-9a-f]+}}, Size: 64{{$}}
  // CHECK: Graph 0x{{[0-9a-f]+}}:
  // CHECK-NEXT: sequential {
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 0/0: mapped (range: [[A]], offset: 0, size: 256, in (perimeter), out (perimeter))
  // CHECK-NEXT: 1/1: literal (3)
  // CHECK-NEXT: 2/2: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: 1: launch
  // CHECK-NEXT: 2: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 3/0: mapped (range: [[B]], offset: 0, size: 128, out (perimeter))
  // CHECK-NEXT: 4/1: mapped (range: [[A]], offset: 32, size: 32, in (perimeter))
  // CHECK-NEXT: 5/2: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 1)
  // CHECK-NEXT: 1: launch
  // CHECK-NEXT: 2: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 6/0: mapped (range: [[C]], offset: 0, size: 64, in (perimeter), always)
  // CHECK-NEXT: 7/1: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: 1: launch
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  //
  // The plan is built once, when the graph is recorded.
  // CHECK-NOT: Target graph plan:
  //
  // CHECK: A[0] = 9, B[0] = 1, C[0] = 0
  printf("A[0] = %d, B[0] = %d, C[0] = %d\n", A[0], B[0], C[0]);
  return 0;
}
