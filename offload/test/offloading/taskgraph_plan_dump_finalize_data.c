// RUN: %libomptarget-compile-generic -fopenmp-version=60 && \
// RUN: env LIBOMPTARGET_TASKGRAPH_TRACE=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic

// REQUIRES: omp_taskgraph_experimental

// The data plan of a graph holding data-mapping constructs, as dumped when the
// graph is finalized.
//
//   - A is mapped by an enter data and unmapped by an exit data, so those two
//     are on the perimeter of its range and the target region between them,
//     which finds A mapped, is not.
//   - `target update` copies whoever mapped the range.
//   - B is released by an exit data with nothing in the graph having mapped
//     it, so that exit data copies out only if a replay finds it dropping the
//     last reference to a mapping made outside the graph.
//
// Range ids follow host addresses, so they are matched by size.

#include <stdio.h>

int A[64], B[32];

int main(void) {
  for (int It = 0; It < 3; ++It) {
#pragma omp target enter data map(to : B[0 : 32])
#pragma omp taskgraph
    {
#pragma omp target enter data map(to : A[0 : 64])
#pragma omp target map(tofrom : A[0 : 64]) map(tofrom : B[0 : 32])
      {
        A[0] += 1;
        B[0] += 2;
      }
#pragma omp target update from(A[0 : 8])
#pragma omp target exit data map(from : A[0 : 64])
#pragma omp target exit data map(from : B[0 : 32])
    }
  }

  // CHECK-LABEL: Target graph plan:
  // CHECK: Ranges:
  // CHECK-DAG: Id: [[A:[0-9]+]], Host addr: 0x{{[0-9a-f]+}}, Size: 256{{$}}
  // CHECK-DAG: Id: [[B:[0-9]+]], Host addr: 0x{{[0-9a-f]+}}, Size: 128{{$}}
  // CHECK: Graph 0x{{[0-9a-f]+}}:
  // CHECK-NEXT: sequential {
  // CHECK-NEXT: enter data {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 0/0: mapped (range: [[A]], offset: 0, size: 256, in (perimeter))
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 1/0: mapped (range: [[A]], offset: 0, size: 256, in (internal), out (internal))
  // CHECK-NEXT: 2/1: mapped (range: [[B]], offset: 0, size: 128, in (perimeter), out (perimeter))
  // CHECK-NEXT: 3/2: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: 1: copy-in (arg: 1)
  // CHECK-NEXT: 2: launch
  // CHECK-NEXT: 3: copy-out (arg: 0)
  // CHECK-NEXT: 4: copy-out (arg: 1)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: update {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 4/0: mapped (range: [[A]], offset: 0, size: 32, out (internal), always)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: exit data {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 5/0: mapped (range: [[A]], offset: 0, size: 256, out (perimeter))
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: exit data {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 6/0: mapped (range: [[B]], offset: 0, size: 128, out (internal), owns-borrowed-out)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  //
  // CHECK: A[0] = 3, B[0] = 6
  printf("A[0] = %d, B[0] = %d\n", A[0], B[0]);
  return 0;
}
