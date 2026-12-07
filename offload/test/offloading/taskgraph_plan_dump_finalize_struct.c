// RUN: %libomptarget-compile-generic -fopenmp-version=60 && \
// RUN: env LIBOMPTARGET_TASKGRAPH_TRACE=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic

// REQUIRES: omp_taskgraph_experimental

// The data plan of a graph mapping members of a struct, as dumped when the
// graph is finalized.  The members share the mapping of the struct's entry,
// which spans them, and copy on whichever change of its reference count the
// struct's entry owns: here the enter data's copy in and the exit data's copy
// out, with the target region between them owning neither.

#include <stdio.h>

struct S {
  int X[8];
  int Pad[8];
  int Y[8];
} S;

int main(void) {
  for (int It = 0; It < 3; ++It) {
#pragma omp taskgraph
    {
#pragma omp target enter data map(to : S.X, S.Y)
#pragma omp target map(tofrom : S.X, S.Y)
      {
        S.X[0] += 1;
        S.Y[0] += 2;
      }
#pragma omp target exit data map(from : S.X, S.Y)
    }
  }

  // CHECK-LABEL: Target graph plan:
  // CHECK: Ranges:
  // CHECK-NEXT: Id: 0, Host addr: 0x{{[0-9a-f]+}}, Size: 96{{$}}
  // CHECK: Graph 0x{{[0-9a-f]+}}:
  // CHECK-NEXT: sequential {
  // CHECK-NEXT: enter data {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 0/0: mapped (range: 0, offset: 0, size: 96)
  // CHECK-NEXT: 1/1: mapped (range: 0, offset: 0, size: 32, in (perimeter))
  // CHECK-NEXT: 2/2: mapped (range: 0, offset: 64, size: 32, in (perimeter))
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 1)
  // CHECK-NEXT: 1: copy-in (arg: 2)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 3/0: mapped (range: 0, offset: 0, size: 96)
  // CHECK-NEXT: 4/1: mapped (range: 0, offset: 0, size: 32, in (internal), out (internal))
  // CHECK-NEXT: 5/2: mapped (range: 0, offset: 64, size: 32, in (internal), out (internal))
  // CHECK-NEXT: 6/3: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 1)
  // CHECK-NEXT: 1: copy-in (arg: 2)
  // CHECK-NEXT: 2: launch
  // CHECK-NEXT: 3: copy-out (arg: 1)
  // CHECK-NEXT: 4: copy-out (arg: 2)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: exit data {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 7/0: mapped (range: 0, offset: 0, size: 96)
  // CHECK-NEXT: 8/1: mapped (range: 0, offset: 0, size: 32, out (perimeter))
  // CHECK-NEXT: 9/2: mapped (range: 0, offset: 64, size: 32, out (perimeter))
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-out (arg: 1)
  // CHECK-NEXT: 1: copy-out (arg: 2)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  //
  // CHECK: X[0] = 3, Y[0] = 6
  printf("X[0] = %d, Y[0] = %d\n", S.X[0], S.Y[0]);
  return 0;
}
