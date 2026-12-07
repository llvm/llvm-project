// RUN: %libomptarget-compile-generic -fopenmp-version=60 && \
// RUN: env LIBOMPTARGET_TASKGRAPH_TRACE=1 \
// RUN:   %libomptarget-run-generic 2>&1 | %fcheck-generic

// REQUIRES: omp_taskgraph_experimental

// The data plan of a graph whose target regions take firstprivate aggregates,
// as dumped when the graph is finalized.  Each aggregate has a place in the
// graph's staging buffer, which the leaf's private-init operation sends to the
// device before the launch.  The one marked 'saved' was captured when the
// graph was recorded; the other is read from the host again at each replay.

#include <stdio.h>

struct Coeffs {
  int Scale;
  int Offset;
  int Pad[6];
};

int main(void) {
  int A[16];
  struct Coeffs Plain = {2, 1, {0}};
  struct Coeffs Kept = {3, 5, {0}};

  for (int I = 0; I < 16; ++I)
    A[I] = I;

  for (int It = 0; It < 3; ++It) {
#pragma omp taskgraph
    {
#pragma omp target firstprivate(Plain) map(tofrom : A)
      A[1] = A[1] * Plain.Scale + Plain.Offset;
#pragma omp target firstprivate(saved : Kept) map(tofrom : A)
      A[2] = A[2] * Kept.Scale + Kept.Offset;
    }
  }

  // CHECK-LABEL: Target graph plan:
  // CHECK: Ranges:
  // CHECK-NEXT: Id: 0, Host addr: 0x{{[0-9a-f]+}}, Size: 64{{$}}
  // CHECK: Firstprivate staging buffer size: 64{{$}}
  // CHECK: Graph 0x{{[0-9a-f]+}}:
  // CHECK-NEXT: sequential {
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 0/0: mapped (range: 0, offset: 0, size: 64, in (perimeter), out (perimeter))
  // CHECK-NEXT: 1/1: firstprivate (base-offset: 0, size: 32, staging-offset: 0)
  // CHECK-NEXT: 2/2: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: 1: private-init (arg: 1)
  // CHECK-NEXT: 2: launch
  // CHECK-NEXT: 3: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: target {
  // CHECK-NEXT: args {
  // CHECK-NEXT: 3/0: mapped (range: 0, offset: 0, size: 64, in (perimeter), out (perimeter))
  // CHECK-NEXT: 4/1: firstprivate (base-offset: 0, size: 32, staging-offset: 32, saved)
  // CHECK-NEXT: 5/2: literal (0)
  // CHECK-NEXT: }
  // CHECK-NEXT: ops {
  // CHECK-NEXT: 0: copy-in (arg: 0)
  // CHECK-NEXT: 1: private-init (arg: 1)
  // CHECK-NEXT: 2: launch
  // CHECK-NEXT: 3: copy-out (arg: 0)
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  //
  // CHECK: A[1] = 15, A[2] = 119
  printf("A[1] = %d, A[2] = %d\n", A[1], A[2]);
  return 0;
}
