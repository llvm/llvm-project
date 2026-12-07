// clang-format off
// RUN: %clangXX %flags %openmp_flags -fopenmp-version=60 %s -o %t && env KMP_TASKGRAPH_TRACE=1 %libomp-run 2>&1 | FileCheck %s

// REQUIRES: omp_taskgraph_experimental

// Two knots, each with no series-parallel decomposition, with a task before,
// between and after them:
//
//             head
//            /    \
//          A1      B1
//          | \     |
//          |   \   |
//          C1    D1
//            \  /
//            mid
//            /  \
//          A2    B2
//          | \   |
//          |   \ |
//          C2    D2
//            \  /
//            tail
//
// Each knot is carved into an irreducible region of its own, and the tasks
// around them stay in the sequence that the knots are then part of.
// The children of an irreducible region are printed with their position in it,
// after the positions of the children they depend on and before those of the
// children that depend on them: here B, D, C and A, with D depending on both A
// and B, and C on A.

int main()
{
  int h, a1, b1, c1, d1, m, a2, b2, c2, d2;
  #pragma omp parallel
  {
    #pragma omp single
    {
      for (int i = 0; i < 2; i++)
      {
        #pragma omp taskgraph
        {
          // head
          #pragma omp task depend(out: h)
          { }
          // A1, B1, C1, D1
          #pragma omp task depend(in: h) depend(out: a1)
          { }
          #pragma omp task depend(in: h) depend(out: b1)
          { }
          #pragma omp task depend(in: a1) depend(out: c1)
          { }
          #pragma omp task depend(in: a1, b1) depend(out: d1)
          { }
          // mid
          #pragma omp task depend(in: c1, d1) depend(out: m)
          { }
          // A2, B2, C2, D2
          #pragma omp task depend(in: m) depend(out: a2)
          { }
          #pragma omp task depend(in: m) depend(out: b2)
          { }
          #pragma omp task depend(in: a2) depend(out: c2)
          { }
          #pragma omp task depend(in: a2, b2) depend(out: d2)
          { }
          // tail
          #pragma omp task depend(in: c2, d2)
          { }
        }
      }
    }
  }
  return 0;
}

// CHECK:      Processed taskgraph 0x[[#%x,GRAPHPTR:]] (graph_id 0):
// CHECK-NEXT: sequential {
// CHECK-NEXT:   node: 0x{{[[:xdigit:]]+}}
// CHECK-NEXT:   irreducible {
// CHECK-NEXT: {{^ +}}[0] node: 0x{{[[:xdigit:]]+}} -> 1{{$}}
// CHECK-NEXT: {{^ +}}0, 3 -> [1] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}3 -> [2] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}[3] node: 0x{{[[:xdigit:]]+}} -> 2, 1{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   node: 0x{{[[:xdigit:]]+}}
// CHECK-NEXT:   irreducible {
// CHECK-NEXT: {{^ +}}[0] node: 0x{{[[:xdigit:]]+}} -> 1{{$}}
// CHECK-NEXT: {{^ +}}0, 3 -> [1] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}3 -> [2] node: 0x{{[[:xdigit:]]+}}{{$}}
// CHECK-NEXT: {{^ +}}[3] node: 0x{{[[:xdigit:]]+}} -> 2, 1{{$}}
// CHECK-NEXT:   }
// CHECK-NEXT:   node: 0x{{[[:xdigit:]]+}}
// CHECK-NEXT: }
// CHECK-NEXT: Replay taskgraph 0x[[#GRAPHPTR]] from task 0x{{[[:xdigit:]]+}}
