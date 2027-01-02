! Test the MLIR pass pipeline

! RUN: bbc --mlir-pass-statistics --mlir-pass-statistics-display=pipeline %s 2>&1 | FileCheck %s

! REQUIRES: asserts

end program

! CHECK: Pass statistics report

! CHECK: Fortran::lower::VerifierPass
! CHECK-NEXT: CSE
! Ideally, we need an output with only the pass names, but
! there is currently no way to get that, so in order to
! guarantee that the passes are in the expected order
! (i.e. use -NEXT) we have to check the statistics output as well.
! CHECK-NEXT:   (S) 0 num-cse'd - Number of operations CSE'd
! CHECK-NEXT:   (S) 0 num-dce'd - Number of operations DCE'd

! CHECK-NEXT: Pipeline Collection : ['fir.global', 'func.func', 'omp.declare_mapper', 'omp.declare_reduction', 'omp.private']
! CHECK-NEXT: 'fir.global' Pipeline
! CHECK-NEXT:   CharacterConversion
! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT:   CharacterConversion
! CHECK-NEXT: 'omp.declare_mapper' Pipeline
! CHECK-NEXT:   CharacterConversion
! CHECK-NEXT: 'omp.declare_reduction' Pipeline
! CHECK-NEXT:   CharacterConversion
! CHECK-NEXT: 'omp.private' Pipeline
! CHECK-NEXT:   CharacterConversion

! CHECK-NEXT: Canonicalizer
! CHECK-NEXT: SimplifyRegionLite
! CHECK-NEXT: SimplifyIntrinsics
! CHECK-NEXT: AlgebraicSimplification
! CHECK-NEXT: CSE
! CHECK-NEXT:   (S) 0 num-cse'd - Number of operations CSE'd
! CHECK-NEXT:   (S) 0 num-dce'd - Number of operations DCE'd

! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT:   CudaHeapAllocPromotion
! CHECK-NEXT:   AllocationPlacement
! CHECK-NEXT:   AttachDeclareScope

! CHECK-NEXT: Inliner
! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT:   SimplifyContiguousArrayCoor
! CHECK-NEXT: SimplifyRegionLite
! CHECK-NEXT: CSE
! CHECK-NEXT:   (S) 0 num-cse'd - Number of operations CSE'd
! CHECK-NEXT:   (S) 0 num-dce'd - Number of operations DCE'd

! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT:   LoopInvariantCodeMotion
! CHECK-NEXT:   LoopIdiomRecognize

! CHECK-NEXT: PolymorphicOpConversion
! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT: SelectOpsConversion
! CHECK-NEXT: AssumedRankOpConversion
! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT:   OptimizeArrayRepacking
! CHECK-NEXT: LowerRepackArraysPass
! CHECK-NEXT: SimplifyFIROperations

! CHECK-NEXT: Pipeline Collection : ['fir.global', 'func.func', 'omp.declare_mapper', 'omp.declare_reduction', 'omp.private']
! CHECK-NEXT: 'fir.global' Pipeline
! CHECK-NEXT:   StackReclaim
! CHECK-NEXT:   CFGConversion
! CHECK-NEXT: 'func.func' Pipeline
! CHECK-NEXT:   StackReclaim
! CHECK-NEXT:   CFGConversion
! CHECK-NEXT: 'omp.declare_mapper' Pipeline
! CHECK-NEXT:   StackReclaim
! CHECK-NEXT:   CFGConversion
! CHECK-NEXT: 'omp.declare_reduction' Pipeline
! CHECK-NEXT:   StackReclaim
! CHECK-NEXT:   CFGConversion
! CHECK-NEXT: 'omp.private' Pipeline
! CHECK-NEXT:   StackReclaim
! CHECK-NEXT:   CFGConversion

! CHECK-NEXT: SCFToControlFlow
! CHECK-NEXT: Canonicalizer
! CHECK-NEXT: SimplifyRegionLite
! CHECK-NEXT: ConvertComplexPow
! CHECK-NEXT: CSE
! CHECK-NEXT:   (S) 0 num-cse'd - Number of operations CSE'd
! CHECK-NEXT:   (S) 0 num-dce'd - Number of operations DCE'd
! CHECK-NOT: LLVMIRLoweringPass
