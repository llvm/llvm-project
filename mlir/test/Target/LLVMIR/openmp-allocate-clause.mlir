// RUN: split-file %s %t
// RUN: mlir-translate -mlir-to-llvmir -split-input-file %t/valid.mlir | FileCheck %s
// RUN: mlir-translate -mlir-to-llvmir %t/i386.mlir | FileCheck %s --check-prefix=I386
// RUN: mlir-translate -mlir-to-llvmir %t/i386-aligned.mlir | FileCheck %s --check-prefix=I386-ALIGNED
// RUN: mlir-translate -mlir-to-llvmir %t/natural-alignment.mlir | FileCheck %s --check-prefix=NATURAL
// RUN: not mlir-translate -mlir-to-llvmir %t/i386-overflow.mlir 2>&1 | FileCheck %s --check-prefix=I386-OVERFLOW
// RUN: not mlir-translate -mlir-to-llvmir %t/i386-alignment-overflow.mlir 2>&1 | FileCheck %s --check-prefix=I386-ALIGNMENT-OVERFLOW
// RUN: not mlir-translate -mlir-to-llvmir %t/device.mlir 2>&1 | FileCheck %s --check-prefix=DEVICE
// RUN: not mlir-translate -mlir-to-llvmir %t/declare-target-device.mlir 2>&1 | FileCheck %s --check-prefix=DECLARE-TARGET-DEVICE

//--- valid.mlir

omp.private {type = firstprivate} @x.firstprivate : i32 copy {
^bb0(%original: !llvm.ptr, %private: !llvm.ptr):
  %value = llvm.load %original : !llvm.ptr -> i32
  llvm.store %value, %private : i32, !llvm.ptr
  omp.yield(%private : !llvm.ptr)
}

omp.private {type = private} @y.private : i32

llvm.func @allocator_unaligned(%x: !llvm.ptr) {
  %null = llvm.mlir.constant(0 : i64) : i64
  omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_private_indices([0])
      private(@y.private %x -> %x.private : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @allocator_unaligned..omp_par
// CHECK: %[[UNALIGNED:.*]] = call ptr @__kmpc_alloc({{.*}}, i64 4, ptr null)
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[UNALIGNED]], ptr null)

llvm.func @allocator_equivalent_storage(%storage: !llvm.ptr) {
  %null = llvm.mlir.constant(0 : i64) : i64
  omp.parallel allocate(%null : i64 -> %storage : !llvm.ptr,
                        %null : i64 -> %storage : !llvm.ptr) allocate_private_indices([0, 1])
      private(@x.firstprivate %storage -> %x.private,
              @y.private %storage -> %y.private : !llvm.ptr, !llvm.ptr) {
    %one = llvm.mlir.constant(1 : i32) : i32
    %two = llvm.mlir.constant(2 : i32) : i32
    llvm.store %one, %x.private : i32, !llvm.ptr
    llvm.store %two, %y.private : i32, !llvm.ptr
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @allocator_equivalent_storage..omp_par
// CHECK-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// CHECK: %[[EQUIVALENT_X:.*]] = call ptr @__kmpc_alloc({{.*}}, i64 4, ptr null)
// CHECK-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// CHECK: %[[EQUIVALENT_Y:.*]] = call ptr @__kmpc_alloc({{.*}}, i64 4, ptr null)
// CHECK-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// CHECK: store i32 1, ptr %[[EQUIVALENT_X]], align 4
// CHECK: store i32 2, ptr %[[EQUIVALENT_Y]], align 4
// CHECK-NOT: call void @__kmpc_free
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[EQUIVALENT_Y]], ptr null)
// CHECK-NOT: call void @__kmpc_free
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[EQUIVALENT_X]], ptr null)
// CHECK-NOT: call void @__kmpc_free

llvm.func @allocator_dynamic(%x: !llvm.ptr, %y: !llvm.ptr, %allocator: i64) {
  omp.parallel allocate(%allocator : i64 -> %x : !llvm.ptr) allocate_alignments([64]) allocate_private_indices([0])
      private(@x.firstprivate %x -> %x.private,
              @y.private %y -> %y.private : !llvm.ptr, !llvm.ptr) {
    %x.value = llvm.load %x.private : !llvm.ptr -> i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %next = llvm.add %x.value, %one : i32
    llvm.store %next, %x.private : i32, !llvm.ptr
    llvm.store %one, %y.private : i32, !llvm.ptr
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define void @allocator_dynamic(
// CHECK-COUNT-1: %[[ALLOCATOR:.*]] = inttoptr i64 %{{.*}} to ptr
// CHECK: store ptr %[[ALLOCATOR]], ptr
// CHECK: call void (ptr, i32, ptr, ...) @__kmpc_fork_call
// CHECK-LABEL: define internal void @allocator_dynamic..omp_par
// CHECK: %[[CAPTURED_ALLOCATOR:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK: %[[ALLOC:.*]] = call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 64, i64 4, ptr %[[CAPTURED_ALLOCATOR]])
// CHECK: %[[Y_ALLOCA:.*]] = alloca i32, align 4
// CHECK: %[[ORIGINAL:.*]] = load i32, ptr %{{.*}}, align 4
// CHECK: store i32 %[[ORIGINAL]], ptr %[[ALLOC]], align 4
// CHECK: %[[PRIVATE:.*]] = load i32, ptr %[[ALLOC]], align 4
// CHECK: store i32 %{{.*}}, ptr %[[ALLOC]], align 4
// CHECK: store i32 1, ptr %[[Y_ALLOCA]], align 4
// CHECK: .fini:
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[ALLOC]], ptr %[[CAPTURED_ALLOCATOR]])

// -----

llvm.func @private_dealloc(!llvm.ptr)

omp.private {type = firstprivate} @x.private : i32 copy {
^bb0(%original: !llvm.ptr, %private: !llvm.ptr):
  %value = llvm.load %original : !llvm.ptr -> i32
  llvm.store %value, %private : i32, !llvm.ptr
  omp.yield(%private : !llvm.ptr)
} dealloc {
^bb0(%private: !llvm.ptr):
  llvm.call @private_dealloc(%private) : (!llvm.ptr) -> ()
  omp.yield
}
omp.private {type = private} @y.private : i32

llvm.func @allocator_reverse_free(%x: !llvm.ptr, %y: !llvm.ptr,
                                  %allocator.x: i64, %allocator.y: i64) {
  omp.parallel allocate(%allocator.y : i64 -> %y : !llvm.ptr,
                        %allocator.x : i64 -> %x : !llvm.ptr) allocate_alignments([128, 64]) allocate_private_indices([1, 0])
      private(@x.private %x -> %x.private,
              @y.private %y -> %y.private : !llvm.ptr, !llvm.ptr) {
    %one = llvm.mlir.constant(1 : i32) : i32
    llvm.store %one, %x.private : i32, !llvm.ptr
    llvm.store %one, %y.private : i32, !llvm.ptr
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define void @allocator_reverse_free(
// CHECK: %[[ALLOCATOR_Y:.*]] = inttoptr i64 %{{.*}} to ptr
// CHECK: %[[ALLOCATOR_X:.*]] = inttoptr i64 %{{.*}} to ptr
// CHECK-LABEL: define internal void @allocator_reverse_free..omp_par
// CHECK: %[[CAPTURED_X:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK: %[[CAPTURED_Y:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// CHECK: %[[X_ALLOC:.*]] = call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 64, i64 4, ptr %[[CAPTURED_X]])
// CHECK-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// CHECK: %[[Y_ALLOC:.*]] = call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 128, i64 4, ptr %[[CAPTURED_Y]])
// CHECK-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// CHECK: store i32 1, ptr %[[X_ALLOC]], align 4
// CHECK: store i32 1, ptr %[[Y_ALLOC]], align 4
// CHECK-NOT: call void @__kmpc_free
// CHECK: call void @private_dealloc(ptr %[[X_ALLOC]])
// CHECK-NOT: call void @__kmpc_free
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[Y_ALLOC]], ptr %[[CAPTURED_Y]])
// CHECK-NOT: call void @__kmpc_free
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[X_ALLOC]], ptr %[[CAPTURED_X]])
// CHECK-NOT: call void @__kmpc_free

// -----

omp.private {type = private} @x.private : i32

llvm.func @allocator_cancel(%x: !llvm.ptr) {
  %null = llvm.mlir.constant(0 : i64) : i64
  omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_alignments([64]) allocate_private_indices([0])
      private(@x.private %x -> %x.private : !llvm.ptr) {
    omp.cancel cancellation_construct_type(parallel)
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @allocator_cancel..omp_par
// CHECK: %[[ALLOC:.*]] = call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 64, i64 4, ptr null)
// CHECK: {{.*}}.cncl:
// CHECK: br label %[[FINI:.*]]
// CHECK: .fini:
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[ALLOC]], ptr null)
// CHECK: omp.par.pre_finalize:
// CHECK: br label %[[FINI]]
// CHECK-NOT: call void @__kmpc_free

// -----

omp.private {type = private} @x.private : i32

llvm.func @allocator_cancellation_point(%x: !llvm.ptr) {
  %null = llvm.mlir.constant(0 : i64) : i64
  omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_alignments([128]) allocate_private_indices([0])
      private(@x.private %x -> %x.private : !llvm.ptr) {
    omp.cancellation_point cancellation_construct_type(parallel)
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @allocator_cancellation_point..omp_par
// CHECK: %[[ALLOC:.*]] = call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 128, i64 4, ptr null)
// CHECK: {{.*}}.cncl:
// CHECK: br label %[[FINI:.*]]
// CHECK: .fini:
// CHECK: call void @__kmpc_free({{.*}}, ptr %[[ALLOC]], ptr null)
// CHECK: omp.par.pre_finalize:
// CHECK: br label %[[FINI]]
// CHECK-NOT: call void @__kmpc_free

//--- i386.mlir

module attributes {
  dlti.dl_spec = #dlti.dl_spec<f80 = dense<32> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr = dense<32> : vector<4xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">,
  llvm.target_triple = "i386-unknown-linux-gnu"
} {
  omp.private {type = private} @x.private : i32

  llvm.func @allocator_i386(%x: !llvm.ptr) {
    %null = llvm.mlir.constant(0 : i64) : i64
    omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_private_indices([0])
        private(@x.private %x -> %x.private : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// I386: target datalayout = "{{.*}}-p0:32:32:32:32-{{.*}}"
// I386-LABEL: define internal void @allocator_i386..omp_par
// I386: %[[ALLOC:.*]] = call ptr @__kmpc_alloc(i32 %{{.*}}, i32 4, ptr null)
// I386: call void @__kmpc_free(i32 %{{.*}}, ptr %[[ALLOC]], ptr null)
// I386: ret void
// I386-LABEL: declare noalias ptr @__kmpc_alloc(i32, i32, ptr)

//--- i386-aligned.mlir

module attributes {
  dlti.dl_spec = #dlti.dl_spec<f80 = dense<32> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr = dense<32> : vector<4xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">,
  llvm.target_triple = "i386-unknown-linux-gnu"
} {
  omp.private {type = private} @x.private : i32

  llvm.func @allocator_i386_aligned(%x: !llvm.ptr) {
    %null = llvm.mlir.constant(0 : i64) : i64
    omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_alignments([64]) allocate_private_indices([0])
        private(@x.private %x -> %x.private : !llvm.ptr) {
      %one = llvm.mlir.constant(1 : i32) : i32
      llvm.store %one, %x.private : i32, !llvm.ptr
      omp.terminator
    }
    llvm.return
  }
}

// I386-ALIGNED: target datalayout = "{{.*}}-p0:32:32:32:32-{{.*}}"
// I386-ALIGNED-LABEL: define internal void @allocator_i386_aligned..omp_par
// I386-ALIGNED: %[[ALLOC:.*]] = call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i32 64, i32 4, ptr null)
// I386-ALIGNED: store i32 1, ptr %[[ALLOC]], align 4
// I386-ALIGNED: call void @__kmpc_free(i32 %{{.*}}, ptr %[[ALLOC]], ptr null)
// I386-ALIGNED: ret void
// I386-ALIGNED-LABEL: declare noalias ptr @__kmpc_aligned_alloc(i32, i32, i32, ptr)

//--- natural-alignment.mlir

module attributes {
  dlti.dl_spec = #dlti.dl_spec<f80 = dense<128> : vector<2xi64>, i128 = dense<128> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">,
  llvm.target_triple = "x86_64-unknown-linux-gnu"
} {
  omp.private {type = private} @i64.private : i64

  llvm.func @allocator_below_natural_alignment(%x: !llvm.ptr) {
    %null = llvm.mlir.constant(0 : i64) : i64
    omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_alignments([2]) allocate_private_indices([0])
        private(@i64.private %x -> %x.private : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }

  llvm.func @allocator_above_natural_alignment(%x: !llvm.ptr) {
    %null = llvm.mlir.constant(0 : i64) : i64
    omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_alignments([32]) allocate_private_indices([0])
        private(@i64.private %x -> %x.private : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// NATURAL-LABEL: define internal void @allocator_below_natural_alignment..omp_par
// NATURAL: call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 8, i64 8, ptr null)
// NATURAL-LABEL: define internal void @allocator_above_natural_alignment..omp_par
// NATURAL: call ptr @__kmpc_aligned_alloc(i32 %{{.*}}, i64 32, i64 8, ptr null)

//--- i386-overflow.mlir

module attributes {
  dlti.dl_spec = #dlti.dl_spec<f80 = dense<32> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr = dense<32> : vector<4xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">,
  llvm.target_triple = "i386-unknown-linux-gnu"
} {
  omp.private {type = private} @x.private : !llvm.array<4294967296 x i8>

  llvm.func @allocator_i386_overflow(%x: !llvm.ptr) {
    %null = llvm.mlir.constant(0 : i64) : i64
    omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_private_indices([0])
        private(@x.private %x -> %x.private : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// I386-OVERFLOW-NOT: __kmpc_alloc
// I386-OVERFLOW: OpenMP allocation size cannot be represented by the target size type
// I386-OVERFLOW-NOT: __kmpc_alloc
// I386-OVERFLOW: LLVM Translation failed for operation: omp.parallel
// I386-OVERFLOW-NOT: __kmpc_alloc

//--- i386-alignment-overflow.mlir

module attributes {
  dlti.dl_spec = #dlti.dl_spec<f80 = dense<32> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr = dense<32> : vector<4xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">,
  llvm.target_triple = "i386-unknown-linux-gnu"
} {
  omp.private {type = private} @x.private : i32

  llvm.func @allocator_i386_alignment_overflow(%x: !llvm.ptr) {
    %null = llvm.mlir.constant(0 : i64) : i64
    omp.parallel allocate(%null : i64 -> %x : !llvm.ptr) allocate_alignments([4294967296]) allocate_private_indices([0])
        private(@x.private %x -> %x.private : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// I386-ALIGNMENT-OVERFLOW-NOT: __kmpc_aligned_alloc
// I386-ALIGNMENT-OVERFLOW: OpenMP allocation alignment cannot be represented by the target size type
// I386-ALIGNMENT-OVERFLOW-NOT: __kmpc_aligned_alloc
// I386-ALIGNMENT-OVERFLOW: LLVM Translation failed for operation: omp.parallel
// I386-ALIGNMENT-OVERFLOW-NOT: __kmpc_aligned_alloc

//--- device.mlir

omp.private {type = private} @device.private : i32

llvm.func @allocator_device() {
  omp.target kernel_type(generic) {
    %allocator = llvm.mlir.constant(0 : i64) : i64
    %x = llvm.alloca %allocator x i32 : (i64) -> !llvm.ptr
    omp.parallel allocate(%allocator : i64 -> %x : !llvm.ptr) allocate_alignments([64]) allocate_private_indices([0])
        private(@device.private %x -> %private : !llvm.ptr) {
      omp.terminator
    }
    omp.terminator
  }
  llvm.return
}

// DEVICE: allocate clause in an OpenMP device context is not supported
// DEVICE: LLVM Translation failed for operation: omp.parallel

//--- declare-target-device.mlir

module attributes {omp.is_target_device = true} {
  omp.private {type = private} @device.private : i32

  llvm.func @parallel_allocator_declare_target()
      attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
    %one = llvm.mlir.constant(1 : i64) : i64
    %allocator = llvm.mlir.constant(0 : i64) : i64
    %x = llvm.alloca %one x i32 : (i64) -> !llvm.ptr
    omp.parallel allocate(%allocator : i64 -> %x : !llvm.ptr) allocate_private_indices([0])
        private(@device.private %x -> %private : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// DECLARE-TARGET-DEVICE-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// DECLARE-TARGET-DEVICE-NOT: call void @__kmpc_free
// DECLARE-TARGET-DEVICE: allocate clause in an OpenMP device context is not supported
// DECLARE-TARGET-DEVICE: LLVM Translation failed for operation: omp.parallel
// DECLARE-TARGET-DEVICE-NOT: call ptr @__kmpc_{{(aligned_)?}}alloc
// DECLARE-TARGET-DEVICE-NOT: call void @__kmpc_free
