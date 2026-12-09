//===-- CUFOps.td - CUF operation definitions --------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of the CUF dialect operations
///
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_DIALECT_CUF_CUF_OPS
#define FORTRAN_DIALECT_CUF_CUF_OPS

include "flang/Optimizer/Dialect/CUDAKernelOpInterface.td"
include "flang/Optimizer/Dialect/CUF/CUFDialect.td"
include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.td"
include "flang/Optimizer/Dialect/FIRAttr.td"
include "flang/Optimizer/Dialect/FIROperationMoveOpInterface.td"
include "flang/Optimizer/Dialect/FIRTypes.td"
include "flang/Optimizer/Dialect/FortranVariableInterface.td"
include "mlir/Dialect/GPU/IR/GPUBase.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/SymbolInterfaces.td"

// The state of the CUDA device context, read by cuf.device_is_active. No
// operation writes it: the context is torn down by a user call such as
// cudaDeviceReset, which is an ordinary call with unknown effects.
def CUFDeviceContextResource : Resource<"::cuf::DeviceContextResource">;

class cuf_Op<string mnemonic, list<Trait> traits>
    : Op<CUFDialect, mnemonic, traits>;

def cuf_AllocOp : cuf_Op<"alloc", [AttrSizedOperandSegments]> {
  let summary = "Allocate an object on device";

  let description = [{
    This is a drop in replacement for fir.alloca and fir.allocmem for device
    object. Any device, managed or unified object declared in an host
    subprogram needs to be allocated in the device memory through runtime calls.
    The cuf.alloc is an abstraction to the runtime calls and works together
    with cuf.free.
  }];

  let arguments = (ins
    TypeAttr:$in_type,
    OptionalAttr<StrAttr>:$uniq_name,
    OptionalAttr<StrAttr>:$bindc_name,
    Variadic<AnyIntegerType>:$typeparams,
    Variadic<AnyIntegerType>:$shape,
    cuf_DataAttributeAttr:$data_attr
  );

  // Value-scoped Allocate on the returned reference
  let results =
      (outs Res<fir_ReferenceType, "", [MemAlloc<DefaultResource>]>:$ptr);

  let assemblyFormat = [{
    $in_type (`(` $typeparams^ `:` type($typeparams) `)`)?
        (`,` $shape^ `:` type($shape) )?
        (`uniq_name` `(` $uniq_name^ `)`)?
        (`bindc_name` `(` $bindc_name^ `)`)?
        `data_attr` `(` enum($data_attr) `)`
        attr-dict `->` qualified(type($ptr))
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$inType, "llvm::StringRef":$uniqName,
      "llvm::StringRef":$bindcName,
      "cuf::DataAttributeAttr":$cudaAttr,
      CArg<"mlir::ValueRange", "{}">:$typeparams,
      CArg<"mlir::ValueRange", "{}">:$shape,
      CArg<"llvm::ArrayRef<mlir::NamedAttribute>", "{}">:$attributes)>];

  let hasVerifier = 1;
}

def cuf_FreeOp : cuf_Op<"free", []> {
  let summary = "Free a device allocated object";

  let description = [{
    The cuf.free operation frees the memory allocated by cuf.alloc.
    This is used for non-allocatable device, managed and unified device
    variables declare in host subprogram.
  }];

  let arguments = (ins
    Arg<AnyReferenceLike, "", [MemFree]>:$devptr,
    cuf_DataAttributeAttr:$data_attr
  );

  let assemblyFormat = "$devptr `:` qualified(type($devptr)) "
                       "`data_attr` `(` enum($data_attr) `)` attr-dict";

  let hasVerifier = 1;
}

def cuf_AllocateOp : cuf_Op<"allocate", [AttrSizedOperandSegments,
    MemoryEffects<[MemAlloc<DefaultResource>]>]> {
  let summary = "Perform the device allocation of data of an allocatable";

  let description = [{
    The cuf.allocate operation performs the allocation on the device
    of the data of an allocatable. The descriptor passed to the operation
    is initialized before with the standard flang runtime calls.
  }];

  let arguments = (ins Arg<fir_ReferenceType, "", [MemRead, MemWrite]>:$box,
      Arg<Optional<AnyRefOrBoxType>, "", [MemWrite]>:$errmsg,
      Optional<fir_ReferenceType>:$stream,
      Arg<Optional<AnyRefOrBoxType>, "", [MemWrite]>:$pinned,
      Arg<Optional<AnyRefOrBoxType>, "", [MemRead]>:$source,
      OptionalAttr<cuf_DataAttributeAttr>:$data_attr, UnitAttr:$hasStat,
      UnitAttr:$hasDoubleDescriptor, UnitAttr:$pointer,
      UnitAttr:$device_source);

  let results = (outs AnyIntegerType:$stat);

  let assemblyFormat = [{
    $box `:` qualified(type($box))
    ( `source` `(` $source^ `:` qualified(type($source) )`)` )?
    ( `errmsg` `(` $errmsg^ `:` type($errmsg) `)` )?
    ( `stream` `(` $stream^ `:` type($stream) `)` )?
    ( `pinned` `(` $pinned^ `:` type($pinned) `)` )?
    (`data_attr` `(` enum($data_attr)^ `)`)?
    (`hasStat` $hasStat^)?
    (`hasDoubleDescriptor` $hasDoubleDescriptor^)?
    (`pointer` $pointer^)?
    (`device_source` $device_source^)?
    attr-dict `->` type($stat)
  }];

  let hasVerifier = 1;
}

def cuf_DeallocateOp : cuf_Op<"deallocate",
    [MemoryEffects<[MemFree<DefaultResource>]>]> {
  let summary = "Perform the device deallocation of data of an allocatable";

  let description = [{
    The cuf.deallocate operation performs the deallocation on the device
    of the data of an allocatable.
  }];

  let arguments = (ins Arg<fir_ReferenceType, "", [MemRead, MemWrite]>:$box,
      Arg<Optional<AnyRefOrBoxType>, "", [MemWrite]>:$errmsg,
      cuf_DataAttributeAttr:$data_attr, UnitAttr:$hasStat,
      UnitAttr:$hasDoubleDescriptor, UnitAttr:$pointer);

  let results = (outs AnyIntegerType:$stat);

  let assemblyFormat = [{
    $box `:` qualified(type($box))
    ( `errmsg` `(` $errmsg^ `:` type($errmsg) `)` )?
    `data_attr` `(` enum($data_attr) `)`
    (`hasStat` $hasStat^)?
    (`hasDoubleDescriptor` $hasDoubleDescriptor^)?
    (`pointer` $pointer^)?
    attr-dict `->` type($stat)
  }];

  let hasVerifier = 1;
}

def cuf_SyncDescriptorOp : cuf_Op<"sync_descriptor", []> {
  let summary =
      "Synchronize the host and device descriptor of a Fortran pointer";

  let arguments = (ins SymbolRefAttr:$globalName);

  let assemblyFormat = [{
    $globalName attr-dict
  }];
}

def cuf_DataTransferOp : cuf_Op<"data_transfer", [
  DeclareOpInterfaceMethods<fir_FortranObjectStoreOpInterface>
]> {
  let summary = "Represent a data transfer between host and device memory";

  let description = [{
    CUDA Fortran allows data transfer to be done via intrinsic assignment
    between a host and a device variable. This operation is used to materialized
    the data transfer between the lhs and rhs memory references.
    The kind of transfer is specified in the attribute. 

    ```
      adev = a ! transfer host to device
      a = adev ! transfer device to host
      bdev = adev ! transfer device to device
    ```
    
    When the data transfer is done on data hold by descriptors, the LHS data
    hold by the descriptor are updated. When required, the LHS decriptor is also
    updated.
  }];

  let arguments = (ins Arg<AnyType, "", [MemRead]>:$src,
      Arg<AnyRefOrBoxType, "", [MemWrite]>:$dst,
      Optional<AnyShapeOrShiftType>:$shape,
      cuf_DataTransferKindAttr:$transfer_kind,
      UnitAttr:$hasManagedOrUnifedSymbols);

  let assemblyFormat = [{
    $src `to` $dst (`,` $shape^ `:` type($shape) )?
    `transfer_kind` `(` enum($transfer_kind) `)`
    (`hasManagedOrUnifedSymbols` $hasManagedOrUnifedSymbols^)?
    attr-dict `:` type($src) `,` type($dst)
  }];

  let hasVerifier = 1;
}

def cuf_KernelLaunchOp : cuf_Op<"kernel_launch", [CallOpInterface,
    AttrSizedOperandSegments]> {
  let summary = "call CUDA kernel";

  let description = [{
    Launch a CUDA kernel from the host.

    ```
      // launch simple kernel with no arguments. bytes and stream value are
      // optional in the chevron notation.
      cuf.kernel_launch @kernel<<<%gx, %gy, %gz, %bx, %by, %bz>>>()
    ```
  }];

  let arguments = (ins SymbolRefAttr:$callee, I32:$grid_x, I32:$grid_y,
      I32:$grid_z, I32:$block_x, I32:$block_y, I32:$block_z,
      Optional<I32>:$bytes, Optional<fir_ReferenceType>:$stream,
      Variadic<AnyType>:$args, OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs);

  let assemblyFormat = [{
    $callee `<` `<` `<` $grid_x `,` $grid_y `,` $grid_z `,`$block_x `,`
        $block_y `,` $block_z
        ( `,` $bytes^ ( `,` $stream^ `:` type($stream) )? )? `>` `>` `>`
        `` `(` $args `)` ( `:` `(` type($args)^ `)` )?
        (`arg_attrs` `(` $arg_attrs^ `)`)?
        (`res_attrs` `(` $res_attrs^ `)`)? attr-dict
  }];

  let extraClassDeclaration = [{
    mlir::CallInterfaceCallable getCallableForCallee() {
      return getCalleeAttr();
    }

    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr(getCalleeAttrName(),
                       llvm::cast<mlir::SymbolRefAttr>(callee));
    }
    mlir::FunctionType getFunctionType();

    unsigned getNbNoArgOperand() {
      unsigned nbNoArgOperand = 5; // grids and blocks values are always present.
      if (getBytes()) ++nbNoArgOperand;
      if (getStream()) ++nbNoArgOperand;
      return nbNoArgOperand;
    }

    operand_range getArgOperands() {
      return {operand_begin() + getNbNoArgOperand(), operand_end()};
    }
    mlir::MutableOperandRange getArgOperandsMutable() {
      return mlir::MutableOperandRange(
          *this, getNbNoArgOperand(), getArgs().size() - 1);
    }
  }];

  let hasVerifier = 1;
}

def cuf_KernelOp
    : cuf_Op<"kernel", [AttrSizedOperandSegments, CUDAKernelOpInterface,
                        DeclareOpInterfaceMethods<LoopLikeOpInterface>,
                        DeclareOpInterfaceMethods<OperationMoveOpInterface>]> {

  let description = [{
    Represent the CUDA Fortran kernel directive. The operation is a loop like
    operation that represents the iteration range of the embedded loop nest.

    When grid or block variadic operands are empty, a `*` only syntax was used
    in the Fortran code.
    If the `*` is mixed with values for either grid or block, these are
    represented by a 0 constant value.
  }];

  let arguments = (ins Variadic<I32>:$grid, // empty means `*`
      Variadic<I32>:$block,                 // empty means `*`
      Optional<fir_ReferenceType>:$stream, Variadic<Index>:$lowerbound,
      Variadic<Index>:$upperbound, Variadic<Index>:$step,
      OptionalAttr<I64Attr>:$n, Variadic<AnyType>:$reduceOperands,
      OptionalAttr<ArrayAttr>:$reduceAttrs);

  let regions = (region AnyRegion:$region);

  let assemblyFormat = [{
    `<` `<` `<` custom<CUFKernelValues>($grid, type($grid)) `,` 
                custom<CUFKernelValues>($block, type($block))
        ( `,` `stream` `=` $stream^ `:` qualified(type($stream)))? `>` `>` `>`
        ( `reduce` `(` $reduceOperands^ `:` type($reduceOperands) `:` $reduceAttrs `)` )?
        custom<CUFKernelLoopControl>($region, $lowerbound, type($lowerbound),
            $upperbound, type($upperbound), $step, type($step))
        (`n` `(` $n^ `)`)?
        attr-dict
  }];

  let extraClassDeclaration = [{
    /// Get Number of variadic operands
    unsigned getNumOperands(unsigned idx) {
      auto segments = (*this)->getAttrOfType<mlir::DenseI32ArrayAttr>(
        getOperandSegmentSizeAttr());
      return static_cast<unsigned>(segments[idx]);
    }
    // Get Number of reduction operands
    unsigned getNumReduceOperands() {
      return getNumOperands(7);
    }
    /// Does the operation hold operands for reduction variables
    bool hasReduceOperands() {
      return getNumReduceOperands() > 0;
    }
  }];

  let hasVerifier = 1;
}

def cuf_RegisterModuleOp : cuf_Op<"register_module", []> {
  let summary = "Register a CUDA module";

  let arguments = (ins
    SymbolRefAttr:$name
  );

  let assemblyFormat = [{
    $name attr-dict `->` type($modulePtr)
  }];

  let results = (outs LLVM_AnyPointer:$modulePtr);
}

def cuf_RegisterKernelOp : cuf_Op<"register_kernel", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Register a CUDA kernel";

  let arguments = (ins
    SymbolRefAttr:$name,
    LLVM_AnyPointer:$modulePtr
  );

  let assemblyFormat = [{
    $name `(` $modulePtr `:` type($modulePtr) `)`attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    mlir::StringAttr getKernelName();
    mlir::StringAttr getKernelModuleName();
  }];
}

def cuf_RegisterVariableStaticOp : cuf_Op<"register_variable_static", []> {
  let summary = "Register global variables in unified mode";

  let description = [{
    Emitted under -gpu=mem:unified for globals.
    Registers the global with the runtime as unified variable or device-resident
    if the `deviceResident` attribute is present.
  }];

  let arguments = (ins
    SymbolRefAttr:$global,
    StrAttr:$varName,
    I64Attr:$size,
    UnitAttr:$deviceResident
  );

  let assemblyFormat = [{
    $global `(` $varName `,` $size `)`
    (`deviceResident` $deviceResident^)? attr-dict
  }];
}

def cuf_DeviceAddressOp : cuf_Op<"device_address", []> {
  let summary = "Get the device address from a host symbol";

  let arguments = (ins SymbolRefAttr:$hostSymbol);

  let assemblyFormat = [{
    $hostSymbol attr-dict `->` type($addr)
  }];

  let results = (outs fir_ReferenceType:$addr);
}

def cuf_SharedMemoryOp
    : cuf_Op<"shared_memory", [AttrSizedOperandSegments, Pure]> {
  let summary = "Get the pointer to the kernel shared memory";

  let description = [{
    Return the pointer in the shared memory relative to the specified offset.
  }];

  let arguments = (ins TypeAttr:$in_type, OptionalAttr<StrAttr>:$uniq_name,
      OptionalAttr<StrAttr>:$bindc_name, Variadic<AnyIntegerType>:$typeparams,
      Variadic<AnyIntegerType>:$shape,
      // offset in bytes from the shared memory base address.
      Optional<AnyIntegerType>:$offset, OptionalAttr<I64Attr>:$alignment,
      UnitAttr:$isStatic);

  let results = (outs fir_ReferenceType:$ptr);

  let assemblyFormat = [{
      (`[` $offset^ `:` type($offset) `]`)? $in_type (`(` $typeparams^ `:` type($typeparams) `)`)?
        (`,` $shape^ `:` type($shape) )?  (`align` $alignment^ )?
        (`uniq_name` `(` $uniq_name^ `)`)?
        (`bindc_name` `(` $bindc_name^ `)`)?
        (`static` $isStatic^)?
        attr-dict `->` qualified(type($ptr))
  }];

  let builders = [OpBuilder<(ins "mlir::Type":$inType,
      "llvm::StringRef":$uniqName, "llvm::StringRef":$bindcName,
      CArg<"mlir::ValueRange", "{}">:$typeparams,
      CArg<"mlir::ValueRange", "{}">:$shape,
      CArg<"llvm::ArrayRef<mlir::NamedAttribute>", "{}">:$attributes)>];
}

def cuf_OnDeviceOp : cuf_Op<"on_device", [Pure]> {
  let summary = "Query whether execution is on the device";

  let description = [{
    CUDA Fortran `on_device()` intrinsic. Produces true when this operation
    is compiled into device code and false on the host. Folding is delayed so
    a host copy of an OpenACC routine can be cloned for the device before each
    copy is folded in its own context.
  }];

  let results = (outs I1:$res);

  let assemblyFormat = "attr-dict `:` type($res)";
}

def cuf_DeviceIsActiveOp : cuf_Op<"device_is_active",
    [MemoryEffects<[MemRead<CUFDeviceContextResource>]>]> {
  let summary = "Query whether the CUDA device context is still active";

  let description = [{
    Returns true if the CUDA device's primary context is alive. Used to
    guard host-side scope-exit deallocation against a user cudaDeviceReset().

    Converted to a `_FortranACUFDeviceIsActive` runtime call on the host and
    to `false` in device code, so host-only cleanup is DCE'd from GPU
    functions.
  }];

  let results = (outs I1:$res);

  let assemblyFormat = "attr-dict `:` type($res)";
}

def cuf_StreamCastOp : cuf_Op<"stream_cast", [NoMemoryEffect]> {
  let summary = "Adapt a stream value to a GPU async token";

  let description = [{
    Cast a stream object reference as a GPU async token. This is useful to be
    able to connect the stream representation of CUDA Fortran and the async
    mechanism of the GPU dialect.
    Later in the lowering this will become a no op.
  }];

  let arguments = (ins AnyTypeOf<[fir_ReferenceType, LLVM_AnyPointer]>:$stream);

  let results = (outs GPU_AsyncToken:$token);

  let assemblyFormat = [{
    $stream attr-dict `:` type($stream)
  }];

  let hasVerifier = 1;
}

def cuf_DeviceSynchronizeOp : cuf_Op<"device_synchronize", []> {
  let summary = "Synchronize the device";

  let description = [{
    Returns true if the CUDA device's primary context is alive. Used to
    guard host-side scope-exit deallocation against a user cudaDeviceReset().

    Converted to a `_FortranACUFDeviceIsActive` runtime call on the host and
    to `false` in device code, so host-only cleanup is DCE'd from GPU
    functions.
  }];

  let assemblyFormat = "attr-dict";
}

#endif // FORTRAN_DIALECT_CUF_CUF_OPS
