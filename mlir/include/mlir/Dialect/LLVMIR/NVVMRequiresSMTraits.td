//===-- NVVMRequiresSMTraits.td - NVVM Requires SM Traits --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines traits for the NVVM Dialect in MLIR
//
//===----------------------------------------------------------------------===//

#ifndef NVVM_REQUIRES_SM_TRAITS
#define NVVM_REQUIRES_SM_TRAITS

include "mlir/IR/OpBase.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

// Interface for NVVM Ops with the NVVMRequiresSM or NVVMRequiresSMWith trait.
def RequiresSMInterface: OpInterface<"RequiresSMInterface"> {
  let cppNamespace = "::mlir::NVVM";
  let methods = [
    InterfaceMethod<
      "Get the target architectures the op is supported on",
      "::mlir::NVVM::NVVMArchSet", "getSupportedArchs"
    >
  ];
}

// sm_A implies sm_B when code written for sm_B also runs on sm_A.

// Keep in sync with the SM features in llvm/lib/Target/NVPTX/NVPTX.td.
defvar NVVMBaseSMVersions = [20, 21, 30, 32, 35, 37, 50, 52, 53, 60,
                             61, 62, 70, 72, 75, 80, 86, 87, 88, 89,
                             90, 100, 103, 107, 110, 120, 121];
defvar NVVMSMFamilies = [[100, 103, 107], [110], [120, 121]];

class NVVMArch<list<NVVMArch> directlyImplies> {
  assert !eq(!substr(NAME, 0, 2), "SM"),
         "architecture record " # NAME # " must be named SM<version>";

  // sm_32 uses the underscore-suffixed enumerator internally to dodge a 
  // sys/mac.h macro clash on AIX but the canonical name has no trailing 
  // underscore.
  string gpuKind = "::llvm::NVPTX::GK_SM_" # !substr(NAME, 2) #
                   !if(!eq(NAME, "SM32"), "_", "");

  list<NVVMArch> implies =
      !foldl(directlyImplies, directlyImplies, acc, arch,
             !listconcat(acc, !listremove(arch.implies, acc)));
}

foreach sm = NVVMBaseSMVersions in
  def SM#sm : NVVMArch<!foreach(earlier,
                                !filter(v, NVVMBaseSMVersions, !lt(v, sm)),
                                !cast<NVVMArch>("SM"#earlier))>;

multiclass NVVMArchVariants<list<NVVMArch> earlierInFamily> {
  def f : NVVMArch<[!cast<NVVMArch>(NAME)] # earlierInFamily>;
  def a : NVVMArch<[!cast<NVVMArch>(NAME # "f")]>;
}

foreach family = NVVMSMFamilies in
  foreach sm = family in
    defm SM#sm : NVVMArchVariants<
        !foreach(earlier, !filter(v, family, !lt(v, sm)),
                 !cast<NVVMArch>("SM" # earlier # "f"))>;

// sm_90 has no 'f' variant.
def SM90a : NVVMArch<[SM90]>;

// List of all NVVM architectures. Any NVVMArch must be defined before this 
// list is constructed.
defvar NVVMArchs = !instances<NVVMArch>();

// Every target that is, or implies, one of `archs`.
class NVVMArchsSupporting<list<NVVMArch> archs> {
  // Keeps `target` if `archs` holds it or anything it implies.
  list<NVVMArch> targets =
      !filter(target, NVVMArchs,
              !lt(!size(!listremove(archs, [target] # target.implies)),
                  !size(archs)));
  string gpuKinds =
      !interleave(!foreach(target, targets, target.gpuKind), ", ");
  // The targets as a C++ `::mlir::NVVM::NVVMArchSet`, for ops whose supported
  // targets depend on their attributes.
  string archSet = "::mlir::NVVM::NVVMArchSet{" # gpuKinds # "}";
}

// The op is supported on every target that is, or implies, one of `archs`.
class NVVMRequiresSM<list<NVVMArch> archs> :
  ParamNativeOpTrait<"NVVMRequiresSM",
    NVVMArchsSupporting<archs>.gpuKinds> {
  assert !not(!empty(archs)),
         "NVVMRequiresSM requires at least one architecture";
}

// A requirement of an `NVVMRequiresSMWith` op that applies when `condition`, a
// C++ boolean expression on the op, holds: the target must then also be, or
// imply, one of `archs`.
class NVVMRequiresSMIf<code cond, list<NVVMArch> archs> {
  assert !not(!empty(archs)),
         "NVVMRequiresSMIf requires at least one architecture";
  code condition = cond;
  string archSet = NVVMArchsSupporting<archs>.archSet;
}

// The op is supported on the targets that `NVVMRequiresSM<archs>` allows and
// that meet every `requirements` entry whose condition holds for the op. If no
// target meets them all, the op is rejected on every target.
class NVVMRequiresSMWith<list<NVVMArch> archs,
                         list<NVVMRequiresSMIf> requirements> :
  NativeOpTrait<"NVVMRequiresSMWith", /*traits=*/[],
    /*extraOpDeclaration=*/[{
      ::mlir::NVVM::NVVMArchSet getSupportedArchs();
    }],
    /*extraOpDefinition=*/!strconcat(
      "::mlir::NVVM::NVVMArchSet $cppClass::getSupportedArchs() {\n",
      "  ::mlir::NVVM::NVVMArchSet archs = ",
      NVVMArchsSupporting<archs>.archSet, ";\n",
      !interleave(!foreach(req, requirements,
                           !strconcat("  if (", req.condition,
                                      ")\n    archs &= ", req.archSet, ";\n")),
                  ""),
      "  return archs;\n}\n")> {
  assert !not(!empty(archs)),
         "NVVMRequiresSMWith requires at least one architecture";
  assert !not(!empty(requirements)),
         "NVVMRequiresSMWith needs a requirement, use NVVMRequiresSM instead";
}

#endif //NVVM_REQUIRES_SM_TRAITS
