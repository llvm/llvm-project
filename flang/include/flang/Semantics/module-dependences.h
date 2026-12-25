//===-- include/flang/Semantics/module-dependences.h ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_SEMANTICS_MODULE_DEPENDENCES_H_
#define FORTRAN_SEMANTICS_MODULE_DEPENDENCES_H_

#include "flang/Parser/char-block.h"
#include <cinttypes>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace Fortran::semantics {

class Symbol;
using ModuleCheckSumType = std::uint64_t;

class ModuleDependences {
public:
  struct Dependence {
    ModuleCheckSumType hash;
    std::string requiredBy; // the module whose module file records it
  };

  // How a module was read from a module file.
  struct ModuleFileInfo {
    std::string path;
    // A module file with the same name and a different checksum that appears
    // earlier in the module search path, if any.
    std::optional<std::string> earlierHomonymPath;
    // The module or submodule whose module file caused this module to be
    // read, if any.
    std::optional<std::string> usedBy;
    // The USE or SUBMODULE statement in the source being compiled that caused
    // this module to be read, directly or through other module files; none
    // for a module that is used implicitly.
    std::optional<parser::CharBlock> sourceUse;
    // Whether the module search path order has been reported.
    bool searchOrderReported{false};
  };

  void AddDependence(std::string &&name, bool intrinsic,
      ModuleCheckSumType hash, std::string &&requiredBy) {
    Dependence dependence{hash, std::move(requiredBy)};
    if (intrinsic) {
      intrinsicMap_.insert_or_assign(std::move(name), std::move(dependence));
    } else {
      nonIntrinsicMap_.insert_or_assign(std::move(name), std::move(dependence));
    }
  }
  // The most recently recorded dependence on the module 'name', if any
  std::optional<Dependence> GetDependence(
      const std::string &name, bool intrinsic) const {
    const auto &map{intrinsic ? intrinsicMap_ : nonIntrinsicMap_};
    if (auto iter{map.find(name)}; iter != map.end()) {
      return iter->second;
    }
    return std::nullopt;
  }

  ModuleFileInfo &RecordModuleFile(
      const Symbol &module, ModuleFileInfo &&info) {
    return moduleFiles_.insert_or_assign(&module, std::move(info))
        .first->second;
  }
  ModuleFileInfo *GetModuleFile(const Symbol &module) {
    if (auto iter{moduleFiles_.find(&module)}; iter != moduleFiles_.end()) {
      return &iter->second;
    }
    return nullptr;
  }

  // The USE statement in the source being compiled that is being processed
  std::optional<parser::CharBlock> sourceUse() const { return sourceUse_; }
  void set_sourceUse(std::optional<parser::CharBlock> use) { sourceUse_ = use; }

private:
  std::map<std::string, Dependence> intrinsicMap_, nonIntrinsicMap_;
  std::map<const Symbol *, ModuleFileInfo> moduleFiles_;
  std::optional<parser::CharBlock> sourceUse_;
};

} // namespace Fortran::semantics
#endif // FORTRAN_SEMANTICS_MODULE_DEPENDENCES_H_
