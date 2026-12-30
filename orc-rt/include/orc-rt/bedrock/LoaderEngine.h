//===----------- LoaderEngine.h - Load orc-rt images ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LoaderEngine class and related APIs.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_LOADERENGINE_H
#define ORC_RT_BEDROCK_LOADERENGINE_H

#include <memory>
#include <mutex>
#include <vector>

namespace orc_rt {

class Session;

class LoaderEngine {
public:
  /// Objects owned by the loader engine that allow various systems (e.g. dyld)
  /// and/or APIs (e.g. at-exit APIs) to use it.
  ///
  /// Adapter is only meaningful as a base class, so it can only be constructed
  /// by subclasses.
  class Adapter {
  public:
    Adapter(const Adapter &) = delete;
    Adapter &operator=(const Adapter &) = delete;
    Adapter(Adapter &&) = delete;
    Adapter &operator=(Adapter &&) = delete;
    virtual ~Adapter();

    LoaderEngine &engine() noexcept { return E; }
    const LoaderEngine &engine() const noexcept { return E; }

  protected:
    explicit Adapter(LoaderEngine &E) noexcept : E(E) {}

  private:
    LoaderEngine &E;
  };

  explicit LoaderEngine(Session &S) noexcept;
  ~LoaderEngine();
  LoaderEngine(const LoaderEngine &) = delete;
  LoaderEngine &operator=(const LoaderEngine &) = delete;

  Session &session() const noexcept { return S; }

  void addAdapter(std::unique_ptr<Adapter> A) noexcept;

private:
  Session &S;

  std::mutex M;
  std::vector<std::unique_ptr<Adapter>> Adapters;
};

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_LOADERENGINE_H
