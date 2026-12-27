//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// void* operator new(std::size_t, const std::nothrow_t&);
// void* operator new(std::size_t, std::align_val_t, const std::nothrow_t&);
// void* operator new[](std::size_t, const std::nothrow_t&);
// void* operator new[](std::size_t, std::align_val_t, const std::nothrow_t&);

// When libc++ is built with -fno-exceptions, a program that overrides the
// throwing operator new must also override the matching nothrow overload.
// Pairing those overloads as overridable functions keeps the nothrow
// definitions visible to the same override-detection path as the throwing
// stubs, including when a dylib supplies the replacement operators.

// REQUIRES: has-unix-headers
// REQUIRES: no-exceptions
// UNSUPPORTED: c++03

#include <cassert>
#include <cstddef>
#include <new>

alignas(32) char DummyData[32 * 3];

void* operator new(std::size_t) { return DummyData; }
void* operator new(std::size_t, std::align_val_t) { return DummyData; }
void* operator new[](std::size_t) { return DummyData; }
void* operator new[](std::size_t, std::align_val_t) { return DummyData; }

void* operator new(std::size_t, const std::nothrow_t&) noexcept { return DummyData; }
void* operator new(std::size_t, std::align_val_t, const std::nothrow_t&) noexcept { return DummyData; }
void* operator new[](std::size_t, const std::nothrow_t&) noexcept { return DummyData; }
void* operator new[](std::size_t, std::align_val_t, const std::nothrow_t&) noexcept { return DummyData; }

void operator delete(void*) noexcept {}
void operator delete(void*, std::align_val_t) noexcept {}
void operator delete[](void*) noexcept {}
void operator delete[](void*, std::align_val_t) noexcept {}

void operator delete(void*, const std::nothrow_t&) noexcept {}
void operator delete(void*, std::align_val_t, const std::nothrow_t&) noexcept {}
void operator delete[](void*, const std::nothrow_t&) noexcept {}
void operator delete[](void*, std::align_val_t, const std::nothrow_t&) noexcept {}

int main(int, char**) {
  std::size_t size       = 3;
  std::align_val_t align = static_cast<std::align_val_t>(32);
  assert(operator new(size, std::nothrow) == DummyData);
  assert(operator new(size, align, std::nothrow) == DummyData);
  assert(operator new[](size, std::nothrow) == DummyData);
  assert(operator new[](size, align, std::nothrow) == DummyData);
  return 0;
}
