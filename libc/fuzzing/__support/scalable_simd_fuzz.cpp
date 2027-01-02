//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fuzzing test that compares each ScalableSIMD operation with a scalar model.
///
//===----------------------------------------------------------------------===//

#include "hdr/func/free.h"
#include "hdr/func/malloc.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/scalable_simd.h"

using namespace LIBC_NAMESPACE::cpp;

static void check(bool condition) {
  if (!condition)
    __builtin_trap();
}

namespace {

// The input bytes, repeated when the test needs more of them.
class Input {
public:
  Input(const uint8_t *data, size_t size) : data(data), size(size) {}

  uint8_t next() {
    uint8_t byte = data[pos];
    pos = (pos + 1) % size;
    return byte;
  }

  // Few values, so that lanes are often equal, or different in one byte only.
  template <typename T> T next_lane() {
    constexpr uint8_t VALUE_BITS = 0xc1;
    uint8_t byte = next();
    return static_cast<T>(static_cast<T>(byte & VALUE_BITS)
                          << (8 * ((byte >> 1) % sizeof(T))));
  }

private:
  const uint8_t *data;
  size_t size;
  size_t pos = 0;
};

// A heap array with the exact size, so that AddressSanitizer finds an access
// after its end.
template <typename T> class Array {
public:
  explicit Array(size_t size)
      : ptr(static_cast<T *>(malloc(size * sizeof(T)))) {}
  Array(const T *from, size_t size) : Array(size) {
    for (size_t i = 0; i < size; ++i)
      ptr[i] = from[i];
  }
  ~Array() { free(ptr); }
  Array(const Array &) = delete;
  Array &operator=(const Array &) = delete;
  T *get() { return ptr; }
  T &operator[](size_t i) { return ptr[i]; }

private:
  T *ptr;
};

} // namespace

template <typename T, typename Expected>
static void check_vec(Vec<T> v, size_t count, Expected expected) {
  using V = ScalableSIMD<T>;
  Array<T> out(V::lanes());
  V::store_u(v, out.get());
  for (size_t i = 0; i < count; ++i)
    check(out[i] == expected(i));
}

template <typename T, typename Expected>
static void check_mask(Mask<T> m, Expected expected) {
  using V = ScalableSIMD<T>;
  size_t count = 0;
  size_t first = V::lanes();
  for (size_t i = V::lanes(); i-- > 0;) {
    if (expected(i)) {
      ++count;
      first = i;
    }
  }
  check_vec<T>(V::select(m, V::set(T(1)), V::zero()), V::lanes(),
               [&](size_t i) { return static_cast<T>(expected(i)); });
  check(V::count_true(m) == count);
  check(V::all_false(m) == (count == 0));
  check(V::find_first_true(m) ==
        (count == 0 ? -1 : static_cast<intptr_t>(first)));
  if (count != 0)
    check(V::find_known_first_true(m) == first);
}

// Checks an operation that finds the first of `size` lanes that matches.
template <typename Find, typename Expected>
static void check_first(size_t size, bool any, Find find, Expected expected) {
  size_t first = 0;
  while (first < size && !expected(first))
    ++first;
  check(any == (first < size));
  if (any)
    check(find() == first);
}

template <typename T> static void test(Input &input) {
  using V = ScalableSIMD<T>;
  size_t size = V::lanes();
  check(has_single_bit(size));
  check(size >= V::MIN_LANES && size <= V::MAX_LANES);
  check(V::IS_SCALABLE || V::MIN_LANES == V::MAX_LANES);
  check(V::MIN_BYTES == V::MIN_LANES * sizeof(T));
  check(V::MAX_BYTES == V::MAX_LANES * sizeof(T));

  // Some values of `n` are after the end of the vector, and some of these do
  // not fit in T.
  size_t n = input.next();
  n = (n << 8 | input.next()) % (2 * size + 2);
  if (n > size)
    n <<= 8 * (input.next() % sizeof(size_t));
  bool similar = input.next() % 2;
  Array<T> a(2 * size);
  Array<T> b(2 * size);
  for (size_t i = 0; i < 2 * size; ++i) {
    a[i] = input.next_lane<T>();
    b[i] = similar && input.next() % 16 != 0 ? a[i] : input.next_lane<T>();
  }
  T value = input.next_lane<T>();

  // Loads and stores.
  Vec<T> va = V::load_u(Array<T>(a.get(), size).get());
  Vec<T> vb = V::load_u(b.get());
  check_vec<T>(va, size, [&](size_t i) { return a[i]; });
  check_vec<T>(V::set(value), size, [&](size_t) { return value; });
  check_vec<T>(V::zero(), size, [&](size_t) { return T(0); });

  Array<T> space(2 * size);
  uintptr_t vector_bytes = size * sizeof(T);
  T *aligned = reinterpret_cast<T *>(
      (reinterpret_cast<uintptr_t>(space.get()) + vector_bytes - 1) /
      vector_bytes * vector_bytes);
  V::store_u(vb, aligned);
  check_vec<T>(V::load(aligned), size, [&](size_t i) { return b[i]; });

  size_t part = min(n, size);
  check_vec<T>(V::load_n(Array<T>(a.get(), part).get(), n), size,
               [&](size_t i) { return i < part ? a[i] : T(0); });
  Array<T> out(b.get(), part);
  V::store_n(va, out.get(), n);
  for (size_t i = 0; i < part; ++i)
    check(out[i] == a[i]);
  Array<T> kept(b.get(), size);
  V::store_n(va, kept.get(), n);
  for (size_t i = 0; i < size; ++i)
    check(kept[i] == (i < part ? a[i] : b[i]));

  if constexpr (V::HAS_FIRST_FAULT_SUPPORT) {
    size_t available = max(part, size_t(1));
    size_t count;
    Vec<T> v = V::load_first_fault(Array<T>(a.get(), available).get(), count);
    check(count >= 1 && count <= size);
    check_vec<T>(v, min(count, available), [&](size_t i) { return a[i]; });
  }

  // Operations on lanes and masks.
  check_vec<T>(V::min(va, vb), size, [&](size_t i) { return min(a[i], b[i]); });
  Mask<T> equal = V::eq(va, vb);
  Mask<T> below = V::first_n(n);
  check_mask<T>(equal, [&](size_t i) { return a[i] == b[i]; });
  check_mask<T>(V::ne(va, vb), [&](size_t i) { return a[i] != b[i]; });
  check_mask<T>(below, [&](size_t i) { return i < n; });
  check_mask<T>(V::after_n(n), [&](size_t i) { return i >= n; });
  check_mask<T>(V::masked_eq(below, va, vb),
                [&](size_t i) { return i < n && a[i] == b[i]; });
  check_mask<T>(V::masked_ne(below, va, vb),
                [&](size_t i) { return i < n && a[i] != b[i]; });
  check_mask<T>(V::mask_and(below, equal),
                [&](size_t i) { return i < n && a[i] == b[i]; });
  check_mask<T>(V::mask_or(below, equal),
                [&](size_t i) { return i < n || a[i] == b[i]; });
  check_mask<T>(V::mask_not(equal), [&](size_t i) { return a[i] != b[i]; });
  check_vec<T>(V::select(equal, V::set(value), vb), size,
               [&](size_t i) { return a[i] == b[i] ? value : b[i]; });

  // Operations on two vectors.
  Vec2<T> a2 = V::load2_u(Array<T>(a.get(), 2 * size).get());
  Vec2<T> b2 = V::create2(vb, V::load_u(b.get() + size));
  check_vec<T>(V::lower(a2), size, [&](size_t i) { return a[i]; });
  check_vec<T>(V::upper(a2), size, [&](size_t i) { return a[size + i]; });
  check_vec<T>(V::lower(b2), size, [&](size_t i) { return b[i]; });
  check_vec<T>(V::upper(b2), size, [&](size_t i) { return b[size + i]; });

  check_first(
      2 * size, V::any_eq(a2, value),
      [&] { return V::find_known_first_eq(a2, value); },
      [&](size_t i) { return a[i] == value; });
  // The compiler knows this value, and any_eq can use a different sequence.
  check_first(
      2 * size, V::any_eq(a2, T(0)),
      [&] { return V::find_known_first_eq(a2, T(0)); },
      [&](size_t i) { return a[i] == 0; });
  check_first(
      2 * size, V::any_ne(a2, b2),
      [&] { return V::find_known_first_ne(a2, b2); },
      [&](size_t i) { return a[i] != b[i]; });
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  if (size == 0)
    return 0;
  Input input(data, size);
  switch (input.next() % 4) {
  case 0:
    test<uint8_t>(input);
    break;
  case 1:
    test<uint16_t>(input);
    break;
  case 2:
    test<uint32_t>(input);
    break;
  default:
    test<uint64_t>(input);
  }
  return 0;
}
