//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// <unordered_map>

// class unordered_map

// template <class M>
//  pair<iterator, bool> insert_or_assign(const key_type& k, M&& obj);            // C++17
// template <class M>
//  pair<iterator, bool> insert_or_assign(key_type&& k, M&& obj);                 // C++17
// template <class M>
//  iterator insert_or_assign(const_iterator hint, const key_type& k, M&& obj);   // C++17
// template <class M>
//  iterator insert_or_assign(const_iterator hint, key_type&& k, M&& obj);        // C++17

// Mandates: is_assignable_v<mapped_type&, M&&> is true.

#include <unordered_map>

class Mapped {
public:
  Mapped() = default;
  explicit Mapped(int);
  Mapped& operator=(int) = delete;
};

void test() {
  int n = 0;
  std::unordered_map<int, Mapped> m;

  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(n, 0); // expected-note {{requested here}}
  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(0, 1); // expected-note {{requested here}}
  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(m.cbegin(), n, 2L); // expected-note {{requested here}}
  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(m.cbegin(), 0, 3L); // expected-note {{requested here}}
}
