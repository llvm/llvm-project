//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// <map>

// class map

// template <class M>
//  constexpr pair<iterator, bool> insert_or_assign(const key_type& k, M&& obj);            // C++17, constexpr since C++26
// template <class M>
//  constexpr pair<iterator, bool> insert_or_assign(key_type&& k, M&& obj);                 // C++17, constexpr since C++26
// template <class M>
//  constexpr iterator insert_or_assign(const_iterator hint, const key_type& k, M&& obj);   // C++17, constexpr since C++26
// template <class M>
//  constexpr iterator insert_or_assign(const_iterator hint, key_type&& k, M&& obj);        // C++17, constexpr since C++26

// Mandates: is_assignable_v<mapped_type&, M&&> is true.

#include <map>

class Mapped {
public:
  Mapped() = default;
  explicit Mapped(int);
  Mapped& operator=(int) = delete;
};

void test() {
  int n = 0;
  std::map<int, Mapped> m;

  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(n, 0); // expected-note {{requested here}}
  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(0, 1); // expected-note {{requested here}}
  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(m.cbegin(), n, 2); // expected-note {{requested here}}
  // expected-error@*:* {{overload resolution selected deleted operator '='}}
  m.insert_or_assign(m.cbegin(), 0, 3); // expected-note {{requested here}}
}
