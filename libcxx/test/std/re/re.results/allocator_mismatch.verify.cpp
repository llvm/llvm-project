//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <regex>

// template <class BidirectionalIterator,
//           class Allocator = allocator<sub_match<BidirectionalIterator>>>
// class match_results {
//   public:
//     using value_type      = sub_match<BidirectionalIterator>;
// ...
//     using allocator_type  = Allocator;
// ...
// };

// [re.results.general]/2:
// The class template match_results meets the requirements of an allocator-aware container ([container.alloc.reqmts])
// and [...]
// [container.alloc.reqmts]/5:
// Mandates: allocator_type::value_type is the same as X::value_type.

#include <memory>
#include <regex>

// expected-error-re@*:* {{static assertion failed{{.*}}Allocator::value_type must be same type as value_type}}
std::match_results<const char*, std::allocator<std::sub_match<char*> > > results;
