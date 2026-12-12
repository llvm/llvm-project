namespace N1 {
}

namespace N2 {
  namespace I1 { }
  namespace I4 = I1;
  namespace I5 { }
  namespace I1 { }
  
  namespace {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):13 %s -o - | FileCheck -check-prefix=CHECK-CC1 %s
  // CHECK-CC1: I1
  // CHECK-CC1-NEXT: I5
}

namespace N3 {
  namespace a {
    namespace inner {}
    int value;
  }
  int global;

  namespace a::inner {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):16 %s -o - | FileCheck -check-prefix=CHECK-SINGLE-NESTED %s
  // CHECK-SINGLE-NESTED: COMPLETION: inner : inner
}

namespace N4 {
  namespace a {
    namespace b {
      namespace c {}
      namespace d {}
      int x;
    }
    namespace other {}
  }

  namespace a::b::c {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):19 %s -o - | FileCheck -check-prefix=CHECK-MULTI-NESTED %s
  // CHECK-MULTI-NESTED: COMPLETION: c : c
  // CHECK-MULTI-NESTED: COMPLETION: d : d
}

namespace N5 {
  namespace a {
    namespace first {}
    namespace shared {}
  }

  int mid;

  namespace a {
    namespace second {}
    namespace shared {}
  }

  namespace a::first {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):16 %s -o - | FileCheck -check-prefix=CHECK-SPLIT-NESTED %s
  // CHECK-SPLIT-NESTED: COMPLETION: first : first
  // CHECK-SPLIT-NESTED: COMPLETION: second : second
  // CHECK-SPLIT-NESTED: COMPLETION: shared : shared
}

namespace N6 {
  namespace a {
    inline namespace v1 {
      namespace api_v1 {}
    }
    namespace v2 {
      namespace api_v2 {}
    }
  }

  namespace a::v2 {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):16 %s -o - | FileCheck -check-prefix=CHECK-INLINE-ALL-NESTED %s
  // CHECK-INLINE-ALL-NESTED: COMPLETION: v1 : v1
  // CHECK-INLINE-ALL-NESTED: COMPLETION: v2 : v2

  namespace a::inline v1 {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):24 %s -o - | FileCheck -check-prefix=CHECK-INLINE-ONLY-NESTED %s
  // CHECK-INLINE-ONLY-NESTED: COMPLETION: v1 : v1
}

namespace N7 {
  namespace a::b {
    namespace target {}
  }

  namespace a::b::target {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):19 %s -o - | FileCheck -check-prefix=CHECK-APPEND-NESTED %s
  // CHECK-APPEND-NESTED: COMPLETION: target : target
}

namespace N8 {
  namespace a {
    namespace inner {}
  }
  namespace alias_a = a;

  namespace x = alias_a::inner;
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):26 %s -o - | FileCheck -check-prefix=CHECK-ALIAS-NESTED %s
  // CHECK-ALIAS-NESTED: COMPLETION: inner : inner
}

namespace N9 {
  namespace a {
    namespace inner {}
  }
  struct NotNS {
    struct Nested {};
  };
  int not_ns_var = 0;
  namespace not_ns_var::v {}
  // RUN: %clang_cc1 -std=c++20 -fsyntax-only -code-completion-at=%s:%(line-1):25 %s -o - | FileCheck -check-prefix=CHECK-MISSING-NESTED --allow-empty %s
  // CHECK-MISSING-NESTED-NOT: COMPLETION: 
}
