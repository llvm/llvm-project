// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm --std=c++17 %s -o - | FileCheck %s --check-prefixes=CHECK,OGCG
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-unknown-linux-gnu -emit-llvm --std=c++17 %s -o - | FileCheck %s --check-prefixes=CHECK,LLVMCIR %}

struct stream {
  friend const stream &operator<<(const stream &, const float &);
};

void foo() {
  constexpr float f_zero = 0.0f;
  constexpr float f_one = 1.0f;
  constexpr float f_two = 2.0f;

  stream s;
  [=]() {
    s << f_zero << f_one << f_two;
  }();
}

// CHECK: define{{.*}} void @_Z3foov
// LLVMCIR:    getelementptr inbounds nuw %{{.+}}, ptr %{{.+}}, i32 0, i32 1
// LLVMCIR-NEXT: store float 0.000000e+00
// LLVMCIR-NEXT: getelementptr inbounds nuw %{{.+}}, ptr %{{.+}}, i32 0, i32 2
// LLVMCIR-NEXT: store float 1.000000e+00
// LLVMCIR-NEXT: getelementptr inbounds nuw %{{.+}}, ptr %{{.+}}, i32 0, i32 3
// LLVMCIR-NEXT: store float 2.000000e+00
// OGCG:       getelementptr inbounds nuw i8, ptr %{{.+}}, i64 4
// OGCG-NEXT:    store float 0.000000e+00
// OGCG-NEXT:  getelementptr inbounds nuw i8, ptr %{{.+}}, i64 8
// OGCG-NEXT:    store float 1.000000e+00
// OGCG-NEXT:  getelementptr inbounds nuw i8, ptr %{{.+}}, i64 12
// OGCG-NEXT:    store float 2.000000e+00

// The lambda body.  Reverse iteration when the captures aren't deterministic
// causes these to be laid out differently in the lambda.
// CHECK: define internal void
// LLVMCIR: getelementptr inbounds nuw %{{.+}}, ptr %{{.+}}, i32 0, i32 1
// LLVMCIR: getelementptr inbounds nuw %{{.+}}, ptr %{{.+}}, i32 0, i32 2
// LLVMCIR: getelementptr inbounds nuw %{{.+}}, ptr %{{.+}}, i32 0, i32 3
// OGCG:    getelementptr inbounds nuw i8, ptr %{{.+}}, i64 4
// OGCG:    getelementptr inbounds nuw i8, ptr %{{.+}}, i64 8
// OGCG:    getelementptr inbounds nuw i8, ptr %{{.+}}, i64 12
