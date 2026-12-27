// RUN: %clang_cc1 -Werror=return-type -triple i686-pc-openbsd -fsyntax-only -verify -ffreestanding %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -emit-cir -fclangir-analysis-warnings=return-type -Werror=return-type -triple i686-pc-openbsd -verify -ffreestanding %s -o /dev/null %}

// Tests that -ffreestanding disables all special treatment of main().

void* allocate(long size);

void* main(void* context, long size) {
  if (context) return allocate(size);
} // expected-error {{non-void function does not return a value in all control paths}}
