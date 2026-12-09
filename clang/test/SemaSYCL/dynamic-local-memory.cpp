// RUN: %clang_cc1 -fsycl-is-host -fsyntax-only -verify=warn %s
// RUN: %clang_cc1 -fsycl-is-device -fsyntax-only -verify=warn %s
// RUN: %clang_cc1 -fsycl-is-host -fsyntax-only -verify -Wno-sycl-dynamic-local-memory %s
// RUN: %clang_cc1 -fsycl-is-device -fsyntax-only -verify -Wno-sycl-dynamic-local-memory %s

// An extern declaration of a SYCL local array of unknown bound refers to the
// dynamic local memory of a kernel launch. Declaring it is reserved for the SYCL
// implementation, so such a declaration is warned about outside of system
// headers. The warning can be disabled.

// expected-no-diagnostics

// The declaration in this system header is not diagnosed.
#include "Inputs/dynamic-local-memory.h"

// warn-warning@+1{{the top-level type of a variable declaration should not be qualified with the '[[clang::sycl_local]]' address space attribute; declaring dynamic local memory is reserved for the SYCL implementation}}
extern int [[clang::sycl_local]] user_dynamic_array[];
