//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// A forced unwind caught by catch (...) and rethrown must resume the forced
// unwinding until it reaches the end of the stack, instead of searching for a
// handler and calling std::terminate when none is found. This simulates a
// pthread_cancel thread cancellation caught and rethrown by the thread.

// UNSUPPORTED: c++03
// UNSUPPORTED: no-threads
// UNSUPPORTED: no-exceptions

// VE only supports SjLj and doesn't provide _Unwind_ForcedUnwind.
// UNSUPPORTED: target={{ve-.*}}

// XFAIL: using-built-library-before-llvm-24

#include <__cxxabi_config.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <tuple>
#include <unwind.h>

static bool destructorCalled = false;
static bool exceptionCaught  = false;

struct myClass {
  myClass() {}
  ~myClass() {
    assert(destructorCalled == false);
    destructorCalled = true;
  };
};

template <typename T>
struct Stop;

template <typename R, typename... Args>
struct Stop<R (*)(Args...)> {
  // The third argument of _Unwind_Stop_Fn is uint64_t in Itanium C++ ABI/LLVM
  // libunwind while _Unwind_Exception_Class in libgcc.
  typedef typename std::tuple_element<2, std::tuple<Args...>>::type type;

  static _Unwind_Reason_Code
  stop(int, _Unwind_Action actions, type, _Unwind_Exception*, struct _Unwind_Context*, void*) {
    if (actions & _UA_END_OF_STACK) {
      assert(destructorCalled == true);
      assert(exceptionCaught == true);
      exit(0);
    }
    return _URC_NO_REASON;
  }
};

static void forced_unwind() {
  _Unwind_Exception* exc = new _Unwind_Exception;
  memset(&exc->exception_class, 0, sizeof(exc->exception_class));
  exc->exception_cleanup = 0;
  _Unwind_ForcedUnwind(exc, Stop<_Unwind_Stop_Fn>::stop, 0);
  abort();
}

__attribute__((__noinline__)) static void test() {
  try {
    myClass c{};
    forced_unwind();
  } catch (...) {
    exceptionCaught = true;
    throw;
  }
  abort();
}

int main(int, char**) {
  std::thread t{test};
  t.join();
  return -1;
}
