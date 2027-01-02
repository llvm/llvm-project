#include "src/__support/macros/properties/architectures.h"
#include "src/__support/macros/properties/compiler.h"
#include "src/__support/macros/properties/cpu_features.h"

// CMake's FMA feature controls whether -mfma (FMA3) or /arch:AVX2 (MSVC) is
// passed on x86_64, so reject x86 targets that only support FMA4.
#if !(defined(LIBC_TARGET_CPU_HAS_FMA_FLOAT) ||                                \
      defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE)) ||                              \
    (defined(LIBC_TARGET_ARCH_IS_X86) && !defined(__FMA__) &&                  \
     !(defined(LIBC_COMPILER_IS_MSVC) && defined(__AVX2__)))
#error unsupported
#endif // !FMA support
