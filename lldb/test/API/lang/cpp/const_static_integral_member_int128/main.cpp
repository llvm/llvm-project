#include <limits>

struct A {
  // The MSVC STL doesn't have numeric limits defined for the 128 bit integer
  // types.
#ifdef _MSVC_STL_VERSION
  const static auto uint128_max = ~__uint128_t(0);
  const static auto uint128_min = 0;
  const static auto int128_max = uint128_max >> 1;
  const static auto int128_min = __int128(1) << 127;
#else
  const static auto uint128_max = std::numeric_limits<__uint128_t>::max();
  const static auto uint128_min = std::numeric_limits<__uint128_t>::min();
  const static auto int128_max = std::numeric_limits<__int128_t>::max();
  const static auto int128_min = std::numeric_limits<__int128_t>::min();
#endif
};

int main() {
  A a;

  auto int128_max = A::int128_max;
  auto uint128_max = A::uint128_max;
  auto int128_min = A::int128_min;
  auto uint128_min = A::uint128_min;
  return 0; // break here
}
