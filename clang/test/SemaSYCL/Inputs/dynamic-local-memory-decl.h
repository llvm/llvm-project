#pragma clang system_header

namespace sycl::detail {
class LocalAccessorReifier {
public:
  template <typename... AccTs> static void bind() {
    // The work-group local memory block allocated for the kernel invocation.
    extern unsigned char [[clang::sycl_local]] DynLocalMemory[];
  }
};
} // namespace sycl::detail
