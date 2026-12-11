#include <cstdint>

void stop() {}

struct Natural {
  int8_t c;
  int32_t i;
  double d;
};

struct alignas(64) CacheLine {
  int8_t c;
};

struct alignas(16) Empty16 {};

struct DerivedFromCacheLine : CacheLine {
  int32_t x;
};

// Packed, but every field is naturally aligned anyway.
struct __attribute__((packed)) AttributePacked {
  int32_t a;
  int32_t b;
};

#pragma pack(push, 2)
struct PragmaPacked {
  int8_t c;
  double d;
};
#pragma pack(pop)

// The alignment comes from a member, not from the type itself.
struct MemberAligned {
  int8_t c;
  alignas(32) int8_t d;
};

// Packed struct with an over-aligned member: alignas wins.
struct __attribute__((packed)) PackedWithAligned {
  int8_t c;
  alignas(8) int32_t i;
};

// Typedefs that raise and lower the alignment.
typedef int32_t Int32Align16 __attribute__((aligned(16)));
typedef double DoubleAlign1 __attribute__((aligned(1)));

enum class Enum16 : int16_t { kZero, kOne };

int main(int argc, char **argv) {
  int8_t i8 = 1;
  int16_t i16 = 1;
  int32_t i32 = 1;
  int64_t i64 = 1;
  uint64_t u64 = 1;
  double d = 1.0;
  Natural natural{};
  CacheLine cache_line{};
  Empty16 empty16;
  DerivedFromCacheLine derived{};
  AttributePacked attribute_packed{};
  PragmaPacked pragma_packed{};
  MemberAligned member_aligned{};
  PackedWithAligned packed_with_aligned{};
  Int32Align16 i32_align16 = 1;
  DoubleAlign1 d_align1 = 1.0;
  Enum16 enum16 = Enum16::kOne;

  auto int8_align = alignof(int8_t);
  auto int16_align = alignof(int16_t);
  auto int32_align = alignof(int32_t);
  auto int64_align = alignof(int64_t);
  auto double_align = alignof(double);
  auto ptr_align = alignof(int32_t *);
  auto natural_align = alignof(Natural);
  auto cache_line_align = alignof(CacheLine);
  auto empty16_align = alignof(Empty16);
  auto derived_align = alignof(DerivedFromCacheLine);
  auto attribute_packed_align = alignof(AttributePacked);
  auto pragma_packed_align = alignof(PragmaPacked);
  auto member_aligned_align = alignof(MemberAligned);
  auto packed_with_aligned_align = alignof(PackedWithAligned);
  auto int32_align16_align = alignof(Int32Align16);
  auto double_align1_align = alignof(DoubleAlign1);
  auto enum_align = alignof(Enum16);

  stop(); // Set a breakpoint here
  return 0;
}
