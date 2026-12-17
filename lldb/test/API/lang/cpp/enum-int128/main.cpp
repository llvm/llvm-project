enum Signed : __int128 {
  S_Zero = 0,
  S_Bit60 = __int128(1) << 59,
  S_Bit61 = __int128(1) << 60,
  S_Bit80 = __int128(1) << 79,

  S_Whatever = ~(S_Bit60 | S_Bit61 | S_Bit80),
};

enum class Unsigned : __uint128_t {
  Min = 0,
  Max = __uint128_t(__int128(-1)),
  Something = __uint128_t(1) << 100,
  NotABitfield = 1234,
  NotABitfield2 = 1235,
};

enum Flags : __int128 {
  F_Bit60 = __int128(1) << 59,
  F_Bit61 = __int128(1) << 60,
  F_Bit80 = __int128(1) << 79,
  F_Bit128 = __int128(1) << 127,
};

struct Bitfields {
  Signed pad : 5;
  Signed s_match : 82;
  Signed s_neg : 70;
  Unsigned u_match : 101;
  Unsigned u_mess : 101;
  Flags f_msb : 81;
  Flags f_rem : 81;
  Flags f_zero : 81;
};

int main() {
  Signed fi = Signed::S_Whatever;
  Signed f_mess = Signed(S_Bit60 | S_Bit61 | S_Whatever);
  Unsigned si = Unsigned::Something;
  Unsigned s_mess = Unsigned(__uint128_t(Unsigned::Something) |
                             __uint128_t(Unsigned::NotABitfield));
  Flags flags = Flags(F_Bit61 | F_Bit60 | F_Bit128 | __int128(0xabcd));
  Bitfields bf = {
      Signed(-1),
      Signed::S_Bit80,
      Signed(-(__int128(1) << 65) - 1),
      Unsigned::Something,
      Unsigned(__uint128_t(Unsigned::Something) |
               __uint128_t(Unsigned::NotABitfield)),
      Flags(F_Bit60 | F_Bit80),
      Flags(F_Bit61 | F_Bit80 | __int128(0x42)),
      Flags(0),
  };

  return (int)fi + __uint128_t(si) + f_mess + __uint128_t(s_mess) + flags +
         bf.pad + bf.s_match + bf.s_neg + __uint128_t(bf.u_match) +
         __uint128_t(bf.u_mess) + bf.f_msb + bf.f_rem + bf.f_zero; // break here
}
