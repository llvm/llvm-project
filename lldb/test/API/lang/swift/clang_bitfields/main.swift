import CBitfields

// The bitfield storage has no spare bits, so this enum needs an extra
// tag byte.
enum E {
  case a(WithBitfields)
  case b(WithBitfields)
}

// The padding after WithPadding.c provides spare bits for the tag.
enum P {
  case a(WithPadding)
  case b(WithPadding)
}

// A union has no spare bits.
enum U {
  case a(WithUnion)
  case b(WithUnion)
}

@inline(never) func use<T>(_ t: T) {}

func f() {
  let s = WithBitfields(flags: 5, count: 6, value: 30)
  let more = MoreBitfields(neg: -3, top: 7, no: false, yes: true)
  let ea = E.a(WithBitfields(flags: 1, count: 2, value: 10))
  let eb = E.b(WithBitfields(flags: 3, count: 4, value: 20))
  let pa = P.a(WithPadding(bits: 1, c: 2, value: 40))
  let pb = P.b(WithPadding(bits: 3, c: 4, value: 50))
  let ua = U.a(WithUnion(raw: 1))
  let ub = U.b(WithUnion(raw: 2))
  print("break here")
  use((s, more, ea, eb, pa, pb, ua, ub))
}

f()
