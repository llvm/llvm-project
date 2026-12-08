namespace NS {
    struct Rec {};
    enum E { e0 };
    template <class T> struct Tmpl { T t; };
}

using AliasTmpl = typename NS::Tmpl<int>;
using PlainTmpl = NS::Tmpl<int>;
using AliasRec  = struct NS::Rec;
using PlainRec  = NS::Rec;
using AliasEnum = enum NS::E;
using PlainEnum = NS::E;

struct Sink { Sink() = delete; };

void f() {
    Sink s1 = AliasTmpl();
    Sink s2 = PlainTmpl();
    Sink s3 = AliasRec();
    Sink s4 = PlainRec();
    Sink s5 = AliasEnum();
    Sink s6 = PlainEnum();
}
