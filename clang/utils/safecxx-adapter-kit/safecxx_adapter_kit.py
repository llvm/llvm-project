#!/usr/bin/env python3
"""Generate a C++ to Rust adapter kit from Safe C++ port reports.

The input is one or more JSON reports written by
`clang -Xclang -fsafecxx-port-report=<file>`. The output directory gets:

  kit.json                     each function: whether it crosses the boundary,
                               whether it fits the plain C path, whether calls
                               to it can be replayed, its shim symbols and the
                               lifetimes the boundary can't express
  cxx/safecxx_kit.h            a C header for the shims
  cxx/safecxx_kit.cpp          extern "C" shims that call the C++ functions,
                               and, with SAFECXX_KIT_RECORD defined, record
                               each call as a JSON line
  cxx/safecxx_kit_forward.cpp  C++ definitions that forward to the Rust port,
                               to replace a function's C++ definition once its
                               Rust body is ported
  rust/                        a Cargo crate: repr(C) types and opaque
                               handles, safe wrappers over the shims, port
                               stubs that call the C++ implementation until
                               ported, extern "C" exports of the port, and a
                               replay harness for recorded calls

See README.md next to this script.
"""

import argparse
import json
import os
import re
import sys

REPORT_VERSION = 1

# Rust scalar -> (C type, JSON kind).
SCALARS = {
    "bool": "bool",
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "f32": "float",
    "f64": "double",
}

RUST_KEYWORDS = {
    "as", "async", "await", "box", "break", "const", "continue", "dyn",
    "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let",
    "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "static",
    "struct", "trait", "true", "type", "unsafe", "use", "where", "while",
    "yield", "macro", "abstract", "become", "do", "final", "override", "priv",
    "typeof", "unsized", "virtual", "try", "gen",
}
RUST_UNRAWABLE = {"self", "Self", "super", "crate", "_"}


# ---------------------------------------------------------------------------
# Rust type strings from the report.


class RustTypeError(Exception):
    pass


def parse_rust_type(text):
    """Parse the report's Rust spelling of a type into a small tree:
    ('unit',), ('scalar', name), ('named', path, args), ('ref', lifetime,
    mutable, inner), ('slice', inner), ('array', inner, n), ('other', text).
    """
    tokens = re.findall(r"'[A-Za-z_]\w*|[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*|\d+|->|\S", text)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take(expected=None):
        nonlocal pos
        tok = peek()
        if tok is None or (expected is not None and tok != expected):
            raise RustTypeError(text)
        pos += 1
        return tok

    def parse():
        tok = peek()
        if tok == "&":
            take()
            lifetime = None
            if peek() and peek().startswith("'"):
                lifetime = take()
            mutable = False
            if peek() == "mut":
                take()
                mutable = True
            return ("ref", lifetime, mutable, parse())
        if tok == "(":
            take()
            if peek() == ")":
                take()
                return ("unit",)
            raise RustTypeError(text)
        if tok == "[":
            take()
            inner = parse()
            if peek() == ";":
                take()
                n = take()
                take("]")
                return ("array", inner, int(n))
            take("]")
            return ("slice", inner)
        if tok == "*":
            raise RustTypeError(text)
        if tok and re.match(r"[A-Za-z_]", tok):
            take()
            if tok in SCALARS:
                return ("scalar", tok)
            args = []
            if peek() == "<":
                take()
                while True:
                    if peek() and peek().startswith("'"):
                        args.append(("lifetime", take()))
                    else:
                        args.append(parse())
                    if peek() == ",":
                        take()
                        continue
                    take(">")
                    break
            return ("named", tok, args)
        raise RustTypeError(text)

    try:
        tree = parse()
        if pos != len(tokens):
            raise RustTypeError(text)
        return tree
    except (RustTypeError, ValueError):
        return ("other", text)


def rust_spelling(t, type_prefix=""):
    """Spell a parsed type in Rust; named types get `type_prefix`."""
    kind = t[0]
    if kind == "unit":
        return "()"
    if kind == "scalar":
        return t[1]
    if kind == "named":
        if not t[2]:
            return type_prefix + t[1]
        args = [a[1] if a[0] == "lifetime" else rust_spelling(a, type_prefix) for a in t[2]]
        return t[1] + "<" + ", ".join(args) + ">"
    if kind == "lifetime":
        return t[1]
    if kind == "ref":
        lt = t[1] + " " if t[1] else ""
        mut = "mut " if t[2] else ""
        return "&" + lt + mut + rust_spelling(t[3], type_prefix)
    if kind == "slice":
        return "[" + rust_spelling(t[1], type_prefix) + "]"
    if kind == "array":
        return "[" + rust_spelling(t[1], type_prefix) + "; " + str(t[2]) + "]"
    return t[1]


def rust_ident(name):
    if name in RUST_UNRAWABLE:
        return name + "_"
    if name in RUST_KEYWORDS:
        return "r#" + name
    return name


BUILTIN_TYPE_WORDS = {
    "bool", "char", "wchar_t", "char8_t", "char16_t", "char32_t", "signed",
    "unsigned", "short", "int", "long", "float", "double", "const",
}


WRAPPING = {
    "+": "wrapping_add", "+=": "wrapping_add", "++": "wrapping_add(1)",
    "-": "wrapping_sub", "-=": "wrapping_sub", "--": "wrapping_sub(1)",
    "*": "wrapping_mul", "*=": "wrapping_mul",
}


def arithmetic_doc(fn):
    """Doc comment lines for a port stub: the function's integer
    arithmetic whose C++ meaning the Rust body must keep (from the port
    report)."""
    items = fn.get("arithmetic") or []
    if not items:
        return []
    out = ["///", "/// Arithmetic to keep as C++ computes it:"]
    for a in items:
        if a["kind"] == "unsigned_wrap":
            how = WRAPPING.get(a["operator"], "wrapping_neg")
            out.append("/// - %s: `%s` on %s wraps in C++ (`%s`, or show it can't)"
                       % (a["location"], a["operator"], a["rust"], how))
        else:
            out.append("/// - %s: `%s` on %s is computed in i32 in C++ (widen first)"
                       % (a["location"], a["operator"], a["rust"]))
    return out


def is_byte(t):
    """A one-byte integer: slices and Vecs of these are recorded as hex."""
    return t is not None and t[0] == "scalar" and t[1] in ("u8", "i8")


def internal_linkage(name):
    """Names in an anonymous namespace, which no other translation unit
    (the shims included) can refer to."""
    return "(anonymous namespace)" in name


def rust_variant_name(name):
    """A choice alternative's name as a Rust variant: `string` -> `String`,
    `not_found` -> `NotFound`."""
    return "".join(part[:1].upper() + part[1:] for part in name.split("_") if part) or name


def symbol_name(qualified):
    return qualified.replace("::", "__")


def cxx_pointee_spelling(type_text):
    """The C++ spelling of the object a parameter type refers to: lifetimes,
    the borrow, cv-qualifiers and a slice's brackets removed."""
    text = re.sub(r"/\s*\w+", "", type_text)
    text = text.replace("^", " ")
    text = re.sub(r"\b(const|volatile)\b", " ", text)
    text = " ".join(text.split())
    m = re.fullmatch(r"\[\s*(.*?)\s*;\s*dyn\s*\]", text)
    if m:
        text = m.group(1)
    return text


# ---------------------------------------------------------------------------
# The types the boundary can carry.


class TypeInfo:
    def __init__(self, record):
        self.record = record
        self.name = record["name"]
        self.shape = None  # "plain", "opaque" or None
        self.reasons = []
        self.fields = []  # (name, parsed rust type, C++ spelling)
        self.variants = []  # a choice's (name, parsed rust type or None)
        self.scalar_only = False


class Kit:
    def __init__(self, reports, includes, prefix, scratch=()):
        self.includes = includes
        self.prefix = prefix
        # Types whose borrows are scratch space: see plan_param.
        self.scratch = set(scratch)
        self.types = {}
        self.functions = []
        seen = set()
        for report in reports:
            for record in report.get("types", []):
                if record["name"] not in self.types:
                    self.types[record["name"]] = TypeInfo(record)
            for fn in report.get("functions", []):
                # A function declared in a header appears in each report that
                # includes it; the definition's entry wins.
                key = fn["name"] + "|" + ",".join(p["type"] for p in fn["params"])
                if key in seen:
                    if fn.get("defined"):
                        self.functions = [
                            f for f in self.functions if f["_key"] != key]
                    else:
                        continue
                seen.add(key)
                fn = dict(fn)
                fn["_key"] = key
                self.functions.append(fn)
        for info in self.types.values():
            self.classify_type(info, set())
        # Classes with member functions keep their behavior on the C++ side:
        # they cross only by reference, never as deep values.
        self.has_methods = {fn["class"] for fn in self.functions if fn.get("class")}
        self.deep_memo = {}
        for info in self.types.values():
            if info.shape != "plain" and self.deep_ok(("named", info.name, [])):
                info.shape = "deep"
                info.reasons = []
        self.entries = [self.plan_function(fn) for fn in self.functions]

    # -- types ------------------------------------------------------------

    def classify_type(self, info, visiting):
        if info.shape is not None or info.reasons:
            return
        record = info.record
        if info.name in visiting:
            info.reasons.append("recursive type")
            return
        visiting.add(info.name)
        if info.name.startswith("std2::") or "<" in info.name:
            info.reasons.append("library or template type")
        elif internal_linkage(info.name):
            info.reasons.append("type in an anonymous namespace")
        elif record["kind"] != "struct":
            info.reasons.append("%s types don't cross the boundary yet" % record["kind"])
        elif not record["portable"]:
            info.reasons.append("type is not portable")
        elif record["generics"]:
            info.reasons.append("generic type")
        elif record["lifetimes"]:
            info.reasons.append("type has lifetime parameters")
        if info.reasons:
            return
        plain = record["copy"]
        scalar_only = True
        for field in record["fields"]:
            t = parse_rust_type(field["rust"] or "")
            info.fields.append((field["name"], t, field["type"]))
            elem = t[1] if t[0] == "array" else t
            if elem[0] == "scalar":
                scalar_only = scalar_only and t[0] == "scalar"
                continue
            scalar_only = False
            if elem[0] == "named" and not elem[2] and elem[1] in self.types:
                inner = self.types[elem[1]]
                self.classify_type(inner, visiting)
                if inner.shape == "plain":
                    continue
            plain = False
        info.shape = "plain" if plain else "opaque"
        info.scalar_only = plain and scalar_only

    def deep_ok(self, t, visiting=None):
        """Whether a value of type `t` can cross as a deep value: an encoding
        of its contents. Deep values are built from scalars, String, Vec,
        Box, Option, BTreeMap, Result, choices, and structs without member
        functions; they may be recursive."""
        visiting = visiting or set()
        key = rust_spelling(t)
        if key in self.deep_memo:
            return self.deep_memo[key]
        if key in visiting:
            return True
        visiting.add(key)
        ok = self._deep_ok(t, visiting)
        visiting.discard(key)
        if not visiting:
            self.deep_memo[key] = ok
        return ok

    def _deep_ok(self, t, visiting):
        if t[0] == "scalar":
            return True
        if t[0] != "named":
            return False
        name, args = t[1], t[2]
        if any(a[0] == "lifetime" for a in args):
            return False
        if name == "String" and not args:
            return True
        if name in ("Vec", "Box", "Option") and len(args) == 1:
            return self.deep_ok(args[0], visiting)
        if name in ("std::collections::BTreeMap", "Result") and len(args) == 2:
            return all(self.deep_ok(a, visiting) for a in args)
        info = self.types.get(name) if not args else None
        if info is None:
            return False
        record = info.record
        if (not record["portable"] or record["generics"] or record["lifetimes"]
                or name.startswith("std2::") or name in self.has_methods
                or internal_linkage(name)):
            return False
        if record["kind"] == "enum":
            if not info.variants:
                for v in record.get("variants", []):
                    info.variants.append(
                        (v["name"], parse_rust_type(v["rust"]) if v["rust"] else None))
            return all(vt is None or self.deep_ok(vt, visiting) for _, vt in info.variants)
        if record["kind"] == "struct":
            if not info.fields:
                for field in record["fields"]:
                    info.fields.append((field["name"], parse_rust_type(field["rust"] or ""),
                                        field["type"]))
            return all(self.deep_ok(ft, visiting) for _, ft, _ in info.fields)
        return False

    def is_deep(self, t):
        """A deep value that no simpler boundary shape carries."""
        return not self.is_plain_value(t) and self.deep_ok(t)

    def type_of(self, t):
        if t[0] == "named" and not t[2]:
            return self.types.get(t[1])
        return None

    def is_plain_value(self, t):
        if t[0] == "scalar":
            return True
        info = self.type_of(t)
        return info is not None and info.shape == "plain"

    def owned_kind(self, t):
        """For a std2 owned type with plain contents: (kind, element), the
        kind being vec, string, box or option."""
        if t[0] != "named":
            return None
        name, args = t[1], t[2]
        if name == "String" and not args:
            return ("string", ("scalar", "u8"))
        if name in ("Vec", "Box", "Option") and len(args) == 1 and \
                args[0][0] != "lifetime" and self.is_plain_value(args[0]):
            return ({"Vec": "vec", "Box": "box", "Option": "option"}[name], args[0])
        return None

    def opt_name(self, elem):
        """The C struct of an Option<elem> at the boundary."""
        return "%s_opt_%s" % (self.prefix, elem[1] if elem[0] == "scalar"
                              else symbol_name(elem[1]))

    def buf_name(self):
        return self.prefix + "_buf"

    def c_type(self, t):
        if t[0] == "scalar":
            return SCALARS[t[1]]
        return self.prefix + "_" + symbol_name(t[1])

    def cxx_type(self, t, spelled=None):
        if t[0] == "scalar":
            # The written spelling keeps char distinct from signed char; an
            # alias may be scoped where the shims can't name it unqualified.
            if spelled and all(w in BUILTIN_TYPE_WORDS for w in spelled.split()):
                return spelled
            return SCALARS[t[1]]
        return "::" + t[1]

    # -- functions --------------------------------------------------------

    def plan_function(self, fn):
        """Work out how a function crosses the boundary."""
        entry = {
            "name": fn["name"],
            "location": fn["location"],
            "kind": fn["kind"],
            "bridged": False,
            "reasons": [],
            "c_path": False,
            "c_path_reasons": [],
            "replayable": False,
            "fn": fn,
        }
        reasons = entry["reasons"]
        if fn["kind"] not in ("function", "method", "associated_function"):
            reasons.append("%s functions don't cross the boundary" % fn["kind"])
        if not fn["portable"]:
            reasons.append("not portable: " + ", ".join(
                r["kind"] for r in fn["reasons"]))
        if fn["generics"]:
            reasons.append("generic function")
        if fn["name"].startswith("std2::"):
            reasons.append("library function")
        if internal_linkage(fn["name"]):
            reasons.append("internal linkage: the port has it as a private helper")
        if reasons:
            return entry

        lifetimes = fn["lifetimes"]
        params = []
        receiver = fn.get("receiver")
        if receiver:
            m = re.fullmatch(r"&('\w+ )?(mut )?self", receiver)
            if not m:
                reasons.append("receiver '%s' doesn't cross the boundary" % receiver)
                return entry
            cls = parse_rust_type(fn["class"])
            if self.type_of(cls) is None:
                reasons.append("class %s doesn't cross the boundary" % fn["class"])
                return entry
            lifetime = m.group(1).strip() if m.group(1) else None
            params.append(self.plan_param(
                "self", ("ref", lifetime, bool(m.group(2)), cls), fn["class"],
                "borrow_mut" if m.group(2) else "borrow", reasons, receiver=True,
                explicit=lifetime is not None))
        for i, p in enumerate(fn["params"]):
            name = p["name"] or "arg%d" % i
            params.append(self.plan_param(
                name, parse_rust_type(p["rust"]), p["type"], p["passing"], reasons))
            params[-1]["cxx_type_text"] = p["type"]
        result = self.plan_result(fn["result"], reasons)
        if reasons:
            return entry

        entry["bridged"] = True
        entry["params"] = params
        entry["result"] = result
        entry["lifetimes"] = lifetimes
        entry["where"] = fn["where"]
        entry["replayable"] = all(p["replayable"] for p in params) and result["replayable"]
        sym = symbol_name(fn["name"])
        entry["shim"] = self.prefix + "_" + sym
        entry["export"] = self.prefix + "_rs_" + sym

        c_reasons = entry["c_path_reasons"]
        if receiver:
            c_reasons.append("member function")
        for p in params:
            if not p["c_path"]:
                c_reasons.append("parameter '%s' is %s" % (p["name"], p["rust"]))
        if not result["c_path"]:
            c_reasons.append("result is " + result["rust"])
        entry["c_path"] = not c_reasons

        # The boundary loses lifetimes: a returned borrow comes from the
        # parameters that share its lifetime.
        if result["shape"] == "ref" and result["lifetime"]:
            entry["result_borrows_from"] = [
                p["name"] for p in params if p.get("lifetime") == result["lifetime"]]
        return entry

    def plan_param(self, name, t, cxx_text, passing, reasons, receiver=False,
                   explicit=True):
        p = {
            "name": name,
            "rust_name": "self" if receiver else rust_ident(name),
            "cxx_name": name + "_" if receiver else name,
            "rust": rust_spelling(t),
            "type": t,
            "receiver": receiver,
            "explicit_receiver": explicit,
            "replayable": True,
            "c_path": False,
        }
        if t[0] == "scalar" and passing == "copy":
            p["shape"] = "scalar"
            p["c_path"] = True
            p["cxx_spelled"] = cxx_pointee_spelling(cxx_text)
            return p
        if self.is_plain_value(t) and passing == "copy":
            p["shape"] = "value"
            p["c_path"] = self.type_of(t).scalar_only
            return p
        # Owned library values cross as copies of their contents: Vec and
        # String as pointer and length, Box as its value, Option as a
        # tagged struct. A shared borrow of a Vec or String is copied in.
        owned = self.owned_kind(t)
        if owned and passing in ("move", "copy"):
            p.update(shape="owned", owned=owned[0], elem=owned[1], by_ref=False,
                     mutable=False, cxx_owned=cxx_pointee_spelling(cxx_text))
            return p
        if t[0] == "ref" and not t[2] and not receiver:
            owned = self.owned_kind(t[3])
            if t[3] == ("named", "str", []):
                owned = ("str", ("scalar", "u8"))
            if owned and owned[0] in ("vec", "string", "str"):
                p.update(shape="owned", owned=owned[0], elem=owned[1],
                         by_ref=owned[0] != "str", mutable=False, lifetime=t[1],
                         cxx_owned=cxx_pointee_spelling(cxx_text))
                return p
        # A borrow of a scratch type isn't passed: each side of the boundary
        # uses a value of its own, which the callee overwrites before reading.
        if (not receiver and t[0] == "ref" and t[3][0] == "named" and not t[3][2]
                and t[3][1] in self.scratch):
            info = self.types.get(t[3][1])
            if info is None or info.shape != "deep" or info.record["kind"] != "struct":
                reasons.append("scratch type %s isn't a struct whose fields cross by value"
                               % t[3][1])
                p["shape"] = None
                return p
            p.update(shape="scratch", deep=t[3], lifetime=t[1], mutable=t[2])
            return p
        if t[0] == "ref" and passing in ("borrow", "borrow_mut") or receiver:
            inner = t[3]
            p["lifetime"] = t[1]
            p["mutable"] = t[2]
            if inner[0] == "slice":
                elem = inner[1]
                if self.is_plain_value(elem):
                    p["shape"] = "slice"
                    p["elem"] = elem
                    p["cxx_spelled"] = cxx_pointee_spelling(cxx_text)
                    p["c_path"] = elem == ("scalar", "u8")
                    return p
            elif self.is_plain_value(inner):
                p["shape"] = "ref"
                p["cxx_spelled"] = None if receiver else cxx_pointee_spelling(cxx_text)
                p["c_path"] = t[2] and inner[0] == "scalar"
                return p
            elif self.type_of(inner) is not None and self.type_of(inner).shape == "opaque":
                p["shape"] = "ref"
                p["replayable"] = False
                return p
        # Deep values cross as their encoding: by value and by shared borrow
        # as input bytes; by mutable borrow also as output bytes, which
        # replace the caller's value after the call.
        if not receiver:
            if passing in ("move", "copy") and self.is_deep(t):
                p.update(shape="deep", deep=t, mode="in")
                return p
            if t[0] == "ref" and self.is_deep(t[3]):
                p.update(shape="deep", deep=t[3], lifetime=t[1], mutable=t[2],
                         mode="inout" if t[2] else "ref")
                return p
        reasons.append("parameter '%s' (%s, %s) doesn't cross the boundary"
                       % (name, rust_spelling(t), passing))
        p["shape"] = None
        return p

    def plan_result(self, result, reasons):
        t = parse_rust_type(result["rust"]) if result["type"] is not None else ("other", "Self")
        r = {"rust": rust_spelling(t), "type": t, "replayable": True, "c_path": False,
             "lifetime": None}
        if t[0] == "unit":
            r["shape"] = "unit"
            r["c_path"] = True
        elif t[0] == "scalar":
            r["shape"] = "scalar"
            r["c_path"] = True
        elif self.is_plain_value(t):
            r["shape"] = "value"
            r["c_path"] = self.type_of(t).scalar_only
        elif self.owned_kind(t):
            kind, elem = self.owned_kind(t)
            r.update(shape="owned", owned=kind, elem=elem, mutable=False,
                     cxx_owned=cxx_pointee_spelling(result["type"]))
        elif t[0] == "ref" and (self.is_plain_value(t[3]) or (
                self.type_of(t[3]) is not None and self.type_of(t[3]).shape == "opaque")):
            r["shape"] = "ref"
            r["lifetime"] = t[1]
            r["mutable"] = t[2]
            r["replayable"] = self.is_plain_value(t[3])
        elif self.is_deep(t):
            r["shape"] = "deep"
            r["deep"] = t
        else:
            reasons.append("result %s doesn't cross the boundary" % r["rust"])
            r["shape"] = None
        return r

    # -- output -----------------------------------------------------------

    def bridged(self):
        return [e for e in self.entries if e["bridged"]]

    def boundary_types(self):
        """Types used by bridged functions, with the plain types they contain,
        in an order where each comes after the types it contains."""
        order = []
        seen = set()

        def visit(name):
            if name in seen or name not in self.types:
                return
            seen.add(name)
            info = self.types[name]
            for _, t, _ in info.fields:
                elem = t[1] if t[0] == "array" else t
                if elem[0] == "named" and info.shape == "plain":
                    visit(elem[1])
                elif info.shape == "deep":
                    visit_type(t)
            if info.shape == "deep":
                for _, vt in info.variants:
                    if vt is not None:
                        visit_type(vt)
            order.append(info)

        def visit_type(t):
            while t[0] in ("ref", "slice", "array"):
                t = t[3] if t[0] == "ref" else t[1]
            if t[0] == "named":
                visit(t[1])
                for arg in t[2]:
                    if arg[0] != "lifetime":
                        visit_type(arg)

        for e in self.bridged():
            for p in e["params"]:
                visit_type(p["type"])
            visit_type(e["result"]["type"])
        return order

    def write(self, out):
        os.makedirs(os.path.join(out, "cxx"), exist_ok=True)
        os.makedirs(os.path.join(out, "rust", "src", "bin"), exist_ok=True)
        files = {
            "kit.json": self.kit_json(),
            "cxx/safecxx_kit.h": self.c_header(),
            "cxx/safecxx_kit.cpp": self.cxx_shims(),
            "cxx/safecxx_kit_forward.cpp": self.cxx_forwarders(),
            "rust/Cargo.toml": self.cargo_toml(),
            "rust/build.rs": BUILD_RS,
            "rust/src/lib.rs": self.rust_lib(),
            "rust/src/types.rs": self.rust_types(),
            "rust/src/ffi.rs": self.rust_ffi(),
            "rust/src/cxx.rs": self.rust_cxx(),
            "rust/src/port.rs": self.rust_port(),
            "rust/src/exports.rs": self.rust_exports(),
            "rust/src/json.rs": JSON_RS,
            "rust/src/kit.rs": KIT_RS,
            "rust/src/wire.rs": WIRE_RS,
            "rust/src/replay.rs": self.rust_replay(),
            "rust/src/bin/replay.rs": REPLAY_BIN_RS.replace("crate_root", self.prefix + "_port"),
        }
        for path, text in files.items():
            full = os.path.join(out, path)
            # The port holds hand-written bodies: it is generated once.
            if path == "rust/src/port.rs" and os.path.exists(full):
                print("kept %s (delete it to regenerate the stubs)" % full)
                continue
            with open(full, "w") as f:
                f.write(text)

    # kit.json

    def kit_json(self):
        functions = []
        for e in self.entries:
            item = {
                "name": e["name"],
                "location": e["location"],
                "bridged": e["bridged"],
                "reasons": e["reasons"],
            }
            if e["fn"].get("arithmetic"):
                item["arithmetic"] = e["fn"]["arithmetic"]
            if e["bridged"]:
                item["shim"] = e["shim"]
                item["export"] = e["export"]
                item["c_path"] = e["c_path"]
                item["c_path_reasons"] = e["c_path_reasons"]
                item["replayable"] = e["replayable"]
                item["params"] = [
                    {"name": p["name"], "rust": p["rust"], "boundary": "(scratch: not passed)" if p["shape"] == "scratch"
                     else self.c_params_text(p)}
                    for p in e["params"]]
                item["result"] = {"rust": e["result"]["rust"],
                                  "boundary": self.c_result(e["result"])}
                if "result_borrows_from" in e:
                    item["result_borrows_from"] = e["result_borrows_from"]
            functions.append(item)
        types = []
        for info in self.types.values():
            types.append({
                "name": info.name,
                "boundary": info.shape,
                "c_name": self.prefix + "_" + symbol_name(info.name) if info.shape else None,
                "reasons": info.reasons,
            })
        return json.dumps({"version": 1, "functions": functions, "types": types},
                          indent=2) + "\n"

    # C header

    def c_params(self, p):
        """The C parameters for one boundary parameter: (C type, name)."""
        t = p["type"]
        name = p["cxx_name"]
        if p["shape"] == "scalar":
            return [(SCALARS[t[1]], name)]
        if p["shape"] == "value":
            return [(self.c_type(t), name)]
        if p["shape"] == "scratch":
            return []
        if p["shape"] == "deep":
            out = [("const uint8_t*", name + "_ptr"), ("size_t", name + "_len")]
            if p["mode"] == "inout":
                out.append((self.buf_name() + "*", name + "_out"))
            return out
        if p["shape"] == "owned":
            kind = p["owned"]
            if kind == "vec":
                return [("const " + self.c_type(p["elem"]) + "*", name + "_ptr"),
                        ("size_t", name + "_len")]
            if kind in ("string", "str"):
                return [("const char*", name + "_ptr"), ("size_t", name + "_len")]
            if kind == "box":
                return [(self.c_type(p["elem"]), name)]
            return [(self.opt_name(p["elem"]), name)]
        const = "" if p["mutable"] else "const "
        if p["shape"] == "slice":
            return [(const + self.c_type(p["elem"]) + "*", name + "_ptr"),
                    ("size_t", name + "_len")]
        return [(const + self.c_type(t[3]) + "*", name)]

    def c_params_text(self, p):
        return ", ".join(ct + " " + n for ct, n in self.c_params(p))

    def c_result(self, r):
        t = r["type"]
        if r["shape"] == "unit":
            return "void"
        if r["shape"] in ("scalar", "value"):
            return self.c_type(t)
        if r["shape"] == "deep":
            return self.buf_name()
        if r["shape"] == "owned":
            if r["owned"] in ("vec", "string"):
                return self.buf_name()
            if r["owned"] == "box":
                return self.c_type(r["elem"])
            return self.opt_name(r["elem"])
        return ("" if r["mutable"] else "const ") + self.c_type(t[3]) + "*"

    def owned_uses(self):
        """Whether any function returns a buffer, and the element types of
        the Options at the boundary."""
        uses_buf = False
        options = []
        for e in self.bridged():
            for x in e["params"] + [e["result"]]:
                if x["shape"] == "deep":
                    uses_buf = True
                if x["shape"] != "owned":
                    continue
                if x["owned"] in ("vec", "string") and x is e["result"]:
                    uses_buf = True
                if x["owned"] == "option" and x["elem"] not in options:
                    options.append(x["elem"])
        return uses_buf, options

    def owned_c_structs(self, value_type):
        """The structs that carry owned values: a buffer for a returned Vec
        or String (malloc'd by the side that returns it, freed with free()
        by the receiver), and one tagged struct per Option."""
        uses_buf, options = self.owned_uses()
        out = []
        if uses_buf:
            out.append("/* A returned Vec or String: malloc'd elements (bytes for a String),")
            out.append("   or a deep value's encoding; freed with free() by the receiver. */")
            out.append("typedef struct %s { void* ptr; size_t len; } %s;"
                       % (self.buf_name(), self.buf_name()))
        for elem in options:
            out.append("typedef struct %s { bool some; %s value; } %s;"
                       % (self.opt_name(elem), value_type(elem), self.opt_name(elem)))
        if out:
            out.append("")
        return out

    def c_signature(self, e, symbol):
        params = [self.c_params_text(p) for p in e["params"] if self.c_params(p)]
        return "%s %s(%s)" % (self.c_result(e["result"]), symbol,
                              ", ".join(params) or "void")

    def c_header(self):
        guard = self.prefix.upper() + "_SAFECXX_KIT_H"
        out = [
            "/* Generated by safecxx_adapter_kit.py from Safe C++ port reports. */",
            "#ifndef " + guard,
            "#define " + guard,
            "",
            "#include <stdbool.h>",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "",
            "#ifdef __cplusplus",
            'extern "C" {',
            "#endif",
            "",
        ]
        for info in self.boundary_types():
            c_name = self.prefix + "_" + symbol_name(info.name)
            if info.shape == "plain":
                out.append("/* %s */" % info.name)
                out.append("typedef struct %s {" % c_name)
                for fname, t, _ in info.fields:
                    if t[0] == "array":
                        out.append("  %s %s[%d];" % (self.c_type(t[1]), fname, t[2]))
                    else:
                        out.append("  %s %s;" % (self.c_type(t), fname))
                out.append("} %s;" % c_name)
            elif info.shape == "opaque":
                out.append("/* %s, used only through pointers. */" % info.name)
                out.append("typedef struct %s %s;" % (c_name, c_name))
            else:
                # Deep values cross as their encoding; C sees only bytes.
                continue
            out.append("")
        out += self.owned_c_structs(self.c_type)
        for e in self.bridged():
            out.append("/* %s */" % e["name"])
            out.append(self.c_signature(e, e["shim"]) + ";")
        out.append("")
        out.append("/* The Rust port, with the same signatures. */")
        for e in self.bridged():
            out.append(self.c_signature(e, e["export"]) + ";")
        out += ["", "#ifdef __cplusplus", "}", "#endif", "", "#endif", ""]
        return "\n".join(out)

    # C++ shims

    def cxx_param_decls(self, p):
        t = p["type"]
        name = p["cxx_name"]
        if p["shape"] == "scalar":
            return [SCALARS[t[1]] + " " + name]
        if p["shape"] == "value":
            return [self.cxx_type(t) + " " + name]
        if p["shape"] in ("deep", "scratch"):
            return [ct + " " + n for ct, n in self.c_params(p)]
        if p["shape"] == "owned":
            kind = p["owned"]
            if kind == "vec":
                return ["const " + self.cxx_type(p["elem"]) + "* " + name + "_ptr",
                        "size_t " + name + "_len"]
            if kind in ("string", "str"):
                return ["const char* " + name + "_ptr", "size_t " + name + "_len"]
            if kind == "box":
                return [self.cxx_type(p["elem"]) + " " + name]
            return [self.opt_name(p["elem"]) + " " + name]
        const = "" if p["mutable"] else "const "
        if p["shape"] == "slice":
            return [const + self.cxx_type(p["elem"], p["cxx_spelled"]) + "* " + name + "_ptr",
                    "size_t " + name + "_len"]
        return [const + self.cxx_type(t[3], p.get("cxx_spelled")) + "* " + name]

    def cxx_owned_value(self, p):
        """The C++ expression that makes an owned value from a shim's
        parameters."""
        name = p["cxx_name"]
        kind = p["owned"]
        if kind == "vec":
            return "safecxx_kit::vector_in<%s>(%s_ptr, %s_len)" % (p["cxx_owned"], name, name)
        if kind in ("string", "str"):
            return "safecxx_kit::string_in<%s>(%s_ptr, %s_len)" % (p["cxx_owned"], name, name)
        if kind == "box":
            return "%s(%s)" % (p["cxx_owned"], name)
        return "safecxx_kit::optional_in<%s>(%s)" % (p["cxx_owned"], name)

    def cxx_pre(self, p):
        """Statements before the call: a borrowed Vec or String is copied
        into a local."""
        if p["shape"] == "owned" and p["by_ref"]:
            return ["%s %s_copy = %s;" % (p["cxx_owned"], p["cxx_name"], self.cxx_owned_value(p))]
        if p["shape"] == "deep":
            n = p["cxx_name"]
            return ["%s %s_val = skit_dec_%s(%s_ptr, %s_len);"
                    % (self.cxx_deep_type(p["deep"]), n, self.deep_id(p["deep"]), n, n)]
        if p["shape"] == "scratch":
            return ["%s %s_val {};" % (self.cxx_deep_type(p["deep"]), p["cxx_name"])]
        return []

    def cxx_post(self, p):
        """Statements after the call: a deep value borrowed mutably is
        encoded back for the caller."""
        if p["shape"] == "deep" and p["mode"] == "inout":
            n = p["cxx_name"]
            return ["*%s_out = skit_enc_%s(%s_val);" % (n, self.deep_id(p["deep"]), n)]
        return []

    def cxx_argument(self, p):
        """The C++ expression that passes a shim parameter to the function."""
        name = p["cxx_name"]
        if p["shape"] in ("scalar", "value"):
            return name
        if p["shape"] == "deep":
            return {"in": "rel %s_val", "ref": "%s_val", "inout": "^%s_val"}[p["mode"]] % name
        if p["shape"] == "scratch":
            return ("^%s_val" if p["mutable"] else "%s_val") % name
        if p["shape"] == "owned":
            return name + "_copy" if p["by_ref"] else self.cxx_owned_value(p)
        if p["shape"] == "slice":
            obj = "*__slice_pointer(%s_ptr, %s_len)" % (name, name)
        else:
            obj = "*" + name
        return ("^" + obj) if p["mutable"] else obj

    def cxx_result_type(self, r):
        t = r["type"]
        if r["shape"] == "unit":
            return "void"
        if r["shape"] == "scalar":
            return SCALARS[t[1]]
        if r["shape"] == "value":
            return self.cxx_type(t)
        if r["shape"] == "deep":
            return self.buf_name()
        if r["shape"] == "owned":
            if r["owned"] in ("vec", "string"):
                return self.buf_name()
            if r["owned"] == "box":
                return self.cxx_type(r["elem"])
            return self.opt_name(r["elem"])
        return ("" if r["mutable"] else "const ") + self.cxx_type(t[3]) + "*"

    def cxx_owned_result(self, r, call):
        """The shim's C result from the C++ function's owned result."""
        kind = r["owned"]
        if kind == "vec":
            return "safecxx_kit::vector_out(%s)" % call
        if kind == "string":
            return "safecxx_kit::string_out(%s)" % call
        if kind == "box":
            return "(%s).into_inner()" % call
        return "safecxx_kit::optional_out<%s>(%s)" % (self.opt_name(r["elem"]), call)

    def cxx_support(self):
        """C++ that converts owned values to and from their C forms, used by
        the shims and the forwarders; it follows '#feature on safety'."""
        uses_buf, options = self.owned_uses()
        needed = any(x["shape"] in ("owned", "deep") for e in self.bridged()
                     for x in e["params"] + [e["result"]])
        if not needed:
            return []
        out = self.owned_c_structs(lambda t: self.cxx_type(t))
        if not uses_buf:
            # vector_out and string_out still name the buffer.
            out += ["struct %s { void* ptr; size_t len; };" % self.buf_name(), ""]
        buf = self.buf_name()
        out += [
            "namespace safecxx_kit {",
            "template<class V, class E>",
            "V vector_in(const E* p, size_t n) {",
            "  V v {};",
            "  for (size_t i = 0; i < n; ++i) mut v.push_back((typename V::value_type)p[i]);",
            "  return v;",
            "}",
            "template<class V>",
            "%s vector_out(V v) {" % buf,
            "  const [typename V::value_type; dyn]^ s = v.slice();",
            "  size_t n = (*s)~length;",
            "  void* out = std::malloc(n * sizeof(typename V::value_type) + 1);",
            "  std::memcpy(out, (*s)~as_pointer, n * sizeof(typename V::value_type));",
            "  return %s { out, n };" % buf,
            "}",
            "template<class V>",
            "V vector_take(%s b) {" % buf,
            "  V v = vector_in<V>((const typename V::value_type*)b.ptr, b.len);",
            "  std::free(b.ptr);",
            "  return v;",
            "}",
            "template<class S>",
            "S string_in(const char* p, size_t n) {",
            "  return S(*__slice_pointer(p, n));",
            "}",
            "template<class S>",
            "%s string_out(S s) {" % buf,
            "  const [char; dyn]^ sl = s.slice();",
            "  size_t n = (*sl)~length;",
            "  void* out = std::malloc(n + 1);",
            "  std::memcpy(out, (*sl)~as_pointer, n);",
            "  return %s { out, n };" % buf,
            "}",
            "template<class S>",
            "S string_take(%s b) {" % buf,
            "  S s = string_in<S>((const char*)b.ptr, b.len);",
            "  std::free(b.ptr);",
            "  return s;",
            "}",
            "template<class O, class C>",
            "O optional_in(C c) {",
            "  if (c.some) return .some(c.value);",
            "  return .none;",
            "}",
            "template<class C, class O>",
            "C optional_out(O o) {",
            "  C r {};",
            "  if (o.is_some()) { r.some = true; r.value = o.unwrap(); }",
            "  return r;",
            "}",
            "} // namespace safecxx_kit",
            "",
        ]
        return out + self.cxx_wire()

    # Deep values: an encoding of their contents.
    #
    # Little-endian: bool and integers in their width, floats as their bits,
    # lengths as u64, a String as its length and UTF-8 bytes, a Vec as its
    # length and elements, a Box as its value, a BTreeMap as its length and
    # key-value pairs in order, a choice (Option and Result too) as a u32
    # alternative index and its payload, a struct as its fields in order.
    # Option's alternatives are None and Some; Result's are Ok and Err.

    def deep_id(self, t):
        return re.sub(r"\W", "_", rust_spelling(t).replace("::", "__"))

    def cxx_deep_type(self, t):
        """The C++ spelling of a deep value's type."""
        if t[0] == "scalar":
            return SCALARS[t[1]]
        name, args = t[1], [self.cxx_deep_type(a) for a in t[2]]
        if name == "String":
            return "std2::string"
        lib = {"Vec": "std2::vector", "Box": "std2::box", "Option": "std2::optional",
               "Result": "std2::expected", "std::collections::BTreeMap": "std2::map"}
        if name in lib:
            return "%s<%s>" % (lib[name], ", ".join(args))
        return "::" + name

    def rust_path(self, t):
        """A Rust spelling of `t` usable anywhere in the crate: the module's
        own types are named through crate::types."""
        if t[0] == "named":
            if t[1] in self.types:
                return "crate::types::" + t[1]
            if t[2]:
                return "%s<%s>" % (t[1], ", ".join(
                    a[1] if a[0] == "lifetime" else self.rust_path(a) for a in t[2]))
            return t[1]
        if t[0] == "ref":
            lt = t[1] + " " if t[1] else ""
            return "&" + lt + ("mut " if t[2] else "") + self.rust_path(t[3])
        if t[0] == "slice":
            return "[" + self.rust_path(t[1]) + "]"
        return rust_spelling(t)

    def deep_variants(self, t):
        """A choice's alternatives as (C++ name, Rust name, payload type)."""
        if t[1] == "Option":
            return [("none", "None", None), ("some", "Some", t[2][0])]
        if t[1] == "Result":
            return [("ok", "Ok", t[2][0]), ("err", "Err", t[2][1])]
        info = self.types[t[1]]
        return [(n, rust_variant_name(n), vt) for n, vt in info.variants]

    def deep_kind(self, t):
        if t[0] == "scalar":
            return "scalar"
        name = t[1]
        if name == "String":
            return "string"
        if name in ("Vec", "Box"):
            return name.lower()
        if name in ("Option", "Result"):
            return "choice"
        if name == "std::collections::BTreeMap":
            return "map"
        return "choice" if self.types[name].record["kind"] == "enum" else "struct"

    def deep_children(self, t):
        kind = self.deep_kind(t)
        if kind == "scalar" or kind == "string":
            return []
        if kind in ("vec", "box", "map"):
            return list(t[2])
        if kind == "choice":
            return [vt for _, _, vt in self.deep_variants(t) if vt is not None]
        return [ft for _, ft, _ in self.types[t[1]].fields]

    def deep_types(self):
        """Every deep type the boundary needs, the boundary's own and those
        inside them, each once."""
        order = []
        seen = set()

        def visit(t):
            key = self.deep_id(t)
            if key in seen:
                return
            seen.add(key)
            order.append(t)
            for child in self.deep_children(t):
                visit(child)

        for e in self.bridged():
            for x in e["params"] + [e["result"]]:
                if x["shape"] == "deep":
                    visit(x["deep"])
        return order

    def cxx_wire(self):
        """C++ that encodes and decodes the deep values. The functions are
        static, so the shims and the forwarders each have their own copy,
        and aren't 'safe': scalars cross as their bits."""
        types = self.deep_types()
        if not types:
            return []
        buf = self.buf_name()
        out = [
            "// Deep values (see the encoding in safecxx_adapter_kit.py).",
            "static void skit_w_bits(std2::vector<uint8_t>^ out, uint64_t bits, int n) {",
            "  for (int k = 0; k < n; ++k) out.push_back((uint8_t)(bits >> (8 * k)));",
            "}",
            "static uint64_t skit_r_bits(const [uint8_t; dyn]^ in, size_t^ pos, int n) {",
            "  uint64_t bits = 0;",
            "  for (int k = 0; k < n; ++k) bits |= (uint64_t)(*in)[*pos + k] << (8 * k);",
            "  *pos += n;",
            "  return bits;",
            "}",
        ]
        for t in types:
            cxx, i = self.cxx_deep_type(t), self.deep_id(t)
            out.append("static void skit_w_%s(const %s^ v, std2::vector<uint8_t>^ out);" % (i, cxx))
            out.append("static %s skit_r_%s(const [uint8_t; dyn]^ in, size_t^ pos);" % (cxx, i))
        out.append("")
        widths = {"bool": 1, "i8": 1, "u8": 1, "i16": 2, "u16": 2, "i32": 4, "u32": 4,
                  "f32": 4, "i64": 8, "u64": 8, "f64": 8}
        for t in types:
            cxx, i, kind = self.cxx_deep_type(t), self.deep_id(t), self.deep_kind(t)
            w = "static void skit_w_%s(const %s^ v, std2::vector<uint8_t>^ out) {" % (i, cxx)
            r = "static %s skit_r_%s(const [uint8_t; dyn]^ in, size_t^ pos) {" % (cxx, i)
            if kind == "scalar":
                n = widths[t[1]]
                if t[1] == "f64":
                    put, get = "std::bit_cast<uint64_t>(*v)", "std::bit_cast<double>(bits)"
                elif t[1] == "f32":
                    put, get = "std::bit_cast<uint32_t>(*v)", "std::bit_cast<float>((uint32_t)bits)"
                elif t[1] == "bool":
                    put, get = "(*v ? 1 : 0)", "bits != 0"
                elif t[1].startswith("i"):
                    put = "(uint64_t)(int64_t)*v"
                    get = "(%s)(u%s)bits" % (cxx, cxx)
                else:
                    put, get = "(uint64_t)*v", "(%s)bits" % cxx
                out += [w, "  skit_w_bits(out, %s, %d);" % (put, n), "}",
                        r, "  uint64_t bits = skit_r_bits(in, pos, %d);" % n,
                        "  return %s;" % get, "}"]
            elif kind == "string":
                out += [w,
                        "  const [char; dyn]^ s = v.slice();",
                        "  size_t n = (*s)~length;",
                        "  skit_w_bits(out, n, 8);",
                        "  for (size_t k = 0; k < n; ++k) out.push_back((uint8_t)(*s)[k]);",
                        "}",
                        r,
                        "  size_t n = (size_t)skit_r_bits(in, pos, 8);",
                        "  if (n != 0) (void)(*in)[*pos + n - 1];",
                        "  std2::string s(*__slice_pointer((const char*)(*in)~as_pointer + *pos, n));",
                        "  *pos += n;",
                        "  return rel s;",
                        "}"]
            elif kind == "vec":
                e = self.deep_id(t[2][0])
                out += [w,
                        "  size_t n = v.size();",
                        "  skit_w_bits(out, n, 8);",
                        "  for (size_t k = 0; k < n; ++k) skit_w_%s((*v)[k], out);" % e,
                        "}",
                        r,
                        "  size_t n = (size_t)skit_r_bits(in, pos, 8);",
                        "  %s v {};" % cxx,
                        "  for (size_t k = 0; k < n; ++k) mut v.push_back(skit_r_%s(in, pos));" % e,
                        "  return rel v;",
                        "}"]
            elif kind == "box":
                e = self.deep_id(t[2][0])
                out += [w, "  skit_w_%s(v.borrow(), out);" % e, "}",
                        r, "  return %s(skit_r_%s(in, pos));" % (cxx, e), "}"]
            elif kind == "map":
                k, val = self.deep_id(t[2][0]), self.deep_id(t[2][1])
                kc, vc = self.cxx_deep_type(t[2][0]), self.cxx_deep_type(t[2][1])
                out += [w,
                        "  skit_w_bits(out, v.size(), 8);",
                        "  for (const std2::map_entry<%s, %s>^ e : v.iter()) {" % (kc, vc),
                        "    skit_w_%s(e.key, out);" % k,
                        "    skit_w_%s(e.value, out);" % val,
                        "  }",
                        "}",
                        r,
                        "  size_t n = (size_t)skit_r_bits(in, pos, 8);",
                        "  %s m {};" % cxx,
                        "  for (size_t j = 0; j < n; ++j) {",
                        "    %s k = skit_r_%s(in, pos);" % (kc, k),
                        "    %s val = skit_r_%s(in, pos);" % (vc, val),
                        "    mut m.insert(rel k, rel val);",
                        "  }",
                        "  return rel m;",
                        "}"]
            elif kind == "choice":
                variants = self.deep_variants(t)
                # A match arm is one expression, so each alternative with a
                # payload has a helper that writes its index and payload.
                for n, (alt, _, vt) in enumerate(variants):
                    if vt is not None:
                        out += ["static void skit_wv_%s_%d(const %s^ x, std2::vector<uint8_t>^ out) {"
                                % (i, n, self.cxx_deep_type(vt)),
                                "  skit_w_bits(out, %d, 4);" % n,
                                "  skit_w_%s(x, out);" % self.deep_id(vt),
                                "}"]
                out += [w, "  match(*v) {"]
                for n, (alt, _, vt) in enumerate(variants):
                    if vt is None:
                        out.append("    .%s => skit_w_bits(out, %d, 4);" % (alt, n))
                    else:
                        out.append("    .%s(x) => skit_wv_%s_%d(x, out);" % (alt, i, n))
                out += ["  };", "}", r, "  uint64_t tag = skit_r_bits(in, pos, 4);"]
                for n, (alt, _, vt) in enumerate(variants):
                    if vt is None:
                        out.append("  if (tag == %d) return .%s;" % (n, alt))
                    else:
                        out.append("  if (tag == %d) return .%s(skit_r_%s(in, pos));"
                                   % (n, alt, self.deep_id(vt)))
                out += ["  std::abort();", "}"]
            else:
                fields = self.types[t[1]].fields
                out.append(w)
                for fname, ft, _ in fields:
                    out.append("  skit_w_%s((*v).%s, out);" % (self.deep_id(ft), fname))
                out.append("}")
                out.append(r)
                out.append("  return %s { %s };" % (cxx, ", ".join(
                    "skit_r_%s(in, pos)" % self.deep_id(ft) for _, ft, _ in fields)))
                out.append("}")
        out.append("")
        for t in types:
            cxx, i = self.cxx_deep_type(t), self.deep_id(t)
            out += [
                "static %s skit_enc_%s(const %s^ v) {" % (buf, i, cxx),
                "  std2::vector<uint8_t> w {};",
                "  skit_w_%s(v, ^w);" % i,
                "  return safecxx_kit::vector_out(rel w);",
                "}",
                "static %s skit_dec_%s(const uint8_t* p, size_t n) {" % (cxx, i),
                "  size_t pos = 0;",
                "  return skit_r_%s(*__slice_pointer(p, n), ^pos);" % i,
                "}",
            ]
        out.append("")
        return out

    def cxx_call(self, e):
        fn = e["fn"]
        params = e["params"]
        args = [self.cxx_argument(p) for p in params if not p["receiver"]]
        if params and params[0]["receiver"]:
            recv = params[0]
            method = fn["name"].rsplit("::", 1)[1]
            if recv["explicit_receiver"]:
                obj = "(%s)" % self.cxx_argument(recv)
                call = "%s.%s(%s)" % (obj, method, ", ".join(args))
            else:
                call = "%s->%s(%s)" % (recv["cxx_name"], method, ", ".join(args))
        else:
            call = "::%s(%s)" % (fn["name"], ", ".join(args))
        if e["result"]["shape"] == "ref":
            call = "&*" + call
        elif e["result"]["shape"] == "owned":
            call = self.cxx_owned_result(e["result"], call)
        elif e["result"]["shape"] == "deep":
            call = "skit_enc_%s(%s)" % (self.deep_id(e["result"]["deep"]), call)
        return call

    # The recording code appends to a `std::string* o`: in code with the
    # safety feature, passing a std::string& would need 'mut'.

    def json_put(self, t, expr, depth=0):
        """C++ statements appending the JSON of `expr`, of parsed type `t`."""
        if t[0] == "scalar":
            return "skit_put(o, (%s)(%s));" % (SCALARS[t[1]], expr)
        if t[0] == "array":
            i = "i%d" % depth
            return ('skit_raw(o, "["); for (size_t %s = 0; %s < %d; ++%s) '
                    '{ if (%s) skit_raw(o, ","); %s } skit_raw(o, "]");'
                    % (i, i, t[2], i, i, self.json_put(t[1], "(%s)[%s]" % (expr, i), depth + 1)))
        return "skit_put_%s(o, %s);" % (symbol_name(t[1]), expr)

    def json_put_owned(self, x, ptr, length, value):
        """C++ statements appending an owned value: a Vec's elements and a
        String's bytes from `ptr` and `length`, a Box's or an Option's
        payload from `value` (an Option's C struct)."""
        kind = x["owned"]
        if kind == "vec" and is_byte(x["elem"]):
            return "skit_put_hex(o, %s, %s);" % (ptr, length)
        if kind == "vec":
            return ('skit_raw(o, "["); for (size_t n = 0; n < %s; ++n) '
                    '{ if (n) skit_raw(o, ","); %s } skit_raw(o, "]");'
                    % (length, self.json_put(x["elem"], "((const %s*)%s)[n]"
                                             % (self.cxx_type(x["elem"]), ptr))))
        if kind in ("string", "str"):
            return "skit_put_string(o, (const char*)%s, %s);" % (ptr, length)
        if kind == "box":
            return self.json_put(x["elem"], value)
        return ('if (%s.some) { %s } else { skit_raw(o, "null"); }'
                % (value, self.json_put(x["elem"], value + ".value")))

    def cxx_record_value(self, p):
        """C++ statements appending a parameter's current value."""
        name = p["cxx_name"]
        if p["shape"] in ("scalar", "value"):
            return self.json_put(p["type"], name)
        if p["shape"] == "deep":
            return "skit_put_hex(o, %s_ptr, %s_len);" % (name, name)
        if p["shape"] == "scratch":
            return self.cxx_literal("null")
        if p["shape"] == "owned":
            return self.json_put_owned(p, name + "_ptr", name + "_len", name)
        if p["shape"] == "slice" and is_byte(p["elem"]):
            return "skit_put_hex(o, %s_ptr, %s_len);" % (name, name)
        if p["shape"] == "slice":
            return ('skit_raw(o, "["); for (size_t n = 0; n < %s_len; ++n) '
                    '{ if (n) skit_raw(o, ","); %s } skit_raw(o, "]");'
                    % (name, self.json_put(p["elem"], "%s_ptr[n]" % name)))
        return self.json_put(p["type"][3], "*" + name)

    @staticmethod
    def cxx_literal(text):
        return 'skit_raw(o, "%s");' % text.replace("\\", "\\\\").replace('"', '\\"')

    def cxx_shims(self):
        out = [
            "// Generated by safecxx_adapter_kit.py from Safe C++ port reports.",
            "// extern \"C\" shims over the C++ functions. With SAFECXX_KIT_RECORD",
            "// defined, each call through a shim whose arguments can be replayed",
            "// appends a JSON line to the file named by $SAFECXX_KIT_RECORD.",
            "#include <bit>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <cstdlib>",
            "#include <cstring>",
            "#include <cmath>",
            "#include <string>",
        ]
        for inc in self.includes:
            out.append('#include "%s"' % inc)
        out.append("")

        # Layout checks: the C header's structs mirror the C++ ones.
        out.append("namespace %s_layout {" % self.prefix)
        for info in self.boundary_types():
            if info.shape != "plain":
                continue
            c_name = symbol_name(info.name)
            out.append("struct %s {" % c_name)
            for fname, t, _ in info.fields:
                if t[0] == "array":
                    out.append("  %s %s[%d];" % (self.c_layout_type(t[1]), fname, t[2]))
                else:
                    out.append("  %s %s;" % (self.c_layout_type(t), fname))
            out.append("};")
            out.append("static_assert(sizeof(::%s) == sizeof(%s) && alignof(::%s) == alignof(%s),"
                       % (info.name, c_name, info.name, c_name))
            out.append('              "%s differs from its C mirror");' % info.name)
            for fname, _, _ in info.fields:
                out.append('static_assert(offsetof(::%s, %s) == offsetof(%s, %s), "%s::%s");'
                           % (info.name, fname, c_name, fname, info.name, fname))
        out += ["}", ""]

        # The JSON writers are ordinary C++, before this file turns on the
        # safety feature.
        out += [
            "#ifdef SAFECXX_KIT_RECORD",
            "namespace {",
            "void skit_raw(std::string* o, const char* text) { *o += text; }",
            "void skit_put(std::string* o, bool v) { *o += v ? \"true\" : \"false\"; }",
        ]
        for c in ("int8_t", "int16_t", "int32_t", "int64_t"):
            out.append("void skit_put(std::string* o, %s v) { *o += std::to_string((long long)v); }" % c)
        for c in ("uint8_t", "uint16_t", "uint32_t", "uint64_t"):
            out.append("void skit_put(std::string* o, %s v) { *o += std::to_string((unsigned long long)v); }" % c)
        out += [
            "void skit_put(std::string* o, double v) {",
            "  if (std::isnan(v)) { *o += \"\\\"nan\\\"\"; return; }",
            "  if (std::isinf(v)) { *o += v > 0 ? \"\\\"inf\\\"\" : \"\\\"-inf\\\"\"; return; }",
            "  char buf[40];",
            "  std::snprintf(buf, sizeof buf, \"%.17g\", v);",
            "  *o += buf;",
            "}",
            "void skit_put(std::string* o, float v) { skit_put(o, (double)v); }",
            "void skit_put_string(std::string* o, const char* p, size_t n) {",
            "  *o += '\"';",
            "  for (size_t i = 0; i < n; ++i) {",
            "    unsigned char c = (unsigned char)p[i];",
            "    if (c == '\"' || c == '\\\\') { *o += '\\\\'; *o += (char)c; }",
            "    else if (c < 0x20) {",
            "      char esc[8];",
            "      std::snprintf(esc, sizeof esc, \"\\\\u%04x\", c);",
            "      *o += esc;",
            "    } else *o += (char)c;",
            "  }",
            "  *o += '\"';",
            "}",
            "// A deep value is recorded as the hex of its encoding.",
            "[[maybe_unused]] void skit_put_hex(std::string* o, const void* p, size_t n) {",
            "  static const char digits[] = \"0123456789abcdef\";",
            "  *o += '\"';",
            "  for (size_t i = 0; i < n; ++i) {",
            "    unsigned char c = ((const unsigned char*)p)[i];",
            "    *o += digits[c >> 4];",
            "    *o += digits[c & 15];",
            "  }",
            "  *o += '\"';",
            "}",
        ]
        for info in self.boundary_types():
            if info.shape != "plain":
                continue
            out.append("void skit_put_%s(std::string* o, const ::%s& v) {"
                       % (symbol_name(info.name), info.name))
            for i, (fname, t, _) in enumerate(info.fields):
                out.append("  " + self.cxx_literal(("," if i else "{") + '"%s":' % fname))
                out.append("  " + self.json_put(t, "v." + fname))
            out.append("  " + self.cxx_literal("}" if info.fields else "{}"))
            out.append("}")
        out += [
            "void skit_write(const std::string* line) {",
            "  static std::FILE* f = [] {",
            "    const char* path = std::getenv(\"SAFECXX_KIT_RECORD\");",
            "    return path ? std::fopen(path, \"a\") : nullptr;",
            "  }();",
            "  if (!f) return;",
            "  std::fputs(line->c_str(), f);",
            "  std::fputc('\\n', f);",
            "  std::fflush(f);",
            "}",
            "} // namespace",
            "#endif",
            "",
            "#feature on safety",
            "",
        ]
        out += self.cxx_support()
        out += ['extern "C" {', ""]
        for e in self.bridged():
            decls = [d for p in e["params"] for d in self.cxx_param_decls(p)]
            result_type = self.cxx_result_type(e["result"])
            out.append("// %s" % e["name"])
            out.append("%s %s(%s) {" % (result_type, e["shim"], ", ".join(decls)))
            call = self.cxx_call(e)
            for p in e["params"]:
                out += ["  " + s for s in self.cxx_pre(p)]
            post = [s for p in e["params"] for s in self.cxx_post(p)]
            if not e["replayable"]:
                if result_type == "void":
                    out.append("  %s;" % call)
                    out += ["  " + s for s in post]
                elif post:
                    out.append("  %s result = %s;" % (result_type, call))
                    out += ["  " + s for s in post]
                    out.append("  return result;")
                else:
                    out.append("  return %s;" % call)
                out.append("}")
                out.append("")
                continue
            out.append("#ifdef SAFECXX_KIT_RECORD")
            out.append("  std::string line;")
            out.append("  std::string* o = &line;")
            out.append("  " + self.cxx_literal('{"fn":"%s","args":[' % e["name"]))
            for i, p in enumerate(e["params"]):
                if i:
                    out.append("  " + self.cxx_literal(","))
                out.append("  " + self.cxx_record_value(p))
            out.append("  " + self.cxx_literal("]"))
            out.append("#endif")
            if result_type == "void":
                out.append("  %s;" % call)
            else:
                out.append("  %s result = %s;" % (result_type, call))
            out += ["  " + s for s in post]
            out.append("#ifdef SAFECXX_KIT_RECORD")
            out.append("  " + self.cxx_literal(',"after":['))
            for i, p in enumerate(e["params"]):
                if i:
                    out.append("  " + self.cxx_literal(","))
                if p["shape"] == "deep" and p["mode"] == "inout":
                    out.append("  skit_put_hex(o, %s_out->ptr, %s_out->len);"
                               % (p["cxx_name"], p["cxx_name"]))
                elif p.get("mutable") and p["shape"] != "deep":
                    out.append("  " + self.cxx_record_value(p))
                else:
                    out.append("  " + self.cxx_literal("null"))
            out.append("  " + self.cxx_literal('],"result":'))
            r = e["result"]
            if r["shape"] == "unit":
                out.append("  " + self.cxx_literal("null"))
            elif r["shape"] == "deep":
                out.append("  skit_put_hex(o, result.ptr, result.len);")
            elif r["shape"] == "ref":
                out.append("  " + self.json_put(r["type"][3], "*result"))
            elif r["shape"] == "owned":
                out.append("  " + self.json_put_owned(r, "result.ptr", "result.len", "result"))
            else:
                out.append("  " + self.json_put(r["type"], "result"))
            out.append("  " + self.cxx_literal("}"))
            out.append("  skit_write(o);")
            out.append("#endif")
            if result_type != "void":
                out.append("  return result;")
            out.append("}")
            out.append("")
        out += ['} // extern "C"', ""]
        return "\n".join(out)

    def c_layout_type(self, t):
        if t[0] == "scalar":
            return SCALARS[t[1]]
        return symbol_name(t[1])

    # C++ forwarders to the Rust port

    def forward_owned_argument(self, p):
        """A forwarder's arguments for an owned parameter: a Vec's or
        String's contents as pointer and length, a Box's value, an Option's
        C struct."""
        name = p["name"]
        kind = p["owned"]
        if kind in ("vec", "string", "str"):
            obj = "(*%s)" % name if p["by_ref"] else name
            elem = "char" if kind != "vec" else self.cxx_type(p["elem"])
            return "(const %s*)(*%s.slice())~as_pointer, (*%s.slice())~length" % (elem, obj, obj)
        if kind == "box":
            return "(rel %s).into_inner()" % name
        return "safecxx_kit::optional_out<%s>(%s)" % (self.opt_name(p["elem"]), name)

    def cxx_forwarders(self):
        out = [
            "// Generated by safecxx_adapter_kit.py from Safe C++ port reports.",
            "// C++ definitions that forward to the Rust port. Once a function's",
            "// body in rust/src/port.rs is ported (it no longer calls crate::cxx",
            "// for the same function), its definition here replaces the C++ one, so",
            "// C++ callers reach the Rust code: remove the C++ definition and define",
            "// %s_FORWARD_<symbol> (or %s_FORWARD_ALL) when compiling this file." % (
                self.prefix.upper(), self.prefix.upper()),
            "// Forwarding a function whose port still calls the C++ one would",
            "// recurse forever.",
            "#include <bit>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <cstdlib>",
            "#include <cstring>",
        ]
        for inc in self.includes:
            out.append('#include "%s"' % inc)
        out += ["#feature on safety", ""]
        out += self.cxx_support()
        out.append('extern "C" {')
        for e in self.bridged():
            decls = [d for p in e["params"] for d in self.cxx_param_decls(p)]
            out.append("%s %s(%s);" % (self.cxx_result_type(e["result"]), e["export"],
                                       ", ".join(decls)))
        out += ["}", ""]
        for e in self.bridged():
            fn = e["fn"]
            named = [lt[1:] for lt in fn["lifetimes"] if not re.fullmatch(r"'l\d+", lt)]
            wheres = []
            for w in fn["where"]:
                a, b = [s.strip() for s in w.split(":")]
                if a[1:] in named and (b[1:] in named or b == "'static"):
                    wheres.append("%s : %s" % (a[1:], b[1:]))
            lifetime_list = ""
            if named:
                lifetime_list = "/(" + ", ".join(named) + (
                    " where " + ", ".join(wheres) if wheres else "") + ")"
            params = []
            args = []
            pre = []
            post = []
            for p in e["params"]:
                if p["receiver"]:
                    if p["explicit_receiver"]:
                        params.append(("" if p["mutable"] else "const ") + "self^")
                    args.append("&*self" if p["explicit_receiver"] else "this")
                    continue
                params.append("%s %s" % (p["cxx_type_text"], p["name"]))
                if p["shape"] == "scratch":
                    continue
                if p["shape"] == "deep":
                    n, i = p["name"], self.deep_id(p["deep"])
                    obj = "*" + n if p["mode"] == "inout" else n
                    pre.append("%s %s_w = skit_enc_%s(%s);" % (self.buf_name(), n, i, obj))
                    args.append("(const uint8_t*)%s_w.ptr, %s_w.len" % (n, n))
                    post.append("std::free(%s_w.ptr);" % n)
                    if p["mode"] == "inout":
                        pre.append("%s %s_o { nullptr, 0 };" % (self.buf_name(), n))
                        args[-1] += ", &%s_o" % n
                        post.append("*%s = skit_dec_%s((const uint8_t*)%s_o.ptr, %s_o.len);"
                                    % (n, i, n, n))
                        post.append("std::free(%s_o.ptr);" % n)
                elif p["shape"] in ("scalar", "value"):
                    args.append(p["name"])
                elif p["shape"] == "slice":
                    args.append("(*%s)~as_pointer, (*%s)~length" % (p["name"], p["name"]))
                elif p["shape"] == "owned":
                    args.append(self.forward_owned_argument(p))
                else:
                    args.append("&*" + p["name"])
            call = "%s(%s)" % (e["export"], ", ".join(args))
            result_type = fn["result"]["type"]
            r = e["result"]
            if r["shape"] == "ref":
                call = "*" + call
            elif r["shape"] == "owned":
                kind = r["owned"]
                if kind == "vec":
                    call = "safecxx_kit::vector_take<%s>(%s)" % (r["cxx_owned"], call)
                elif kind == "string":
                    call = "safecxx_kit::string_take<%s>(%s)" % (r["cxx_owned"], call)
                elif kind == "box":
                    call = "%s(%s)" % (r["cxx_owned"], call)
                else:
                    call = "safecxx_kit::optional_in<%s>(%s)" % (r["cxx_owned"], call)
            qualifiers = " safe" if fn["safe"] else ""
            recv = e["params"][0] if e["params"] and e["params"][0]["receiver"] else None
            if recv and not recv["explicit_receiver"] and not recv["mutable"]:
                qualifiers = " const" + qualifiers
            if r["shape"] == "deep" or pre:
                # Several statements; an unsafe block opens no scope.
                stmts = list(pre)
                if r["shape"] == "deep":
                    i = self.deep_id(r["deep"])
                    stmts.append("%s r_ = %s;" % (self.buf_name(), call))
                    stmts += post
                    stmts.append("%s result_ = skit_dec_%s((const uint8_t*)r_.ptr, r_.len);"
                                 % (self.cxx_deep_type(r["deep"]), i))
                    stmts.append("std::free(r_.ptr);")
                    stmts.append("return rel result_;")
                elif result_type == "void":
                    stmts.append("%s;" % call)
                    stmts += post
                else:
                    stmts.append("auto result_ = %s;" % call)
                    stmts += post
                    stmts.append("return result_;")
                body = " ".join(stmts)
            else:
                body = ("return %s;" % call) if result_type != "void" else "%s;" % call
            if fn["safe"]:
                body = "unsafe { %s }" % body
            out.append("#if defined(%s_FORWARD_ALL) || defined(%s_FORWARD_%s)"
                       % (self.prefix.upper(), self.prefix.upper(), symbol_name(fn["name"])))
            out.append("auto %s%s(%s)%s -> %s {" % (fn["name"], lifetime_list,
                                                   ", ".join(params), qualifiers,
                                                   result_type))
            out.append("  " + body)
            out.append("}")
            out.append("#endif")
            out.append("")
        return "\n".join(out)

    # Rust crate

    def cargo_toml(self):
        return CARGO_TOML.replace("@NAME@", self.prefix + "_port")

    def rust_lib(self):
        return LIB_RS

    def rust_types(self):
        out = [
            "//! The types that cross the boundary: plain structs mirror the C++",
            "//! layout; other classes are opaque, reached only through references.",
            "#![allow(non_camel_case_types, non_snake_case, dead_code)]",
            "",
        ]
        tree = {}
        for info in self.boundary_types():
            parts = info.name.split("::")
            node = tree
            for ns in parts[:-1]:
                node = node.setdefault(("mod", ns), {})
            node[("type", parts[-1])] = info

        def emit(node, depth):
            pad = "    " * depth
            for (kind, name), value in node.items():
                if kind == "mod":
                    out.append("%spub mod %s {" % (pad, name))
                    emit(value, depth + 1)
                    out.append("%s}" % pad)
                    continue
                info = value
                out.append("%s/// C++ `%s`." % (pad, info.name))
                if info.shape == "plain":
                    out.append("%s#[repr(C)]" % pad)
                    out.append("%s#[derive(Clone, Copy, Debug, Default, PartialEq)]" % pad
                               if all(t[0] != "array" or t[2] <= 32 for _, t, _ in info.fields)
                               else "%s#[derive(Clone, Copy, Debug, PartialEq)]" % pad)
                    out.append("%spub struct %s {" % (pad, name))
                    for fname, t, _ in info.fields:
                        out.append("%s    pub %s: %s," % (pad, rust_ident(fname),
                                                         rust_spelling(t, "crate::types::")))
                    out.append("%s}" % pad)
                elif info.shape == "deep" and info.record["kind"] == "enum":
                    out.append("%s#[derive(Clone, Debug, PartialEq)]" % pad)
                    out.append("%spub enum %s {" % (pad, name))
                    for vname, vt in info.variants:
                        if vt is None:
                            out.append("%s    %s," % (pad, rust_variant_name(vname)))
                        else:
                            out.append("%s    %s(%s)," % (pad, rust_variant_name(vname),
                                                         self.rust_path(vt)))
                    out.append("%s}" % pad)
                elif info.shape == "deep":
                    # A scratch type starts empty on the Rust side.
                    derives = "Clone, Debug, Default, PartialEq" if info.name in self.scratch \
                        else "Clone, Debug, PartialEq"
                    out.append("%s#[derive(%s)]" % (pad, derives))
                    out.append("%spub struct %s {" % (pad, name))
                    for fname, t, _ in info.fields:
                        out.append("%s    pub %s: %s," % (pad, rust_ident(fname), self.rust_path(t)))
                    out.append("%s}" % pad)
                else:
                    out.append("%s#[repr(C)]" % pad)
                    out.append("%spub struct %s {" % (pad, name))
                    out.append("%s    _opaque: [u8; 0]," % pad)
                    out.append("%s    _marker: core::marker::PhantomData<(*mut u8, core::marker::PhantomPinned)>," % pad)
                    out.append("%s}" % pad)
                out.append("")

        emit(tree, 0)
        out.append("")
        if any(info.shape == "plain" for info in self.boundary_types()):
            out.append("use crate::json::{Json, Value};")
            out.append("")
        for info in self.boundary_types():
            if info.shape != "plain":
                continue
            path = "crate::types::" + info.name
            out.append("impl Json for %s {" % path)
            out.append("    fn to_json(&self) -> Value {")
            out.append("        Value::Object(vec![")
            for fname, _, _ in info.fields:
                out.append('            ("%s".to_string(), self.%s.to_json()),'
                           % (fname, rust_ident(fname)))
            out.append("        ])")
            out.append("    }")
            out.append("    fn from_json(v: &Value) -> Option<Self> {")
            out.append("        Some(Self {")
            for fname, _, _ in info.fields:
                out.append('            %s: Json::from_json(v.get("%s")?)?,'
                           % (rust_ident(fname), fname))
            out.append("        })")
            out.append("    }")
            out.append("}")
            out.append("")
        # Deep types, and the plain structs inside them.
        encoded = {t[1] for t in self.deep_types() if t[0] == "named" and not t[2]}
        for info in self.boundary_types():
            if info.shape != "deep" and info.name not in encoded:
                continue
            path = "crate::types::" + info.name
            out.append("impl crate::wire::Wire for %s {" % path)
            out.append("    fn put(&self, out: &mut Vec<u8>) {")
            if info.record["kind"] == "enum":
                out.append("        match self {")
                for n, (vname, vt) in enumerate(info.variants):
                    v = rust_variant_name(vname)
                    if vt is None:
                        out.append("            Self::%s => crate::wire::put_tag(out, %d)," % (v, n))
                    else:
                        out.append("            Self::%s(x) => {" % v)
                        out.append("                crate::wire::put_tag(out, %d);" % n)
                        out.append("                x.put(out)")
                        out.append("            }")
                out.append("        }")
                out.append("    }")
                out.append("    fn get(input: &mut &[u8]) -> Self {")
                out.append("        match crate::wire::get_tag(input) {")
                for n, (vname, vt) in enumerate(info.variants):
                    v = rust_variant_name(vname)
                    if vt is None:
                        out.append("            %d => Self::%s," % (n, v))
                    else:
                        out.append("            %d => Self::%s(crate::wire::Wire::get(input))," % (n, v))
                out.append('            tag => panic!("%s: no alternative {tag}"),' % info.name)
                out.append("        }")
            else:
                for fname, _, _ in info.fields:
                    out.append("        self.%s.put(out);" % rust_ident(fname))
                out.append("    }")
                out.append("    fn get(input: &mut &[u8]) -> Self {")
                out.append("        Self {")
                for fname, _, _ in info.fields:
                    out.append("            %s: crate::wire::Wire::get(input)," % rust_ident(fname))
                out.append("        }")
            out.append("    }")
            out.append("}")
            out.append("")
        return "\n".join(out)

    def rust_ffi_params(self, e):
        params = []
        for p in e["params"]:
            t = p["type"]
            name = rust_ident(p["cxx_name"])
            if p["shape"] == "scratch":
                continue
            if p["shape"] in ("scalar", "value"):
                params.append("%s: %s" % (name, rust_spelling(t, "crate::types::")))
            elif p["shape"] == "deep":
                params.append("%s_ptr: *const u8" % p["cxx_name"])
                params.append("%s_len: usize" % p["cxx_name"])
                if p["mode"] == "inout":
                    params.append("%s_out: *mut crate::kit::KitBuf" % p["cxx_name"])
            elif p["shape"] == "slice":
                ptr = "*mut " if p["mutable"] else "*const "
                params.append("%s_ptr: %s%s" % (p["cxx_name"], ptr,
                                                rust_spelling(p["elem"], "crate::types::")))
                params.append("%s_len: usize" % p["cxx_name"])
            elif p["shape"] == "owned":
                elem = rust_spelling(p["elem"], "crate::types::")
                if p["owned"] in ("vec", "string", "str"):
                    params.append("%s_ptr: *const %s" % (p["cxx_name"], elem))
                    params.append("%s_len: usize" % p["cxx_name"])
                elif p["owned"] == "box":
                    params.append("%s: %s" % (name, elem))
                else:
                    params.append("%s: crate::kit::KitOption<%s>" % (name, elem))
            else:
                ptr = "*mut " if p["mutable"] else "*const "
                params.append("%s: %s%s" % (name, ptr, rust_spelling(t[3], "crate::types::")))
        return params

    def rust_ffi_result(self, r):
        t = r["type"]
        if r["shape"] == "unit":
            return ""
        if r["shape"] == "deep":
            return " -> crate::kit::KitBuf"
        if r["shape"] == "ref":
            return " -> " + ("*mut " if r["mutable"] else "*const ") + \
                rust_spelling(t[3], "crate::types::")
        if r["shape"] == "owned":
            elem = rust_spelling(r["elem"], "crate::types::")
            if r["owned"] in ("vec", "string"):
                return " -> crate::kit::KitBuf"
            if r["owned"] == "box":
                return " -> " + elem
            return " -> crate::kit::KitOption<%s>" % elem
        return " -> " + rust_spelling(t, "crate::types::")

    def rust_ffi(self):
        out = [
            "//! The C++ shims (cxx/safecxx_kit.cpp).",
            "#![allow(non_snake_case, dead_code)]",
            "",
            'extern "C" {',
        ]
        for e in self.bridged():
            out.append("    /// C++ `%s`." % e["name"])
            out.append("    pub fn %s(%s)%s;" % (e["shim"], ", ".join(self.rust_ffi_params(e)),
                                                self.rust_ffi_result(e["result"])))
        out.append("}")
        out.append("")
        return "\n".join(out)

    def rust_generics(self, e, include_receiver=True):
        items = list(e["lifetimes"])
        if not items:
            return "", ""
        where = ""
        if e["where"]:
            where = " where " + ", ".join(e["where"])
        return "<" + ", ".join(items) + ">", where

    def rust_signature(self, e, name, method):
        """A Rust signature with the report's types and lifetimes."""
        generics, where = self.rust_generics(e)
        params = []
        for p in e["params"]:
            if p["receiver"] and method:
                params.append(e["fn"]["receiver"])
            elif p["receiver"]:
                params.append("self_: " + p["rust"])
            else:
                params.append("%s: %s" % (p["rust_name"], p["rust"]))
        result = "" if e["result"]["shape"] == "unit" else " -> " + e["result"]["rust"]
        return "fn %s%s(%s)%s%s" % (name, generics, ", ".join(params), result, where)

    def rust_ffi_args(self, e, self_name):
        args = []
        for p in e["params"]:
            name = self_name if p["receiver"] else p["rust_name"]
            if p["shape"] == "scratch":
                continue
            if p["shape"] in ("scalar", "value"):
                args.append(name)
            elif p["shape"] == "slice":
                if p["mutable"]:
                    args.append("%s.as_mut_ptr(), %s.len()" % (name, name))
                else:
                    args.append("%s.as_ptr(), %s.len()" % (name, name))
            elif p["shape"] == "owned":
                if p["owned"] in ("vec", "string", "str"):
                    args.append("%s.as_ptr(), %s.len()" % (name, name))
                elif p["owned"] == "box":
                    args.append("*" + name)
                else:
                    args.append("crate::kit::KitOption::from(%s)" % name)
            else:
                args.append(("%s as *mut _" if p["mutable"] else "%s as *const _") % name)
        return args

    def rust_cxx(self):
        out = [
            "//! Safe wrappers over the C++ shims, with the report's Rust signatures.",
            "//! The port stubs call these until their bodies are ported, and ported",
            "//! code calls them for functions that are still C++.",
            "#![allow(non_snake_case, clippy::all)]",
            "",
            "use crate::types::*;",
            "",
        ]
        for e in self.bridged():
            out.append("/// C++ `%s`." % e["name"])
            if e.get("result_borrows_from") is not None:
                out.append("/// The result borrows from: %s." % ", ".join(e["result_borrows_from"]))
            out.append("pub " + self.rust_signature(e, symbol_name(e["name"]), False) + " {")
            for p in e["params"]:
                if p["shape"] == "scratch":
                    out.append("    let _ = %s; // scratch: the shim passes its own" % p["rust_name"])
            if self.has_deep(e):
                out += self.rust_cxx_deep_body(e)
                out.append("}")
                out.append("")
                continue
            call = "crate::ffi::%s(%s)" % (e["shim"], ", ".join(self.rust_ffi_args(e, "self_")))
            r = e["result"]
            if r["shape"] == "ref":
                call = ("&mut *" if r["mutable"] else "&*") + call
            elif r["shape"] == "owned":
                call = {
                    "vec": "crate::kit::take_vec(%s)",
                    "string": "crate::kit::take_string(%s)",
                    "box": "Box::new(%s)",
                    "option": "%s.into_option()",
                }[r["owned"]] % call
            out.append("    // SAFETY: the shim calls the C++ function with these arguments;")
            out.append("    // a returned borrow lives as long as the signature says, which")
            out.append("    // the C++ borrow checker verified.")
            out.append("    unsafe { %s }" % call)
            out.append("}")
            out.append("")
        return "\n".join(out)

    @staticmethod
    def byte_vec(x):
        """A byte slice or an owned Vec of bytes, which are recorded as hex."""
        if x["shape"] == "slice":
            return is_byte(x["elem"])
        return x["shape"] == "owned" and x["owned"] == "vec" and is_byte(x["elem"])

    @staticmethod
    def has_deep(e):
        return e["result"]["shape"] == "deep" or any(p["shape"] == "deep" for p in e["params"])

    def rust_cxx_deep_body(self, e):
        """A wrapper's body when deep values cross: they are encoded before
        the call, and the results and mutably borrowed values decoded after
        it."""
        lines = []
        args = []
        post = []
        for p in e["params"]:
            name = "self_" if p["receiver"] else p["rust_name"]
            if p["shape"] != "deep":
                args += self.rust_ffi_args({"params": [p]}, "self_")
                continue
            n = p["cxx_name"]
            src = {"in": "&%s", "ref": "%s", "inout": "&*%s"}[p["mode"]] % name
            lines.append("    let %s_w = crate::wire::encode(%s);" % (n, src))
            args.append("%s_w.as_ptr(), %s_w.len()" % (n, n))
            if p["mode"] == "inout":
                lines.append("    let mut %s_o = crate::kit::KitBuf::empty();" % n)
                args[-1] += ", &mut %s_o" % n
                post.append("    // SAFETY: the shim filled the buffer with the value's encoding.")
                post.append("    *%s = unsafe { crate::wire::take(%s_o) };" % (name, n))
        call = "crate::ffi::%s(%s)" % (e["shim"], ", ".join(args))
        lines.append("    // SAFETY: the shim calls the C++ function with these arguments.")
        r = e["result"]
        if r["shape"] == "deep":
            lines.append("    let result_ = unsafe { %s };" % call)
            lines += post
            lines.append("    // SAFETY: the shim returned the result's encoding, malloc'd.")
            lines.append("    unsafe { crate::wire::take(result_) }")
        elif r["shape"] == "unit":
            lines.append("    unsafe { %s };" % call)
            lines += post
        else:
            if r["shape"] == "ref":
                call = ("&mut *" if r["mutable"] else "&*") + call
            elif r["shape"] == "owned":
                call = {
                    "vec": "crate::kit::take_vec(%s)",
                    "string": "crate::kit::take_string(%s)",
                    "box": "Box::new(%s)",
                    "option": "%s.into_option()",
                }[r["owned"]] % call
            lines.append("    let result_ = unsafe { %s };" % call)
            lines += post
            lines.append("    result_")
        return lines

    def rust_port(self):
        out = [
            "//! The port: one stub per C++ function, with the Rust signature from",
            "//! the report. Each stub calls the C++ implementation until its body",
            "//! is ported; replay (src/replay.rs) compares it with recorded calls.",
            "#![forbid(unsafe_code)]",
            "#![allow(unused_imports, non_snake_case, clippy::all)]",
            "",
            "use crate::types::*;",
            "",
        ]
        free = {}
        impls = {}
        for e in self.bridged():
            if e["kind"] in ("method", "associated_function"):
                impls.setdefault(e["fn"]["class"], []).append(e)
            else:
                parts = e["name"].split("::")
                node = free
                for ns in parts[:-1]:
                    node = node.setdefault(("mod", ns), {})
                node[("fn", parts[-1])] = e

        def body(e, method):
            args = []
            for p in e["params"]:
                args.append("self" if p["receiver"] else p["rust_name"])
            return "crate::cxx::%s(%s)" % (symbol_name(e["name"]), ", ".join(args))

        def emit(node, depth):
            pad = "    " * depth
            for (kind, name), value in node.items():
                if kind == "mod":
                    out.append("%spub mod %s {" % (pad, name))
                    out.append("%s    use crate::types::*;" % pad)
                    emit(value, depth + 1)
                    out.append("%s}" % pad)
                    continue
                e = value
                out.append("%s/// C++ `%s` (%s)." % (pad, e["name"], e["location"]))
                out.extend(pad + line for line in arithmetic_doc(e["fn"]))
                out.append("%spub %s {" % (pad, self.rust_signature(e, name, False)))
                out.append("%s    %s" % (pad, body(e, False)))
                out.append("%s}" % pad)
                out.append("")

        emit(free, 0)
        for cls, entries in impls.items():
            out.append("impl crate::types::%s {" % cls)
            for e in entries:
                method = e["name"].rsplit("::", 1)[1]
                out.append("    /// C++ `%s` (%s)." % (e["name"], e["location"]))
                out += ["    " + line for line in arithmetic_doc(e["fn"])]
                out.append("    pub %s {" % self.rust_signature(e, method, True))
                out.append("        " + body(e, True))
                out.append("    }")
                out.append("")
            out.append("}")
            out.append("")
        return "\n".join(out)

    def rust_port_path(self, e):
        if e["kind"] in ("method", "associated_function"):
            return "crate::types::" + e["name"]
        return "crate::port::" + e["name"]

    def rust_exports(self):
        out = [
            "//! The port as extern \"C\" functions with the shims' signatures, for",
            "//! C++ callers (cxx/safecxx_kit_forward.cpp).",
            "#![allow(non_snake_case, clippy::all)]",
            "",
        ]
        for e in self.bridged():
            params = self.rust_ffi_params(e)
            out.append("/// The Rust port of C++ `%s`." % e["name"])
            out.append("///")
            out.append("/// # Safety")
            out.append("/// Pointers must be valid for the borrows of the C++ signature.")
            out.append("#[no_mangle]")
            out.append('pub unsafe extern "C" fn %s(%s)%s {' % (
                e["export"], ", ".join(params), self.rust_ffi_result(e["result"])))
            args = []
            post = []
            for p in e["params"]:
                name = rust_ident(p["cxx_name"])
                if p["shape"] in ("scalar", "value"):
                    args.append(name)
                elif p["shape"] == "scratch":
                    # One value per thread, reused from call to call; a
                    # reentrant call takes a fresh one.
                    cell = "SCRATCH_" + p["cxx_name"].upper()
                    out.append("    thread_local! { static %s: std::cell::Cell<%s> = Default::default(); }"
                               % (cell, self.rust_path(p["deep"])))
                    out.append("    let mut %s = %s.with(std::cell::Cell::take);" % (name, cell))
                    args.append(("&mut %s" if p["mutable"] else "&%s") % name)
                    post.append("    %s.with(|c| c.set(%s));" % (cell, name))
                elif p["shape"] == "deep":
                    n = p["cxx_name"]
                    out.append("    let %s%s: %s = crate::wire::from_raw(%s_ptr, %s_len);"
                               % ("mut " if p["mode"] == "inout" else "", name,
                                  self.rust_path(p["deep"]), n, n))
                    args.append({"in": "%s", "ref": "&%s", "inout": "&mut %s"}[p["mode"]] % name)
                    if p["mode"] == "inout":
                        post.append("    *%s_out = crate::wire::give(&%s);" % (n, name))
                elif p["shape"] == "slice":
                    n = p["cxx_name"]
                    if p["mutable"]:
                        out.append("    let %s = if %s_len == 0 { &mut [][..] } else "
                                   "{ std::slice::from_raw_parts_mut(%s_ptr, %s_len) };"
                                   % (name, n, n, n))
                    else:
                        out.append("    let %s = if %s_len == 0 { &[][..] } else "
                                   "{ std::slice::from_raw_parts(%s_ptr, %s_len) };"
                                   % (name, n, n, n))
                    args.append(name)
                elif p["shape"] == "owned":
                    n = p["cxx_name"]
                    kind = p["owned"]
                    if kind == "vec":
                        out.append("    let %s = crate::kit::slice_from(%s_ptr, %s_len).to_vec();"
                                   % (name, n, n))
                    elif kind == "string":
                        out.append("    let %s = crate::kit::string_from(%s_ptr, %s_len);"
                                   % (name, n, n))
                    elif kind == "str":
                        out.append("    let %s = crate::kit::str_from(%s_ptr, %s_len);"
                                   % (name, n, n))
                    elif kind == "box":
                        out.append("    let %s = Box::new(%s);" % (name, name))
                    else:
                        out.append("    let %s = %s.into_option();" % (name, name))
                    args.append(("&" + name) if p["by_ref"] else name)
                else:
                    args.append(("&mut *%s" if p["mutable"] else "&*%s") % name)
            call = "%s(%s)" % (self.rust_port_path(e), ", ".join(args))
            r = e["result"]
            if r["shape"] == "ref":
                call = ("%s as *mut _" if r["mutable"] else "%s as *const _") % call
            elif r["shape"] == "owned":
                call = {
                    "vec": "crate::kit::give_slice(&%s)",
                    "string": "crate::kit::give_slice(%s.as_bytes())",
                    "box": "*%s",
                    "option": "crate::kit::KitOption::from(%s)",
                }[r["owned"]] % call
            elif r["shape"] == "deep":
                call = "crate::wire::give(&%s)" % call
            if post:
                out.append("    let result_ = %s;" % call)
                out += post
                out.append("    result_")
            else:
                out.append("    " + call)
            out.append("}")
            out.append("")
        return "\n".join(out)

    def rust_replay(self):
        out = [
            "//! Replays calls recorded by the C++ shims against the port and",
            "//! compares results and the final values of mutable borrows.",
            "#![allow(unused_imports, unused_mut, unused_variables, clippy::all)]",
            "",
            "use crate::json::{Json, Value};",
            "use crate::types::*;",
            "",
            "/// Replays one recorded call; Ok(false) if the function isn't known.",
            "pub fn replay(record: &Value) -> Result<bool, String> {",
            '    let name = record.get("fn").and_then(Value::as_str).ok_or("no fn")?;',
            '    let args = record.get("args").and_then(Value::as_array).ok_or("no args")?;',
            '    let after = record.get("after").and_then(Value::as_array).ok_or("no after")?;',
            '    let expected = record.get("result").ok_or("no result")?;',
            "    match name {",
        ]
        for e in self.bridged():
            if not e["replayable"]:
                continue
            out.append('        "%s" => {' % e["name"])
            call_args = []
            checks = []
            hex_checks = []
            byte_checks = []
            for i, p in enumerate(e["params"]):
                local = "a%d" % i
                if p["shape"] == "deep":
                    out.append('            let mut %s: %s = crate::wire::from_hex(args[%d].as_str().ok_or("argument %d")?)?;'
                               % (local, self.rust_path(p["deep"]), i, i))
                    call_args.append({"in": "%s", "ref": "&%s", "inout": "&mut %s"}[p["mode"]] % local)
                    if p["mode"] == "inout":
                        hex_checks.append((i, local))
                    continue
                if p["shape"] == "scratch":
                    out.append("            let mut %s: %s = Default::default();"
                               % (local, self.rust_path(p["deep"])))
                    call_args.append(("&mut %s" if p["mutable"] else "&%s") % local)
                    continue
                if self.byte_vec(p):
                    elem = rust_spelling(p["elem"])
                    out.append('            let mut %s: Vec<%s> = crate::json::bytes_from_hex(&args[%d]).ok_or("argument %d")?;'
                               % (local, elem, i, i))
                    if p["shape"] == "owned":
                        call_args.append(("&" + local) if p["by_ref"] else local)
                    elif p["mutable"]:
                        call_args.append("&mut %s[..]" % local)
                        byte_checks.append((i, local))
                    else:
                        call_args.append("&%s[..]" % local)
                    continue
                if p["shape"] == "slice":
                    ty = "Vec<%s>" % rust_spelling(p["elem"])
                elif p["shape"] == "ref":
                    ty = rust_spelling(p["type"][3])
                elif p["shape"] == "owned" and p["owned"] == "str":
                    ty = "String"
                elif p["shape"] == "owned" and p["by_ref"]:
                    ty = rust_spelling(p["type"][3])
                else:
                    ty = rust_spelling(p["type"])
                out.append('            let mut %s: %s = Json::from_json(&args[%d]).ok_or("argument %d")?;'
                           % (local, ty, i, i))
                if p["shape"] in ("scalar", "value"):
                    call_args.append(local)
                elif p["shape"] == "owned":
                    call_args.append(("&" + local) if p["by_ref"] or p["owned"] == "str" else local)
                elif p["mutable"]:
                    call_args.append("&mut " + local + ("[..]" if p["shape"] == "slice" else ""))
                    checks.append((i, local))
                else:
                    call_args.append("&" + local + ("[..]" if p["shape"] == "slice" else ""))
            path = self.rust_port_path(e)
            out.append("            let result = %s(%s);" % (path, ", ".join(call_args)))
            if e["result"]["shape"] == "deep":
                out.append('            crate::wire::check_hex("result", expected, &result)?;')
            elif self.byte_vec(e["result"]):
                out.append('            crate::json::check_bytes("result", expected, &result)?;')
            else:
                if e["result"]["shape"] == "ref":
                    out.append("            let result = (*result).to_json();")
                else:
                    out.append("            let result = result.to_json();")
                out.append('            crate::json::check("result", expected, &result)?;')
            for i, local in byte_checks:
                out.append('            crate::json::check_bytes("argument %d after the call", &after[%d], &%s)?;'
                           % (i, i, local))
            for i, local in hex_checks:
                out.append('            crate::wire::check_hex("argument %d after the call", &after[%d], &%s)?;'
                           % (i, i, local))
            for i, local in checks:
                out.append('            crate::json::check("argument %d after the call", &after[%d], &%s.to_json())?;'
                           % (i, i, local))
            out.append("            Ok(true)")
            out.append("        }")
        out += [
            "        _ => Ok(false),",
            "    }",
            "}",
            "",
        ]
        return "\n".join(out)


CARGO_TOML = """\
# Generated by safecxx_adapter_kit.py.
[package]
name = "@NAME@"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["rlib", "staticlib"]

[[bin]]
name = "replay"
path = "src/bin/replay.rs"
"""

BUILD_RS = """\
//! Links the C++ side: the shims and the C++ code they call.
//!
//! SAFECXX_KIT_LIB_DIR    directory of the static libraries
//! SAFECXX_KIT_LIBS       their names, comma-separated (libNAME.a)
//! SAFECXX_KIT_CXX_RUNTIME the C++ runtime library (default stdc++)
use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=SAFECXX_KIT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SAFECXX_KIT_LIBS");
    println!("cargo:rerun-if-env-changed=SAFECXX_KIT_CXX_RUNTIME");
    if let Ok(dir) = env::var("SAFECXX_KIT_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
    }
    if let Ok(libs) = env::var("SAFECXX_KIT_LIBS") {
        for lib in libs.split(',').filter(|l| !l.is_empty()) {
            println!("cargo:rustc-link-lib=static={lib}");
            if let Ok(dir) = env::var("SAFECXX_KIT_LIB_DIR") {
                println!("cargo:rerun-if-changed={dir}/lib{lib}.a");
            }
        }
        let runtime = env::var("SAFECXX_KIT_CXX_RUNTIME").unwrap_or_else(|_| "stdc++".into());
        if !runtime.is_empty() {
            println!("cargo:rustc-link-lib=dylib={runtime}");
        }
    }
}
"""

LIB_RS = """\
//! Generated by safecxx_adapter_kit.py from Safe C++ port reports.
//!
//! - `types`: the boundary types
//! - `ffi`: the C++ shims
//! - `cxx`: safe wrappers over the shims
//! - `port`: the port, one stub per function (methods are in `impl` blocks)
//! - `exports`: the port as extern "C" functions for C++ callers
//! - `json` and `replay`: replay of calls recorded by the shims
//! - `kit`: owned values (Vec, String, Box, Option) at the boundary
//! - `wire`: the binary encoding of values that cross by value
pub mod cxx;
pub mod exports;
pub mod ffi;
pub mod json;
pub mod kit;
pub mod port;
pub mod replay;
pub mod types;
pub mod wire;
"""

REPLAY_BIN_RS = """\
//! Replays a file of calls recorded by the C++ shims (one JSON object per
//! line) against the port. Exits non-zero on any mismatch.
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: replay <recorded.jsonl>");
        return ExitCode::from(2);
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("{path}: {err}");
            return ExitCode::from(2);
        }
    };
    let (mut passed, mut failed, mut skipped) = (0, 0, 0);
    for (number, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let outcome = crate_root::json::parse(line)
            .ok_or_else(|| "not JSON".to_string())
            .and_then(|record| crate_root::replay::replay(&record));
        match outcome {
            Ok(true) => passed += 1,
            Ok(false) => skipped += 1,
            Err(err) => {
                failed += 1;
                println!("line {}: {err}", number + 1);
            }
        }
    }
    println!("replayed: {passed} passed, {failed} failed, {skipped} skipped");
    if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
"""

JSON_RS = """\
//! A minimal JSON value, parser and comparison for replay; no dependencies.

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// The number as written, parsed by the type that reads it.
    Number(String),
    String(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }
}

pub fn parse(text: &str) -> Option<Value> {
    let mut p = Parser { s: text.as_bytes(), i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i == p.s.len() { Some(v) } else { None }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn eat(&mut self, word: &str) -> bool {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Option<Value> {
        self.ws();
        match *self.s.get(self.i)? {
            b'n' => self.eat("null").then_some(Value::Null),
            b't' => self.eat("true").then_some(Value::Bool(true)),
            b'f' => self.eat("false").then_some(Value::Bool(false)),
            b'"' => self.string().map(Value::String),
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.eat("]") {
                    return Some(Value::Array(items));
                }
                loop {
                    items.push(self.value()?);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    return self.eat("]").then_some(Value::Array(items));
                }
            }
            b'{' => {
                self.i += 1;
                let mut items = Vec::new();
                self.ws();
                if self.eat("}") {
                    return Some(Value::Object(items));
                }
                loop {
                    self.ws();
                    let key = self.string()?;
                    self.ws();
                    if !self.eat(":") {
                        return None;
                    }
                    items.push((key, self.value()?));
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    return self.eat("}").then_some(Value::Object(items));
                }
            }
            _ => {
                let start = self.i;
                while self.i < self.s.len()
                    && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.i += 1;
                }
                (self.i > start)
                    .then(|| Value::Number(String::from_utf8_lossy(&self.s[start..self.i]).into()))
            }
        }
    }
    fn string(&mut self) -> Option<String> {
        if !self.eat("\\"") {
            return None;
        }
        let mut out = String::new();
        loop {
            let c = *self.s.get(self.i)?;
            self.i += 1;
            match c {
                b'"' => return Some(out),
                b'\\\\' => {
                    let e = *self.s.get(self.i)?;
                    self.i += 1;
                    out.push(match e {
                        b'n' => '\\n',
                        b't' => '\\t',
                        b'r' => '\\r',
                        b'u' => {
                            let hex = std::str::from_utf8(self.s.get(self.i..self.i + 4)?).ok()?;
                            self.i += 4;
                            char::from_u32(u32::from_str_radix(hex, 16).ok()?)?
                        }
                        other => other as char,
                    });
                }
                _ => {
                    let start = self.i - 1;
                    let mut end = self.i;
                    while end < self.s.len() && (self.s[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.s[start..end]).ok()?);
                    self.i = end;
                }
            }
        }
    }
}

/// Conversion between boundary values and the JSON the C++ shims record.
pub trait Json: Sized {
    fn to_json(&self) -> Value;
    fn from_json(v: &Value) -> Option<Self>;
}

macro_rules! int_json {
    ($($t:ty),*) => {$(
        impl Json for $t {
            fn to_json(&self) -> Value { Value::Number(self.to_string()) }
            fn from_json(v: &Value) -> Option<Self> {
                match v { Value::Number(n) => n.parse().ok(), _ => None }
            }
        }
    )*};
}
int_json!(i8, i16, i32, i64, u8, u16, u32, u64);

macro_rules! float_json {
    ($($t:ty),*) => {$(
        impl Json for $t {
            fn to_json(&self) -> Value {
                if self.is_nan() {
                    Value::String("nan".into())
                } else if self.is_infinite() {
                    Value::String(if *self > 0.0 { "inf" } else { "-inf" }.into())
                } else {
                    Value::Number(format!("{:?}", self))
                }
            }
            fn from_json(v: &Value) -> Option<Self> {
                match v {
                    Value::Number(n) => n.parse().ok(),
                    Value::String(s) if s == "nan" => Some(<$t>::NAN),
                    Value::String(s) if s == "inf" => Some(<$t>::INFINITY),
                    Value::String(s) if s == "-inf" => Some(<$t>::NEG_INFINITY),
                    _ => None,
                }
            }
        }
    )*};
}
float_json!(f32, f64);

impl Json for bool {
    fn to_json(&self) -> Value { Value::Bool(*self) }
    fn from_json(v: &Value) -> Option<Self> {
        match v { Value::Bool(b) => Some(*b), _ => None }
    }
}

impl Json for () {
    fn to_json(&self) -> Value { Value::Null }
    fn from_json(v: &Value) -> Option<Self> {
        match v { Value::Null => Some(()), _ => None }
    }
}

impl Json for String {
    fn to_json(&self) -> Value { Value::String(self.clone()) }
    fn from_json(v: &Value) -> Option<Self> { v.as_str().map(str::to_string) }
}

impl<T: Json> Json for Box<T> {
    fn to_json(&self) -> Value { (**self).to_json() }
    fn from_json(v: &Value) -> Option<Self> { T::from_json(v).map(Box::new) }
}

/// An Option is null or its value.
impl<T: Json> Json for Option<T> {
    fn to_json(&self) -> Value {
        match self { Some(t) => t.to_json(), None => Value::Null }
    }
    fn from_json(v: &Value) -> Option<Self> {
        match v { Value::Null => Some(None), _ => T::from_json(v).map(Some) }
    }
}

impl<T: Json> Json for Vec<T> {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(Json::to_json).collect()) }
    fn from_json(v: &Value) -> Option<Self> {
        v.as_array()?.iter().map(T::from_json).collect()
    }
}

impl<T: Json, const N: usize> Json for [T; N] {
    fn to_json(&self) -> Value { Value::Array(self.iter().map(Json::to_json).collect()) }
    fn from_json(v: &Value) -> Option<Self> {
        let items: Vec<T> = Vec::from_json(v)?;
        items.try_into().ok()
    }
}

/// Whether two values are equal, numbers compared by value.
pub fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            x == y
                || match (x.parse::<i128>(), y.parse::<i128>()) {
                    (Ok(i), Ok(j)) => i == j,
                    _ => matches!((x.parse::<f64>(), y.parse::<f64>()), (Ok(f), Ok(g)) if f == g),
                }
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter().all(|(k, v)| y.iter().any(|(k2, v2)| k == k2 && same(v, v2)))
        }
        _ => a == b,
    }
}

pub fn check(what: &str, expected: &Value, actual: &Value) -> Result<(), String> {
    if same(expected, actual) {
        Ok(())
    } else {
        Err(format!("{what}: expected {expected:?}, got {actual:?}"))
    }
}

/// The element types of byte slices and Vecs, which are recorded as hex.
pub trait Byte: Copy {
    fn from_byte(b: u8) -> Self;
    fn to_byte(self) -> u8;
}

impl Byte for u8 {
    fn from_byte(b: u8) -> Self { b }
    fn to_byte(self) -> u8 { self }
}

impl Byte for i8 {
    fn from_byte(b: u8) -> Self { b as i8 }
    fn to_byte(self) -> u8 { self as u8 }
}

pub fn bytes_from_hex<T: Byte>(v: &Value) -> Option<Vec<T>> {
    let hex = v.as_str()?.as_bytes();
    if hex.len() % 2 != 0 {
        return None;
    }
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    hex.chunks(2)
        .map(|p| Some(T::from_byte(digit(p[0])? << 4 | digit(p[1])?)))
        .collect()
}

/// Compares bytes with a recorded hex string; a mismatch names the first
/// differing offset rather than printing both, which may be large.
pub fn check_bytes<T: Byte>(what: &str, expected: &Value, actual: &[T]) -> Result<(), String> {
    let expected: Vec<u8> = bytes_from_hex(expected).ok_or_else(|| format!("{what}: not hex"))?;
    let actual: Vec<u8> = actual.iter().map(|b| b.to_byte()).collect();
    if expected == actual {
        return Ok(());
    }
    let at = expected.iter().zip(&actual).position(|(a, b)| a != b)
        .unwrap_or(expected.len().min(actual.len()));
    let show = |v: &[u8]| v[at.min(v.len())..(at + 16).min(v.len())]
        .iter().map(|b| format!("{b:02x}")).collect::<String>();
    Err(format!("{what}: {} bytes expected, {} got; first difference at offset {at}: expected {}, got {}",
                expected.len(), actual.len(), show(&expected), show(&actual)))
}
"""


KIT_RS = """\
//! Owned values at the boundary. They cross as copies of their contents:
//! a Vec or String as pointer and length (or, returned, a buffer that the
//! side returning it mallocs and the receiver frees with free()), a Box as
//! its value, an Option as a tagged struct.
use core::ffi::c_void;
use core::mem::MaybeUninit;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

/// A returned Vec's elements or String's bytes.
#[repr(C)]
pub struct KitBuf {
    pub ptr: *mut c_void,
    pub len: usize,
}

impl KitBuf {
    /// A buffer for the side being called to fill.
    pub fn empty() -> Self {
        KitBuf { ptr: std::ptr::null_mut(), len: 0 }
    }
}

/// # Safety
/// `buf` comes from malloc and is not used afterwards.
pub unsafe fn free_buf(buf: KitBuf) {
    free(buf.ptr);
}

/// An Option: the value is initialized when `some` is true.
#[repr(C)]
pub struct KitOption<T> {
    pub some: bool,
    pub value: MaybeUninit<T>,
}

impl<T> From<Option<T>> for KitOption<T> {
    fn from(o: Option<T>) -> Self {
        match o {
            Some(t) => KitOption { some: true, value: MaybeUninit::new(t) },
            None => KitOption { some: false, value: MaybeUninit::uninit() },
        }
    }
}

impl<T> KitOption<T> {
    pub fn into_option(self) -> Option<T> {
        // SAFETY: both sides set `value` whenever `some` is true.
        self.some.then(|| unsafe { self.value.assume_init() })
    }
}

/// # Safety
/// `ptr` must point to `len` initialized elements, unless `len` is 0.
pub unsafe fn slice_from<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 { &[] } else { std::slice::from_raw_parts(ptr, len) }
}

/// # Safety
/// As for `slice_from`. A C++ string's bytes must be UTF-8.
pub unsafe fn string_from(ptr: *const u8, len: usize) -> String {
    String::from_utf8(slice_from(ptr, len).to_vec()).expect("a C++ string that isn't UTF-8")
}

/// # Safety
/// As for `string_from`; the bytes outlive `'a`.
pub unsafe fn str_from<'a>(ptr: *const u8, len: usize) -> &'a str {
    std::str::from_utf8(slice_from(ptr, len)).expect("a C++ string that isn't UTF-8")
}

/// # Safety
/// `buf` comes from the C++ side and is used only here.
pub unsafe fn take_vec<T: Copy>(buf: KitBuf) -> Vec<T> {
    let v = slice_from(buf.ptr as *const T, buf.len).to_vec();
    free(buf.ptr);
    v
}

/// # Safety
/// As for `take_vec`.
pub unsafe fn take_string(buf: KitBuf) -> String {
    let s = string_from(buf.ptr as *const u8, buf.len);
    free(buf.ptr);
    s
}

/// A malloc'd copy of `items` for the C++ side, which frees it.
pub fn give_slice<T: Copy>(items: &[T]) -> KitBuf {
    let bytes = std::mem::size_of_val(items);
    // SAFETY: the copy stays within the new allocation of `bytes` bytes,
    // which malloc aligns for any type.
    unsafe {
        let ptr = malloc(bytes.max(1));
        if ptr.is_null() {
            std::alloc::handle_alloc_error(std::alloc::Layout::array::<T>(items.len()).unwrap());
        }
        std::ptr::copy_nonoverlapping(items.as_ptr(), ptr as *mut T, items.len());
        KitBuf { ptr, len: items.len() }
    }
}
"""

WIRE_RS = """\
//! The binary encoding of values that cross the boundary by value: values
//! built from scalars, strings, Vec, Box, Option, Result, BTreeMap, enums
//! and plain structs. The C++ shims read and write the same encoding.
//!
//! Little-endian throughout. Integers and bool at their width, floats as
//! their bits, lengths as u64, enum tags as u32 (Option: None 0, Some 1;
//! Result: Ok 0, Err 1), structs as their fields in order, maps as their
//! length then key, value pairs in order.
use std::collections::BTreeMap;

use crate::json::Value;
use crate::kit::KitBuf;

pub trait Wire: Sized {
    fn put(&self, out: &mut Vec<u8>);
    fn get(input: &mut &[u8]) -> Self;
}

fn take_bytes<'a>(input: &mut &'a [u8], n: usize) -> &'a [u8] {
    assert!(input.len() >= n, "wire: the encoding ends early");
    let (head, tail) = input.split_at(n);
    *input = tail;
    head
}

macro_rules! wire_number {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn get(input: &mut &[u8]) -> Self {
                let bytes = take_bytes(input, std::mem::size_of::<$t>());
                <$t>::from_le_bytes(bytes.try_into().unwrap())
            }
        }
    )*};
}

wire_number!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);

impl Wire for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(*self as u8);
    }
    fn get(input: &mut &[u8]) -> Self {
        match take_bytes(input, 1)[0] {
            0 => false,
            1 => true,
            b => panic!("wire: bool {b}"),
        }
    }
}

pub fn put_tag(out: &mut Vec<u8>, tag: u32) {
    tag.put(out);
}

pub fn get_tag(input: &mut &[u8]) -> u32 {
    u32::get(input)
}

fn put_len(out: &mut Vec<u8>, n: usize) {
    (n as u64).put(out);
}

fn get_len(input: &mut &[u8]) -> usize {
    let n = u64::get(input);
    usize::try_from(n).expect("wire: length")
}

impl Wire for String {
    fn put(&self, out: &mut Vec<u8>) {
        put_len(out, self.len());
        out.extend_from_slice(self.as_bytes());
    }
    fn get(input: &mut &[u8]) -> Self {
        let n = get_len(input);
        String::from_utf8(take_bytes(input, n).to_vec()).expect("wire: a string that isn't UTF-8")
    }
}

impl<T: Wire> Wire for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        put_len(out, self.len());
        for x in self {
            x.put(out);
        }
    }
    fn get(input: &mut &[u8]) -> Self {
        let n = get_len(input);
        // Each element takes at least one byte, which bounds the reservation.
        let mut v = Vec::with_capacity(n.min(input.len()));
        for _ in 0..n {
            v.push(T::get(input));
        }
        v
    }
}

impl<T: Wire> Wire for Box<T> {
    fn put(&self, out: &mut Vec<u8>) {
        (**self).put(out);
    }
    fn get(input: &mut &[u8]) -> Self {
        Box::new(T::get(input))
    }
}

impl<T: Wire> Wire for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            None => put_tag(out, 0),
            Some(x) => {
                put_tag(out, 1);
                x.put(out)
            }
        }
    }
    fn get(input: &mut &[u8]) -> Self {
        match get_tag(input) {
            0 => None,
            1 => Some(T::get(input)),
            tag => panic!("wire: Option tag {tag}"),
        }
    }
}

impl<T: Wire, E: Wire> Wire for Result<T, E> {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Ok(x) => {
                put_tag(out, 0);
                x.put(out)
            }
            Err(e) => {
                put_tag(out, 1);
                e.put(out)
            }
        }
    }
    fn get(input: &mut &[u8]) -> Self {
        match get_tag(input) {
            0 => Ok(T::get(input)),
            1 => Err(E::get(input)),
            tag => panic!("wire: Result tag {tag}"),
        }
    }
}

impl<K: Wire + Ord, V: Wire> Wire for BTreeMap<K, V> {
    fn put(&self, out: &mut Vec<u8>) {
        put_len(out, self.len());
        for (k, v) in self {
            k.put(out);
            v.put(out);
        }
    }
    fn get(input: &mut &[u8]) -> Self {
        let n = get_len(input);
        let mut m = BTreeMap::new();
        for _ in 0..n {
            let k = K::get(input);
            let v = V::get(input);
            m.insert(k, v);
        }
        m
    }
}

pub fn encode<T: Wire>(value: &T) -> Vec<u8> {
    let mut out = Vec::new();
    value.put(&mut out);
    out
}

/// Decodes a whole encoding: bytes left over are an error.
pub fn decode<T: Wire>(mut bytes: &[u8]) -> T {
    let value = T::get(&mut bytes);
    assert!(bytes.is_empty(), "wire: {} bytes left over", bytes.len());
    value
}

/// A malloc'd encoding for the C++ side, which frees it.
pub fn give<T: Wire>(value: &T) -> KitBuf {
    crate::kit::give_slice(&encode(value))
}

/// # Safety
/// `buf` holds an encoding the C++ side malloc'd, and is not used afterwards.
pub unsafe fn take<T: Wire>(buf: KitBuf) -> T {
    let value = decode(crate::kit::slice_from(buf.ptr as *const u8, buf.len));
    crate::kit::free_buf(buf);
    value
}

/// # Safety
/// `ptr` points to `len` bytes, unless `len` is 0.
pub unsafe fn from_raw<T: Wire>(ptr: *const u8, len: usize) -> T {
    decode(crate::kit::slice_from(ptr, len))
}

pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn from_hex<T: Wire>(hex: &str) -> Result<T, String> {
    if hex.len() % 2 != 0 {
        return Err(format!("odd-length hex: {hex}"));
    }
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect::<Result<Vec<u8>, String>>()?;
    let mut input = &bytes[..];
    let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| T::get(&mut input)))
        .map_err(|_| format!("hex that doesn't decode: {hex}"))?;
    if !input.is_empty() {
        return Err(format!("{} bytes left over in {hex}", input.len()));
    }
    Ok(value)
}

/// Compares a value's encoding with a recorded one (a hex string).
pub fn check_hex<T: Wire>(what: &str, expected: &Value, actual: &T) -> Result<(), String> {
    let expected = expected.as_str().ok_or_else(|| format!("{what}: not hex"))?;
    let actual = to_hex(&encode(actual));
    if expected == actual {
        Ok(())
    } else {
        Err(format!("{what}: expected {expected}, got {actual}"))
    }
}
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reports", nargs="+", help="port reports (JSON)")
    parser.add_argument("-o", "--out", required=True, help="output directory")
    parser.add_argument("-I", "--include", action="append", default=[],
                        help="header the C++ shims include (repeatable)")
    parser.add_argument("--scratch", action="append", default=[], metavar="TYPE",
                        help="a type (qualified C++ name) whose borrowed arguments are "
                        "scratch space the callee overwrites before reading: they "
                        "aren't passed, copied or recorded (repeatable)")
    parser.add_argument("--prefix", default="skit",
                        help="prefix of the C symbols and the crate (default skit)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z_]\w*", args.prefix):
        parser.error("--prefix must be an identifier")
    reports = []
    for path in args.reports:
        with open(path) as f:
            report = json.load(f)
        if report.get("version") != REPORT_VERSION:
            parser.error("%s: unsupported report version %r" % (path, report.get("version")))
        reports.append(report)
    kit = Kit(reports, args.include, args.prefix, args.scratch)
    kit.write(args.out)
    bridged = kit.bridged()
    print("%d functions, %d bridged (%d on the C path, %d replayable)" % (
        len(kit.entries), len(bridged), sum(e["c_path"] for e in bridged),
        sum(e["replayable"] for e in bridged)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
