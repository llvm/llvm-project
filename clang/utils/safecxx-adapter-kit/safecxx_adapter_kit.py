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
        self.scalar_only = False


class Kit:
    def __init__(self, reports, includes, prefix):
        self.includes = includes
        self.prefix = prefix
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

    def type_of(self, t):
        if t[0] == "named" and not t[2]:
            return self.types.get(t[1])
        return None

    def is_plain_value(self, t):
        if t[0] == "scalar":
            return True
        info = self.type_of(t)
        return info is not None and info.shape == "plain"

    def c_type(self, t):
        if t[0] == "scalar":
            return SCALARS[t[1]]
        return self.prefix + "_" + symbol_name(t[1])

    def cxx_type(self, t, spelled=None):
        if t[0] == "scalar":
            return spelled or SCALARS[t[1]]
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
        elif t[0] == "ref" and (self.is_plain_value(t[3]) or (
                self.type_of(t[3]) is not None and self.type_of(t[3]).shape == "opaque")):
            r["shape"] = "ref"
            r["lifetime"] = t[1]
            r["mutable"] = t[2]
            r["replayable"] = self.is_plain_value(t[3])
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
            order.append(info)

        def visit_type(t):
            while t[0] in ("ref", "slice", "array"):
                t = t[3] if t[0] == "ref" else t[1]
            if t[0] == "named":
                visit(t[1])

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
            "rust/src/replay.rs": self.rust_replay(),
            "rust/src/bin/replay.rs": REPLAY_BIN_RS.replace("crate_root", self.prefix + "_port"),
        }
        for path, text in files.items():
            with open(os.path.join(out, path), "w") as f:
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
            if e["bridged"]:
                item["shim"] = e["shim"]
                item["export"] = e["export"]
                item["c_path"] = e["c_path"]
                item["c_path_reasons"] = e["c_path_reasons"]
                item["replayable"] = e["replayable"]
                item["params"] = [
                    {"name": p["name"], "rust": p["rust"], "boundary": self.c_params_text(p)}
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
        return ("" if r["mutable"] else "const ") + self.c_type(t[3]) + "*"

    def c_signature(self, e, symbol):
        params = [self.c_params_text(p) for p in e["params"]]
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
            else:
                out.append("/* %s, used only through pointers. */" % info.name)
                out.append("typedef struct %s %s;" % (c_name, c_name))
            out.append("")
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
        const = "" if p["mutable"] else "const "
        if p["shape"] == "slice":
            return [const + self.cxx_type(p["elem"], p["cxx_spelled"]) + "* " + name + "_ptr",
                    "size_t " + name + "_len"]
        return [const + self.cxx_type(t[3], p.get("cxx_spelled")) + "* " + name]

    def cxx_argument(self, p):
        """The C++ expression that passes a shim parameter to the function."""
        name = p["cxx_name"]
        if p["shape"] in ("scalar", "value"):
            return name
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
        return ("" if r["mutable"] else "const ") + self.cxx_type(t[3]) + "*"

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

    def cxx_record_value(self, p):
        """C++ statements appending a parameter's current value."""
        name = p["cxx_name"]
        if p["shape"] in ("scalar", "value"):
            return self.json_put(p["type"], name)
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
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <cstdio>",
            "#include <cstdlib>",
            "#include <cmath>",
            "#include <string>",
            "#include <type_traits>",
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
            'extern "C" {',
            "",
        ]
        for e in self.bridged():
            decls = [d for p in e["params"] for d in self.cxx_param_decls(p)]
            result_type = self.cxx_result_type(e["result"])
            out.append("// %s" % e["name"])
            out.append("%s %s(%s) {" % (result_type, e["shim"], ", ".join(decls)))
            call = self.cxx_call(e)
            if not e["replayable"]:
                out.append("  return %s;" % call if result_type != "void" else "  %s;" % call)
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
            out.append("#ifdef SAFECXX_KIT_RECORD")
            out.append("  " + self.cxx_literal(',"after":['))
            for i, p in enumerate(e["params"]):
                if i:
                    out.append("  " + self.cxx_literal(","))
                if p.get("mutable"):
                    out.append("  " + self.cxx_record_value(p))
                else:
                    out.append("  " + self.cxx_literal("null"))
            out.append("  " + self.cxx_literal('],"result":'))
            r = e["result"]
            if r["shape"] == "unit":
                out.append("  " + self.cxx_literal("null"))
            elif r["shape"] == "ref":
                out.append("  " + self.json_put(r["type"][3], "*result"))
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
            "#include <cstddef>",
            "#include <cstdint>",
        ]
        for inc in self.includes:
            out.append('#include "%s"' % inc)
        out += ["#feature on safety", "", 'extern "C" {']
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
            for p in e["params"]:
                if p["receiver"]:
                    if p["explicit_receiver"]:
                        params.append(("" if p["mutable"] else "const ") + "self^")
                    args.append("&*self" if p["explicit_receiver"] else "this")
                    continue
                params.append("%s %s" % (p["cxx_type_text"], p["name"]))
                if p["shape"] in ("scalar", "value"):
                    args.append(p["name"])
                elif p["shape"] == "slice":
                    args.append("(*%s)~as_pointer, (*%s)~length" % (p["name"], p["name"]))
                else:
                    args.append("&*" + p["name"])
            call = "%s(%s)" % (e["export"], ", ".join(args))
            result_type = fn["result"]["type"]
            if e["result"]["shape"] == "ref":
                call = "*" + call
            qualifiers = " safe" if fn["safe"] else ""
            recv = e["params"][0] if e["params"] and e["params"][0]["receiver"] else None
            if recv and not recv["explicit_receiver"] and not recv["mutable"]:
                qualifiers = " const" + qualifiers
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
                else:
                    out.append("%s#[repr(C)]" % pad)
                    out.append("%spub struct %s {" % (pad, name))
                    out.append("%s    _opaque: [u8; 0]," % pad)
                    out.append("%s    _marker: core::marker::PhantomData<(*mut u8, core::marker::PhantomPinned)>," % pad)
                    out.append("%s}" % pad)
                out.append("")

        emit(tree, 0)
        out.append("")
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
        return "\n".join(out)

    def rust_ffi_params(self, e):
        params = []
        for p in e["params"]:
            t = p["type"]
            name = rust_ident(p["cxx_name"])
            if p["shape"] in ("scalar", "value"):
                params.append("%s: %s" % (name, rust_spelling(t, "crate::types::")))
            elif p["shape"] == "slice":
                ptr = "*mut " if p["mutable"] else "*const "
                params.append("%s_ptr: %s%s" % (p["cxx_name"], ptr,
                                                rust_spelling(p["elem"], "crate::types::")))
                params.append("%s_len: usize" % p["cxx_name"])
            else:
                ptr = "*mut " if p["mutable"] else "*const "
                params.append("%s: %s%s" % (name, ptr, rust_spelling(t[3], "crate::types::")))
        return params

    def rust_ffi_result(self, r):
        t = r["type"]
        if r["shape"] == "unit":
            return ""
        if r["shape"] == "ref":
            return " -> " + ("*mut " if r["mutable"] else "*const ") + \
                rust_spelling(t[3], "crate::types::")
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
            if p["shape"] in ("scalar", "value"):
                args.append(name)
            elif p["shape"] == "slice":
                if p["mutable"]:
                    args.append("%s.as_mut_ptr(), %s.len()" % (name, name))
                else:
                    args.append("%s.as_ptr(), %s.len()" % (name, name))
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
            call = "crate::ffi::%s(%s)" % (e["shim"], ", ".join(self.rust_ffi_args(e, "self_")))
            r = e["result"]
            if r["shape"] == "ref":
                call = ("&mut *" if r["mutable"] else "&*") + call
            out.append("    // SAFETY: the shim calls the C++ function with these arguments;")
            out.append("    // a returned borrow lives as long as the signature says, which")
            out.append("    // the C++ borrow checker verified.")
            out.append("    unsafe { %s }" % call)
            out.append("}")
            out.append("")
        return "\n".join(out)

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
            for p in e["params"]:
                name = rust_ident(p["cxx_name"])
                if p["shape"] in ("scalar", "value"):
                    args.append(name)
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
                else:
                    args.append(("&mut *%s" if p["mutable"] else "&*%s") % name)
            call = "%s(%s)" % (self.rust_port_path(e), ", ".join(args))
            r = e["result"]
            if r["shape"] == "ref":
                call = ("%s as *mut _" if r["mutable"] else "%s as *const _") % call
            out.append("    " + call)
            out.append("}")
            out.append("")
        return "\n".join(out)

    def rust_replay(self):
        out = [
            "//! Replays calls recorded by the C++ shims against the port and",
            "//! compares results and the final values of mutable borrows.",
            "#![allow(unused_mut, unused_variables, clippy::all)]",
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
            for i, p in enumerate(e["params"]):
                local = "a%d" % i
                if p["shape"] == "slice":
                    ty = "Vec<%s>" % rust_spelling(p["elem"])
                elif p["shape"] == "ref":
                    ty = rust_spelling(p["type"][3])
                else:
                    ty = rust_spelling(p["type"])
                out.append('            let mut %s: %s = Json::from_json(&args[%d]).ok_or("argument %d")?;'
                           % (local, ty, i, i))
                if p["shape"] in ("scalar", "value"):
                    call_args.append(local)
                elif p["mutable"]:
                    call_args.append("&mut " + local + ("[..]" if p["shape"] == "slice" else ""))
                    checks.append((i, local))
                else:
                    call_args.append("&" + local + ("[..]" if p["shape"] == "slice" else ""))
            path = self.rust_port_path(e)
            out.append("            let result = %s(%s);" % (path, ", ".join(call_args)))
            if e["result"]["shape"] == "ref":
                out.append("            let result = (*result).to_json();")
            else:
                out.append("            let result = result.to_json();")
            out.append('            crate::json::check("result", expected, &result)?;')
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
pub mod cxx;
pub mod exports;
pub mod ffi;
pub mod json;
pub mod port;
pub mod replay;
pub mod types;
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
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reports", nargs="+", help="port reports (JSON)")
    parser.add_argument("-o", "--out", required=True, help="output directory")
    parser.add_argument("-I", "--include", action="append", default=[],
                        help="header the C++ shims include (repeatable)")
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
    kit = Kit(reports, args.include, args.prefix)
    kit.write(args.out)
    bridged = kit.bridged()
    print("%d functions, %d bridged (%d on the C path, %d replayable)" % (
        len(kit.entries), len(bridged), sum(e["c_path"] for e in bridged),
        sum(e["replayable"] for e in bridged)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
