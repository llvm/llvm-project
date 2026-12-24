"""MIR test utility functions for UpdateTestChecks scripts."""

import re
import sys
from UpdateTestChecks import common
from UpdateTestChecks.common import (
    CHECK_RE,
    warn,
)

IR_FUNC_NAME_RE = re.compile(
    r"^\s*define\s+(?:internal\s+)?[^@]*@(?P<func>[A-Za-z0-9_.]+)\s*\("
)
IR_PREFIX_DATA_RE = re.compile(r"^ *(;|$)")
MIR_FUNC_NAME_RE = re.compile(r" *name: *(?P<func>[A-Za-z0-9_.-]+)")
MIR_BODY_BEGIN_RE = re.compile(r" *body: *\|")
MIR_BASIC_BLOCK_RE = re.compile(r" *bb\.[0-9]+.*:$")
MIR_PREFIX_DATA_RE = re.compile(r"^ *(;|bb.[0-9].*: *$|[a-z]+:( |$)|$)")

STRICT_WHITESPACE_RE = re.compile(r"--?strict-whitespace(=true|=1)?")
MATCH_FULL_LINES_RE = re.compile(r"--?match-full-lines(=true|=1)?")

VREG_RE = re.compile(r"(%[0-9]+)(?:\.[a-z0-9_]+)?(?::[a-z0-9_]+)?(?:\([<>a-z0-9 ]+\))?")
MI_FLAGS_STR = (
    r"(frame-setup |frame-destroy |nnan |ninf |nsz |arcp |contract |afn "
    r"|reassoc |nuw |nsw |exact |nofpexcept |nomerge |unpredictable "
    r"|noconvergent |nneg |disjoint |nusw |samesign |inbounds |lr-split "
    r"|nonnull )*"
)
VREG_DEF_FLAGS_STR = r"(?:dead |undef )*"

# Pattern to match the defined vregs and the opcode of an instruction that
# defines vregs. Opcodes starting with a lower-case 't' are allowed to match
# ARM's thumb instructions, like tADDi8 and t2ADDri.
VREG_DEF_RE = re.compile(
    r"^ *(?P<vregs>{2}{0}(?:, {2}{0})*) = "
    r"{1}(?P<opcode>[A-Zt][A-Za-z0-9_]+)".format(
        VREG_RE.pattern, MI_FLAGS_STR, VREG_DEF_FLAGS_STR
    )
)

MIR_FUNC_RE = re.compile(
    r"^---$"
    r"\n"
    r"^ *name: *(?P<func>[A-Za-z0-9_.-]+)$"
    r".*?"
    r"(?:^ *fixedStack: *(\[\])? *\n"
    r"(?P<fixedStack>.*?)\n?"
    r"^ *stack:"
    r".*?)?"
    r"^ *body: *\|\n"
    r"(?P<body>.*?)\n"
    r"^\.\.\.$",
    flags=(re.M | re.S),
)

# A marker inserted into a filtered MIR function body to record that one or more
# lines were removed by --filter between two retained lines. When emitting
# checks, the retained line that follows a marker is printed as CHECK (rather
# than CHECK-NEXT) because it is not guaranteed to immediately follow the
# previous match in the tool output.
MIR_FILTER_GAP_MARKER = "; UTC-MIR-FILTER-GAP"

# A FileCheck variable for a vreg, as vreg mangling writes its definition
# ("[[COPY:%[0-9]+]]") and its uses ("[[COPY]]").
MIR_VREG_VAR_RE = re.compile(r"\[\[(?P<name>[A-Za-z0-9_]+)(?P<def>:%\[0-9\]\+)?\]\]")


def filter_mir_body(body, filters):
    """Filter a MIR function body while keeping the generated checks correct.

    Behaves like common.do_filter, with three MIR-specific adjustments that make
    --filter usable for tests whose interesting instructions are scattered
    through the function:

      * Basic block label lines are always retained.  This keeps the check
        comments at the block-level indentation (so the surrounding "body: |"
        block scalar stays valid) and documents the control-flow structure.
      * A marker line is inserted wherever one or more lines were removed
        between two retained lines.  add_mir_check_lines turns the retained line
        after a marker into a CHECK instead of a CHECK-NEXT, since filtered-out
        instructions may sit between the two matches in the tool output.
      * A blank line right after removed lines is removed too.  Blank lines
        are always checked with CHECK-NEXT, which would be wrong there, and a
        CHECK for one would match any blank line.
    """
    if not filters:
        return body
    if common.has_filter_out_after(filters):
        lines = common.filter_out_after(body, filters)
    else:
        lines = body.splitlines()
    result = []
    have_gap = False
    for line in lines:
        keep = common.apply_filters(line, filters) or bool(
            MIR_BASIC_BLOCK_RE.match(line)
        )
        if not keep or (have_gap and not line.strip()):
            have_gap = True
            continue
        if have_gap and result:
            result.append(MIR_FILTER_GAP_MARKER)
        result.append(line)
        have_gap = False
    return "\n".join(define_vregs_of_removed_defs(result))


def define_vregs_of_removed_defs(lines):
    """Make the first use of each vreg whose def was filtered out define it.

    Vreg mangling runs before filtering, so a use refers to the FileCheck
    variable that the vreg's def defines.  When the def is filtered out but a
    use is kept, FileCheck rejects the use as undefined, or, without
    --enable-var-scope, matches it against a value from an earlier function.
    """
    defined = set()
    result = []
    for line in lines:
        pieces = []
        last = 0
        for m in MIR_VREG_VAR_RE.finditer(line):
            name = m.group("name")
            if not m.group("def") and name not in defined:
                pieces += [line[last : m.start()], "[[{}:%[0-9]+]]".format(name)]
                last = m.end()
            defined.add(name)
        result.append("".join(pieces) + line[last:])
    return result


def build_function_info_dictionary(
    test, raw_tool_output, triple, prefixes, func_dict, verbose, filters=None
):
    for m in MIR_FUNC_RE.finditer(raw_tool_output):
        func = m.group("func")
        fixedStack = m.group("fixedStack")
        body = m.group("body")
        if verbose:
            print("Processing function: {}".format(func), file=sys.stderr)
            for l in body.splitlines():
                print("  {}".format(l), file=sys.stderr)

        # Vreg mangling
        mangled = []
        vreg_map = {}
        for func_line in body.splitlines(keepends=True):
            m = VREG_DEF_RE.match(func_line)
            if m:
                for vreg in VREG_RE.finditer(m.group("vregs")):
                    if vreg.group(1) in vreg_map:
                        name = vreg_map[vreg.group(1)]
                    else:
                        name = mangle_vreg(m.group("opcode"), vreg_map.values())
                        vreg_map[vreg.group(1)] = name
                    func_line = func_line.replace(
                        vreg.group(1), "[[{}:%[0-9]+]]".format(name), 1
                    )
            for number, name in vreg_map.items():
                func_line = re.sub(
                    r"{}\b".format(number), "[[{}]]".format(name), func_line
                )
            mangled.append(func_line)
        body = "".join(mangled)
        filtered_body = filter_mir_body(body, filters)

        for prefix in prefixes:
            info = common.function_body(
                filtered_body, fixedStack, None, None, None, None, ginfo=None
            )
            if func in func_dict[prefix]:
                if (
                    not func_dict[prefix][func]
                    or func_dict[prefix][func].scrub != info.scrub
                    or func_dict[prefix][func].extrascrub != info.extrascrub
                ):
                    func_dict[prefix][func] = None
            else:
                func_dict[prefix][func] = info


def mangle_vreg(opcode, current_names):
    base = opcode
    # Simplify some common prefixes and suffixes
    if opcode.startswith("G_"):
        base = base[len("G_") :]
    if opcode.endswith("_PSEUDO"):
        base = base[: len("_PSEUDO")]
    # Shorten some common opcodes with long-ish names
    base = dict(
        IMPLICIT_DEF="DEF",
        GLOBAL_VALUE="GV",
        CONSTANT="C",
        FCONSTANT="C",
        MERGE_VALUES="MV",
        UNMERGE_VALUES="UV",
        INTRINSIC="INT",
        INTRINSIC_W_SIDE_EFFECTS="INT",
        INSERT_VECTOR_ELT="IVEC",
        EXTRACT_VECTOR_ELT="EVEC",
        SHUFFLE_VECTOR="SHUF",
    ).get(base, base)
    # Avoid ambiguity when opcodes end in numbers
    if len(base.rstrip("0123456789")) < len(base):
        base += "_"

    i = 0
    for name in current_names:
        if name.rstrip("0123456789") == base:
            i += 1
    if i:
        return "{}{}".format(base, i)
    return base


def find_mir_functions_with_one_bb(lines, verbose=False):
    result = []
    cur_func = None
    bbs = 0
    for line in lines:
        m = MIR_FUNC_NAME_RE.match(line)
        if m:
            if bbs == 1:
                result.append(cur_func)
            cur_func = m.group("func")
            bbs = 0
        m = MIR_BASIC_BLOCK_RE.match(line)
        if m:
            bbs += 1
    if bbs == 1:
        result.append(cur_func)
    return result


def add_mir_checks_for_function(
    test,
    output_lines,
    run_list,
    func_dict,
    func_name,
    single_bb,
    print_fixed_stack,
    first_check_is_next,
    at_the_function_name,
    check_indent=None,
):
    printed_prefixes = set()
    for run in run_list:
        for prefix in run[0]:
            if prefix in printed_prefixes:
                break
            # func_info can be empty if there was a prefix conflict.
            if not func_dict[prefix].get(func_name):
                continue
            if printed_prefixes:
                # Add some space between different check prefixes.
                indent = len(output_lines[-1]) - len(output_lines[-1].lstrip(" "))
                output_lines.append(" " * indent + ";")
            printed_prefixes.add(prefix)
            # Shared checks must match every RUN using this prefix.
            strict_whitespace = match_full_lines = exact_whitespace = False
            for prefixes, run_line, *_ in run_list:
                if prefix not in prefixes:
                    continue
                args = run_line.filecheck.args
                strict = any(STRICT_WHITESPACE_RE.fullmatch(str(arg)) for arg in args)
                full = any(MATCH_FULL_LINES_RE.fullmatch(str(arg)) for arg in args)
                strict_whitespace |= strict
                match_full_lines |= full
                # Both flags must be on the same RUN to require exact whitespace.
                exact_whitespace |= strict and full
            add_mir_check_lines(
                test,
                output_lines,
                prefix,
                ("@" if at_the_function_name else "") + func_name,
                single_bb,
                func_dict[prefix][func_name],
                print_fixed_stack,
                first_check_is_next,
                strict_whitespace,
                match_full_lines,
                exact_whitespace,
                check_indent,
            )
            break
        else:
            warn(
                "Found conflicting asm for function: {}".format(func_name),
                test_file=test,
            )
    return output_lines


def add_mir_check_lines(
    test,
    output_lines,
    prefix,
    func_name,
    single_bb,
    func_info,
    print_fixed_stack,
    first_check_is_next,
    strict_whitespace,
    match_full_lines,
    exact_whitespace,
    check_indent=None,
):
    func_body = str(func_info).splitlines()
    if single_bb:
        # Don't bother checking the basic block label for a single BB
        func_body.pop(0)

    # A gap marker carries no information before the first retained line, and
    # popping the basic block label above may have exposed one.  Drop any such
    # leading markers so indentation is computed from a real instruction line.
    while func_body and func_body[0] == MIR_FILTER_GAP_MARKER:
        func_body.pop(0)

    if not func_body:
        warn(
            "Function has no instructions to check: {}".format(func_name),
            test_file=test,
        )
        return

    first_line = func_body[0]
    indent = len(first_line) - len(first_line.lstrip(" "))
    # A check comment, indented the appropriate amount
    if check_indent is not None:
        check = "{}; {}".format(check_indent, prefix)
    else:
        check = "{:>{}}; {}".format("", indent, prefix)

    separator = "{{ +}}" if strict_whitespace else " "
    space = "" if exact_whitespace else " "
    output_lines.append(f"{check}-LABEL:{space}name:{separator}{func_name}")

    if print_fixed_stack:
        stack_lines = func_info.extrascrub.splitlines()
        suffix = separator + "[]" if match_full_lines and not stack_lines else ""
        output_lines.append(f"{check}:{space}fixedStack:{suffix}")
        for stack_line in stack_lines:
            if exact_whitespace:
                # Protect trailing spaces in wrapped YAML from trimming.
                stack_line = re.sub(r" +$", "{{ +}}", stack_line)
            output_lines.append(f"{check}-NEXT:{space}{stack_line}")

    first_check = not first_check_is_next
    for func_line in func_body:
        if func_line == MIR_FILTER_GAP_MARKER:
            # One or more lines were filtered out here, so the next retained
            # line is not necessarily adjacent to the previous match: emit it as
            # CHECK rather than CHECK-NEXT.
            first_check = True
            continue
        if not func_line.strip():
            # The mir printer prints leading whitespace so we can't use CHECK-EMPTY:
            output_lines.append(check + "-NEXT:" + space + "{{" + func_line + "$}}")
            continue
        filecheck_directive = check if first_check else check + "-NEXT"
        first_check = False
        pattern = func_line if exact_whitespace else func_line[indent:].rstrip()
        output_lines.append(f"{filecheck_directive}:{space}{pattern}")


def should_add_mir_line_to_output(input_line, prefix_set):
    # Skip any check lines that we're handling as well as comments
    m = CHECK_RE.match(input_line)
    if (m and m.group(1) in prefix_set) or input_line.strip() == ";":
        return False
    return True


def add_mir_checks(
    input_lines,
    prefix_set,
    autogenerated_note,
    test,
    run_list,
    func_dict,
    print_fixed_stack,
    first_check_is_next,
    at_the_function_name,
):
    simple_functions = find_mir_functions_with_one_bb(input_lines)

    output_lines = []
    output_lines.append(autogenerated_note)

    func_name = None
    state = "toplevel"
    for input_line in input_lines:
        if common.UTC_ADVERT in input_line:
            # Discard any previous autogenerated note.  Matching on the advert
            # text (rather than the exact note) ensures a stale note is dropped
            # even when the arguments differ, e.g. when --filter was added.
            continue

        if state == "toplevel":
            m = IR_FUNC_NAME_RE.match(input_line)
            if m:
                state = "ir function prefix"
                func_name = m.group("func")
            if input_line.rstrip("| \r\n") == "---":
                state = "document"
            output_lines.append(input_line)
        elif state == "document":
            m = MIR_FUNC_NAME_RE.match(input_line)
            if m:
                state = "mir function metadata"
                func_name = m.group("func")
            if input_line.strip() == "...":
                state = "toplevel"
                func_name = None
            if should_add_mir_line_to_output(input_line, prefix_set):
                output_lines.append(input_line)
        elif state == "mir function metadata":
            if should_add_mir_line_to_output(input_line, prefix_set):
                output_lines.append(input_line)
            m = MIR_BODY_BEGIN_RE.match(input_line)
            if m:
                if func_name in simple_functions:
                    # If there's only one block, put the checks inside it
                    state = "mir function prefix"
                    continue
                state = "mir function body"
                add_mir_checks_for_function(
                    test,
                    output_lines,
                    run_list,
                    func_dict,
                    func_name,
                    single_bb=False,
                    print_fixed_stack=print_fixed_stack,
                    first_check_is_next=first_check_is_next,
                    at_the_function_name=at_the_function_name,
                )
        elif state == "mir function prefix":
            m = MIR_PREFIX_DATA_RE.match(input_line)
            if not m:
                state = "mir function body"
                add_mir_checks_for_function(
                    test,
                    output_lines,
                    run_list,
                    func_dict,
                    func_name,
                    single_bb=True,
                    print_fixed_stack=print_fixed_stack,
                    first_check_is_next=first_check_is_next,
                    at_the_function_name=at_the_function_name,
                )

            if should_add_mir_line_to_output(input_line, prefix_set):
                output_lines.append(input_line)
        elif state == "mir function body":
            if input_line.strip() == "...":
                state = "toplevel"
                func_name = None
            if should_add_mir_line_to_output(input_line, prefix_set):
                output_lines.append(input_line)
        elif state == "ir function prefix":
            m = IR_PREFIX_DATA_RE.match(input_line)
            if not m:
                state = "ir function body"
                add_mir_checks_for_function(
                    test,
                    output_lines,
                    run_list,
                    func_dict,
                    func_name,
                    single_bb=False,
                    print_fixed_stack=print_fixed_stack,
                    first_check_is_next=first_check_is_next,
                    at_the_function_name=at_the_function_name,
                )

            if should_add_mir_line_to_output(input_line, prefix_set):
                output_lines.append(input_line)
        elif state == "ir function body":
            if input_line.strip() == "}":
                state = "toplevel"
                func_name = None
            if should_add_mir_line_to_output(input_line, prefix_set):
                output_lines.append(input_line)
    return output_lines
