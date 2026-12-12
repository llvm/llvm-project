// Check that __has_include, __has_include_next and __has_embed do not look up
// the file in an operand whose value is not used, like GCC, so the file does
// not end up in the dependency output.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang -std=c23 -fsyntax-only -MD -MF %t/deps -MT out \
// RUN:   -I %t/inc -I %t/next --embed-dir=%t/embed %t/main.c
// RUN: FileCheck --input-file=%t/deps --implicit-check-not=skipped %s

// CHECK: out:
// CHECK: main.c
// CHECK: inc{{[/\\]}}live-or.h
// CHECK: inc{{[/\\]}}live-cond.h
// CHECK: embed{{[/\\]}}live-embed.bin
// CHECK: inc{{[/\\]}}live-macro-arg.h
// CHECK: inc{{[/\\]}}live-macro-body.h
// CHECK: inc{{[/\\]}}live-limit.h
// CHECK: inc{{[/\\]}}next.h
// CHECK: next{{[/\\]}}live-next.h

//--- main.c
#if 0 && __has_include("skipped-and.h")
#endif
#if 1 || __has_include("skipped-or.h")
#endif
#if 0 ? __has_include("skipped-true.h") : 0
#endif
#if 1 ? 0 : __has_include("skipped-false.h")
#endif
#if 0 && (1 + !__has_include("skipped-nested.h"))
#endif
#if 0 && __has_embed(<skipped-embed.bin>)
#endif
#define AND_BODY 0 && __has_include("skipped-macro-body.h")
#if AND_BODY
#endif

#if !(0 && 1 || __has_include("live-or.h"))
#error live-or.h not found
#endif
#if !(1 ? __has_include("live-cond.h") : 0)
#error live-cond.h not found
#endif
#if __has_embed(<live-embed.bin>) == __STDC_EMBED_NOT_FOUND__
#error live-embed.bin not found
#endif
// A macro argument is expanded before it is known which operand it ends up in.
#define OR_ARG(x) 1 || (x)
#if !(0 && OR_ARG(__has_include("live-macro-arg.h")))
#error live-macro-arg.h not found
#endif
#define OR_BODY 1 || __has_include("live-macro-body.h")
#if !(0 && OR_BODY)
#error live-macro-body.h not found
#endif
// The limit of a __has_embed is still evaluated and checked, so it must not be
// negative here, even though the __has_embed itself is not evaluated.
#if 0 && __has_embed(<skipped-limit.bin> limit(__has_include("live-limit.h") - 1))
#endif

#include "next.h"

//--- inc/next.h
#if 0 && __has_include_next(<skipped-next.h>)
#endif
#if !__has_include_next(<live-next.h>)
#error live-next.h not found
#endif

//--- inc/skipped-and.h
//--- inc/skipped-or.h
//--- inc/skipped-true.h
//--- inc/skipped-false.h
//--- inc/skipped-nested.h
//--- inc/skipped-macro-body.h
//--- inc/live-or.h
//--- inc/live-cond.h
//--- inc/live-macro-arg.h
//--- inc/live-macro-body.h
//--- inc/live-limit.h
//--- next/skipped-next.h
//--- next/live-next.h
//--- embed/skipped-embed.bin
//--- embed/skipped-limit.bin
//--- embed/live-embed.bin
