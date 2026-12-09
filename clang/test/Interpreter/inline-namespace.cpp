// REQUIRES: host-supports-jit
// RUN: cat %s | clang-repl | FileCheck %s
//
// Namespace PTU rollback tests.

extern "C" int printf(const char *, ...);

namespace InlineOuter { inline namespace v1 { int inline_val = 9; } }
auto rns6 = printf("inline_val=%d qualified=%d\n", InlineOuter::inline_val, InlineOuter::v1::inline_val);
// CHECK: inline_val=9 qualified=9

namespace InlineOuter { inline namespace v1 { int inline_val2 = 20; struct InlineWidget { int x; }; } } InlineOuter::InlineWidget bad_widget; bad_widget.y = 1;
namespace InlineOuter { inline namespace v1 { int inline_val2 = 30; struct InlineWidget { int x; }; } }
InlineOuter::InlineWidget good_widget; good_widget.x = 42;
auto rns8 = printf("inline_val2=%d good_widget_x=%d\n", InlineOuter::inline_val2, good_widget.x);
// CHECK: inline_val2=30 good_widget_x=42

%quit