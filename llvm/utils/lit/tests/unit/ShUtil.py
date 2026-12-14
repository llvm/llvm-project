# RUN: %{python} %s

import unittest

from lit.ShCommands import GlobItem
from lit.ShUtil import Command, Pipeline, Seq, ShLexer, ShParseError, ShParser


class TestShLexer(unittest.TestCase):
    def lex(self, str, *args, **kwargs):
        return list(ShLexer(str, *args, **kwargs).lex())

    def test_basic(self):
        self.assertEqual(
            self.lex("a|b>c&d<e;f"),
            ["a", ("|",), "b", (">",), "c", ("&",), "d", ("<",), "e", (";",), "f"],
        )

    def test_redirection_tokens(self):
        self.assertEqual(self.lex("a2>c"), ["a2", (">",), "c"])
        self.assertEqual(self.lex("a 2>c"), ["a", (">", 2), "c"])

    def test_quoting(self):
        self.assertEqual(self.lex(""" 'a' """), ["a"])
        self.assertEqual(self.lex(""" "hello\\"world" """), ['hello"world'])
        self.assertEqual(self.lex(""" "hello\\'world" """), ["hello\\'world"])
        self.assertEqual(self.lex(""" "hello\\\\world" """), ["hello\\world"])
        self.assertEqual(self.lex(""" he"llo wo"rld """), ["hello world"])
        self.assertEqual(self.lex(""" a\\ b a\\\\b """), ["a b", "a\\b"])
        self.assertEqual(self.lex(""" "" "" """), ["", ""])
        self.assertEqual(self.lex(""" a\\ b """, win32Escapes=True), ["a\\", "b"])
        self.assertEqual(self.lex('"\\$y = 11"'), ["$y = 11"])
        self.assertEqual(self.lex('"expr \\$y = 11"'), ["expr $y = 11"])
        self.assertEqual(self.lex("'\\$y = 11'"), ["\\$y = 11"])
        self.assertEqual(self.lex("'expr \\$y = 11'"), ["expr \\$y = 11"])

    def test_glob(self):
        self.assertEqual(self.lex("*.txt"), [GlobItem("*.txt")])
        self.assertNotEqual(GlobItem("*.txt"), GlobItem("*.c"))
        self.assertNotEqual(GlobItem("*.txt"), "*.txt")

    def test_errors(self):
        for bad in ("'unterminated", '"unterminated', "a\\", '"a\\', '"\\'):
            with self.assertRaises(ShParseError):
                self.lex(bad)


class TestShParse(unittest.TestCase):
    def parse(self, str):
        return ShParser(str).parse()

    def test_basic(self):
        self.assertEqual(
            self.parse("echo hello"), Pipeline([Command(["echo", "hello"], [])], False)
        )
        self.assertEqual(
            self.parse('echo ""'), Pipeline([Command(["echo", ""], [])], False)
        )
        self.assertEqual(
            self.parse("""echo -DFOO='a'"""),
            Pipeline([Command(["echo", "-DFOO=a"], [])], False),
        )
        self.assertEqual(
            self.parse('echo -DFOO="a"'),
            Pipeline([Command(["echo", "-DFOO=a"], [])], False),
        )

    def test_redirection(self):
        self.assertEqual(
            self.parse("echo hello > c"),
            Pipeline([Command(["echo", "hello"], [(((">"),), "c")])], False),
        )
        self.assertEqual(
            self.parse("echo hello > c >> d"),
            Pipeline(
                [Command(["echo", "hello"], [((">",), "c"), ((">>",), "d")])], False
            ),
        )
        self.assertEqual(
            self.parse("a 2>&1"), Pipeline([Command(["a"], [((">&", 2), "1")])], False)
        )

    def test_pipeline(self):
        self.assertEqual(
            self.parse("a | b"),
            Pipeline([Command(["a"], []), Command(["b"], [])], False),
        )

        self.assertEqual(
            self.parse("a | b | c"),
            Pipeline(
                [Command(["a"], []), Command(["b"], []), Command(["c"], [])], False
            ),
        )
        self.assertNotEqual(
            Pipeline([Command(["a"], [])], False, pipe_err=False),
            Pipeline([Command(["a"], [])], False, pipe_err=True),
        )

    def test_list(self):
        self.assertEqual(
            self.parse("a ; b"),
            Seq(
                Pipeline([Command(["a"], [])], False),
                ";",
                Pipeline([Command(["b"], [])], False),
            ),
        )

        self.assertEqual(
            self.parse("a & b"),
            Seq(
                Pipeline([Command(["a"], [])], False),
                "&",
                Pipeline([Command(["b"], [])], False),
            ),
        )

        self.assertEqual(
            self.parse("a && b"),
            Seq(
                Pipeline([Command(["a"], [])], False),
                "&&",
                Pipeline([Command(["b"], [])], False),
            ),
        )

        self.assertEqual(
            self.parse("a || b"),
            Seq(
                Pipeline([Command(["a"], [])], False),
                "||",
                Pipeline([Command(["b"], [])], False),
            ),
        )

        self.assertEqual(
            self.parse("a && b || c"),
            Seq(
                Seq(
                    Pipeline([Command(["a"], [])], False),
                    "&&",
                    Pipeline([Command(["b"], [])], False),
                ),
                "||",
                Pipeline([Command(["c"], [])], False),
            ),
        )

        self.assertEqual(
            self.parse("a; b"),
            Seq(
                Pipeline([Command(["a"], [])], False),
                ";",
                Pipeline([Command(["b"], [])], False),
            ),
        )

    def test_to_shell(self):
        cases = (
            "echo hello",
            "echo ''",
            "echo 'a b' *.txt",
            "opt '-passes=print<cost-model>' < %s 2>&1 | FileCheck %s",
            "a 2>&- > 'out file.txt'",
            "a && b || c ; d",
        )
        for s in cases:
            parsed = self.parse(s)
            self.assertEqual(parsed.to_shell(), s)
            self.assertEqual(self.parse(parsed.to_shell()), parsed)
        # Single quotes inside an argument are quoted via shlex.quote, which
        # still round-trips through ShParser.
        with_single_quote = self.parse('echo "\'"')
        self.assertEqual(self.parse(with_single_quote.to_shell()), with_single_quote)
        self.assertEqual(Pipeline([Command(["a"], [])], negate=True).to_shell(), "! a")

    def test_errors(self):
        for bad in ("", "| a", "a |", "a >", "a > | b", "a &&"):
            with self.assertRaises(ShParseError):
                self.parse(bad)


if __name__ == "__main__":
    unittest.main()
