from __future__ import annotations

import abc
import itertools
import os
from collections.abc import Iterable
from json import JSONEncoder
from typing import TYPE_CHECKING

from lit.BooleanExpression import BooleanExpression
from lit.TestTimes import read_test_times

if TYPE_CHECKING:
    import argparse

    # Only needed for annotations. Importing them at runtime would create a
    # circular import.
    import lit.LitConfig
    import lit.TestingConfig

    # Values that can be written to the JSON output.
    JSONScalar = None | bool | int | float | str
    JSONValue = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]

# Test result codes.


class ResultCode:
    """Test result codes."""

    # All result codes (including user-defined ones) in declaration order
    _all_codes: list[ResultCode] = []

    @staticmethod
    def all_codes() -> list[ResultCode]:
        return ResultCode._all_codes

    # We override __new__ and __getnewargs__ to ensure that pickling still
    # provides unique ResultCode objects in any particular instance.
    _instances: dict[str, ResultCode] = {}

    def __new__(cls, name: str, label: str, isFailure: bool) -> ResultCode:
        res = cls._instances.get(name)
        if res is None:
            cls._instances[name] = res = super().__new__(cls)
        return res

    def __getnewargs__(self) -> tuple[str, str, bool]:
        return (self.name, self.label, self.isFailure)

    def __init__(self, name: str, label: str, isFailure: bool) -> None:
        self.name = name
        self.label = label
        self.isFailure = isFailure
        ResultCode._all_codes.append(self)

    def __repr__(self) -> str:
        return "%s%r" % (self.__class__.__name__, (self.name, self.isFailure))


# Successes
EXCLUDED = ResultCode("EXCLUDED", "Excluded", False)
SKIPPED = ResultCode("SKIPPED", "Skipped", False)
UNSUPPORTED = ResultCode("UNSUPPORTED", "Unsupported", False)
PASS = ResultCode("PASS", "Passed", False)
FLAKYPASS = ResultCode("FLAKYPASS", "Passed With Retry", False)
FIXED = ResultCode("FIXED", "Passed After Update", False)
XFAIL = ResultCode("XFAIL", "Expectedly Failed", False)
# Failures
UNRESOLVED = ResultCode("UNRESOLVED", "Unresolved", True)
TIMEOUT = ResultCode("TIMEOUT", "Timed Out", True)
FAIL = ResultCode("FAIL", "Failed", True)
XPASS = ResultCode("XPASS", "Unexpectedly Passed", True)


# Test metric values.


class MetricValue(abc.ABC):
    @abc.abstractmethod
    def format(self) -> str:
        """
        format() -> str

        Convert this metric to a string suitable for displaying as part of the
        console output.
        """

    @abc.abstractmethod
    def todata(self) -> JSONValue:
        """
        todata() -> json-serializable data

        Convert this metric to content suitable for serializing in the JSON test
        output.
        """


class IntMetricValue(MetricValue):
    def __init__(self, value: int) -> None:
        self.value = value

    def format(self) -> str:
        return str(self.value)

    def todata(self) -> int:
        return self.value


class RealMetricValue(MetricValue):
    def __init__(self, value: float) -> None:
        self.value = value

    def format(self) -> str:
        return "%.4f" % self.value

    def todata(self) -> float:
        return self.value


class JSONMetricValue(MetricValue):
    """
    JSONMetricValue is used for types that are representable in the output
    but that are otherwise uninterpreted.
    """

    def __init__(self, value: JSONValue) -> None:
        # Ensure the value is a serializable by trying to encode it.
        # WARNING: The value may change before it is encoded again, and may
        #          not be encodable after the change.
        try:
            e = JSONEncoder()
            e.encode(value)
        except TypeError:
            raise
        self.value = value

    def format(self) -> str:
        e = JSONEncoder(indent=2, sort_keys=True)
        return e.encode(self.value)

    def todata(self) -> JSONValue:
        return self.value


def toMetricValue(value: MetricValue | JSONValue) -> MetricValue:
    if isinstance(value, MetricValue):
        return value
    elif isinstance(value, int):
        return IntMetricValue(value)
    elif isinstance(value, float):
        return RealMetricValue(value)
    else:
        # 'long' is only present in python2
        try:
            if isinstance(value, long):
                return IntMetricValue(value)
        except NameError:
            pass

        # Try to create a JSONMetricValue and let the constructor throw
        # if value is not a valid type.
        return JSONMetricValue(value)


# Test results.


class Result:
    """Wrapper for the results of executing an individual test."""

    def __init__(
        self,
        code: ResultCode,
        output: str = "",
        elapsed: float | None = None,
        attempts: int = 1,
        max_allowed_attempts: int | None = None,
        test_updater_outputs: list[str | None] | None = None,
    ) -> None:
        # The result code.
        self.code = code
        # The test output.
        self.output = output
        # The wall timing to execute the test, if timing.
        self.elapsed = elapsed
        self.start: float | None = None
        self.pid: int | None = None
        # The metrics reported by this test.
        self.metrics: dict[str, MetricValue] = {}
        # The micro-test results reported by this test.
        self.microResults: dict[str, Result] = {}
        # How often was the test run?
        self.attempts = attempts
        # How many attempts were allowed for this test
        self.max_allowed_attempts = max_allowed_attempts
        # Outputs from test updaters. One entry per attempt, or empty if disabled.
        self.test_updater_outputs = (
            [] if test_updater_outputs is None else test_updater_outputs
        )

    def addMetric(self, name: str, value: MetricValue) -> None:
        """
        addMetric(name, value)

        Attach a test metric to the test result, with the given name and list of
        values. It is an error to attempt to attach the metrics with the same
        name multiple times.

        Each value must be an instance of a MetricValue subclass.
        """
        if name in self.metrics:
            raise ValueError("result already includes metrics for %r" % (name,))
        if not isinstance(value, MetricValue):
            raise TypeError("unexpected metric value: %r" % (value,))
        self.metrics[name] = value

    def addMicroResult(self, name: str, microResult: Result) -> None:
        """
        addMicroResult(microResult)

        Attach a micro-test result to the test result, with the given name and
        result.  It is an error to attempt to attach a micro-test with the
        same name multiple times.

        Each micro-test result must be an instance of the Result class.
        """
        if name in self.microResults:
            raise ValueError("Result already includes microResult for %r" % (name,))
        if not isinstance(microResult, Result):
            raise TypeError("unexpected MicroResult value %r" % (microResult,))
        self.microResults[name] = microResult


# Test classes.


class TestSuite:
    """TestSuite - Information on a group of tests.

    A test suite groups together a set of logically related tests.
    """

    def __init__(
        self,
        name: str,
        source_root: str,
        exec_root: str,
        config: lit.TestingConfig.TestingConfig,
        lit_config: lit.LitConfig.LitConfig | None = None,
    ) -> None:
        self.name = name
        self.source_root = source_root
        self.exec_root = exec_root
        # The test suite configuration.
        self.config = config

        self.test_times: dict[str, float] | None = read_test_times(self, lit_config)

    def getSourcePath(self, components: Iterable[str]) -> str:
        return os.path.join(self.source_root, *components)

    def getExecPath(self, components: Iterable[str]) -> str:
        return os.path.join(self.exec_root, *components)


class Test:
    """Test - Information on a single test instance."""

    def __init__(
        self,
        suite: TestSuite,
        path_in_suite: tuple[str, ...],
        config: lit.TestingConfig.TestingConfig,
        file_path: str | None = None,
        gtest_json_file: str | None = None,
    ) -> None:
        self.suite = suite
        self.path_in_suite = path_in_suite
        self.config = config
        self.file_path = file_path
        self.gtest_json_file = gtest_json_file

        # A list of conditions under which this test is expected to fail.
        # Each condition is a boolean expression of features, or '*'.
        # These can optionally be provided by test format handlers,
        # and will be honored when the test result is supplied.
        self.xfails: list[str] = []

        # Exclude this test if it's xfail.
        self.exclude_xfail = False

        # If true, ignore all items in self.xfails.
        self.xfail_not = False

        # If true, ignore all items in self.unsupported.
        self.unsupported_not = False

        # A list of conditions that must be satisfied before running the test.
        # Each condition is a boolean expression of features. All of them
        # must be True for the test to run.
        self.requires: list[str] = []

        # A list of conditions that prevent execution of the test.
        # Each condition is a boolean expression of features. All of them
        # must be False for the test to run.
        self.unsupported: list[str] = []

        # An optional number of retries allowed before the test finally succeeds.
        # The test is run at most once plus the number of retries specified here.
        self.allowed_retries = getattr(config, "test_retry_attempts", 0)

        # The test result, once complete.
        self.result: Result | None = None

        # The previous test failure state, if applicable.
        self.previous_failure = False

        # The previous test elapsed time, if applicable.
        self.previous_elapsed = 0.0

        if suite.test_times and "/".join(path_in_suite) in suite.test_times:
            time = suite.test_times["/".join(path_in_suite)]
            self.previous_elapsed = abs(time)
            self.previous_failure = time < 0

    def setResult(self, result: Result) -> None:
        assert self.result is None, "result already set"
        assert isinstance(result, Result), "unexpected result type"
        try:
            expected_to_fail = self.isExpectedToFail()
        except ValueError as err:
            # Syntax error in an XFAIL line.
            result.code = UNRESOLVED
            result.output = str(err)
        else:
            if expected_to_fail:
                # pass -> unexpected pass
                if result.code is PASS:
                    result.code = XPASS
                # fail -> expected fail
                elif result.code is FAIL:
                    result.code = XFAIL
        self.result = result

    def isFailure(self) -> bool:
        assert self.result
        return self.result.code.isFailure

    def getFullName(self) -> str:
        return self.suite.config.name + " :: " + "/".join(self.path_in_suite)

    def getSummaryName(self, printPathRelativeCWD: bool) -> str:
        if printPathRelativeCWD:
            return os.path.relpath(self.getFilePath())
        return self.getFullName()

    def getFilePath(self) -> str:
        if self.file_path:
            return self.file_path
        return self.getSourcePath()

    def getSourcePath(self) -> str:
        return self.suite.getSourcePath(self.path_in_suite)

    def getExecPath(self) -> str:
        return self.suite.getExecPath(self.path_in_suite)

    def applyXfailOptions(
        self, opts: argparse.Namespace | lit.LitConfig.LitConfig
    ) -> None:
        if not opts.xfail and not opts.xfail_not:
            return
        test_file = os.sep.join(self.path_in_suite)
        full_name = self.getFullName()
        if test_file in opts.xfail or full_name in opts.xfail:
            self.xfails.append("*")
        if test_file in opts.xfail_not or full_name in opts.xfail_not:
            self.xfail_not = True

    def isExpectedToFail(self) -> bool:
        """
        isExpectedToFail() -> bool

        Check whether this test is expected to fail in the current
        configuration. This check relies on the test xfails property which by
        some test formats may not be computed until the test has first been
        executed.
        Throws ValueError if an XFAIL line has a syntax error.
        """

        if self.xfail_not:
            return False

        features = self.config.available_features

        # Check if any of the xfails match an available feature.
        for item in self.xfails:
            # If this is the wildcard, it always fails.
            if item == "*":
                return True

            # If this is a True expression of features, it fails.
            try:
                if BooleanExpression.evaluate(item, features):
                    return True
            except ValueError as e:
                raise ValueError("Error in XFAIL list:\n%s" % str(e))

        return False

    def isWithinFeatureLimits(self) -> bool:
        """
        isWithinFeatureLimits() -> bool

        A test is within the feature limits set by run_only_tests if
        1. the test's requirements ARE satisfied by the available features
        2. the test's requirements ARE NOT satisfied after the limiting
           features are removed from the available features

        Throws ValueError if a REQUIRES line has a syntax error.
        """

        if not self.config.limit_to_features:
            return True  # No limits. Run it.

        # Check the requirements as-is (#1)
        if self.getMissingRequiredFeatures():
            return False

        # Check the requirements after removing the limiting features (#2)
        featuresMinusLimits = [
            f
            for f in self.config.available_features
            if not f in self.config.limit_to_features
        ]
        if not self.getMissingRequiredFeaturesFromList(featuresMinusLimits):
            return False

        return True

    def getMissingRequiredFeaturesFromList(self, features: Iterable[str]) -> list[str]:
        try:
            return [
                item
                for item in self.requires
                if not BooleanExpression.evaluate(item, features)
            ]
        except ValueError as e:
            raise ValueError("Error in REQUIRES list:\n%s" % str(e))

    def getMissingRequiredFeatures(self) -> list[str]:
        """
        getMissingRequiredFeatures() -> list of strings

        Returns a list of features from REQUIRES that are not satisfied."
        Throws ValueError if a REQUIRES line has a syntax error.
        """

        features = self.config.available_features
        return self.getMissingRequiredFeaturesFromList(features)

    def getUnsupportedFeatures(self) -> list[str]:
        """
        getUnsupportedFeatures() -> list of strings

        Returns a list of features from UNSUPPORTED that are present
        in the test configuration's features.
        Throws ValueError if an UNSUPPORTED line has a syntax error.
        """

        if self.unsupported_not:
            return []

        features = self.config.available_features

        try:
            return [
                item
                for item in self.unsupported
                if BooleanExpression.evaluate(item, features)
            ]
        except ValueError as e:
            raise ValueError("Error in UNSUPPORTED list:\n%s" % str(e))

    def getUsedFeatures(self) -> set[str]:
        """
        getUsedFeatures() -> list of strings

        Returns a list of all features appearing in XFAIL, UNSUPPORTED and
        REQUIRES annotations for this test.
        """
        import lit.TestRunner

        parsed = lit.TestRunner._parseKeywords(
            self.getSourcePath(), require_script=False
        )
        feature_keywords = ("UNSUPPORTED:", "REQUIRES:", "XFAIL:")
        boolean_expressions = itertools.chain.from_iterable(
            parsed[k] or [] for k in feature_keywords
        )
        tokens = itertools.chain.from_iterable(
            BooleanExpression.tokenize(expr)
            for expr in boolean_expressions
            if expr != "*"
        )
        matchExpressions = set(filter(BooleanExpression.isMatchExpression, tokens))
        return matchExpressions
