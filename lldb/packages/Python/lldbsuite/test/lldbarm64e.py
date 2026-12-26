from lldbsuite.test.lldbtest import TestBase
from lldbsuite.test.decorators import *
from lldbsuite.test import configuration


@skipUnlessArm64eSupported
class Arm64eTestBase(TestBase):
    @classmethod
    def getClassBuildDictionary(cls):
        triple = configuration.triple.replace("arm64-", "arm64e-")
        return {"TRIPLE": triple, "ARCH_CFLAGS": "-target " + triple}
