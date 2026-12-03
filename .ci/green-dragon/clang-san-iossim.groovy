branchName = 'main'

library identifier: "zorg-shared-lib@${branchName}",
        retriever: modernSCM([
            $class: 'GitSCMSource',
            remote: "https://github.com/llvm/llvm-zorg.git",
            credentialsId: scm.userRemoteConfigs[0].credentialsId
        ])

clangPipeline(
    jobName: env.JOB_NAME,
    zorgBranch: branchName,
    defaultLabel: 'macos-arm64-xcode-27 && ami-00403174d37dbd0d6',
    buildConfig: [
        stage: 1,
        build_type: 'cmake',
        cmake_type: 'RelWithDebInfo',
        assertions: true,
        projects: 'clang;clang-tools-extra',
        runtimes: 'compiler-rt',
        timeout: 120,
        incremental: false,
        env_vars: [
            "MACOSX_DEPLOYMENT_TARGET": "10.14"
        ]
    ],
    testConfig: [
        timeout: 90,
        env_vars: [
            "SANITIZER_IOSSIM_TEST_DEVICE_IDENTIFIER": "iPhone 15"
        ],
        custom_script: '''
            EXIT_CODE=0
            export COMPILER_RT_TEST_DIR="$WORKSPACE/clang-build/runtimes/runtimes-bins/compiler-rt/test"

            cd $COMPILER_RT_TEST_DIR/asan && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-asan-IOSSimARM64Config.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/asan/IOSSimARM64Config/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/tsan && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-tsan-IOSSimARM64Config.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/tsan/IOSSimARM64Config/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/ubsan && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-ubsan-AddressSanitizer-iossim-arm64.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/ubsan/AddressSanitizer-iossim-arm64/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/ubsan && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-ubsan-Standalone-iossim-arm64.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/ubsan/Standalone-iossim-arm64/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/ubsan && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-ubsan-ThreadSanitizer-iossim-arm64.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/ubsan/ThreadSanitizer-iossim-arm64/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/sanitizer_common && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-sanitizer_common-asan-iossim-arm64.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/sanitizer_common/asan-arm64-iossim/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/sanitizer_common && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-sanitizer_common-tsan-iossim-arm64.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/sanitizer_common/tsan-arm64-iossim/ || EXIT_CODE=1

            cd $COMPILER_RT_TEST_DIR/sanitizer_common && python3 $WORKSPACE/clang-build/./bin/llvm-lit \
              --xunit-xml-output=testresults-sanitizer_common-ubsan-iossim-arm64.xunit.xml -v -vv --timeout=600 \
              $COMPILER_RT_TEST_DIR/sanitizer_common/ubsan-arm64-iossim/ || EXIT_CODE=1

            exit $EXIT_CODE
        ''',
        junit_patterns: [
            "clang-build/**/testresults-*.xunit.xml"
        ]
    ]
)