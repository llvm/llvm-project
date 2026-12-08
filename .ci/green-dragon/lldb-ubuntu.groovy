pipeline {
    options {
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '30'))
        skipDefaultCheckout()
    }

    parameters {
        string(name: 'BUILD_TYPE', defaultValue: params.BUILD_TYPE ?: 'Release', description: 'Default CMake build type; one of: Release, Debug, ...')
    }

    environment {
        // The swift-ci-ubuntu2404 image ships Ubuntu's CMake (3.28), which is
        // older than LLVM's minimum. Use a Kitware release instead.
        CMAKE_VERSION = '3.31.8'
    }

    agent {
        node {
            label env.JOB_NAME.contains('aarch64') ? 'linux-aarch64' : 'linux-x86_64'
        }
    }

    stages {
        stage('Setup Docker') {
            steps {
                withCredentials([string(credentialsId: 'aws_account', variable: 'AWS_ACCOUNT_ID')]) {
                    script {
                        env.AWS_DEFAULT_REGION = 'us-west-2'
                        env.DOCKER_SERVER = "${AWS_ACCOUNT_ID}.dkr.ecr.${env.AWS_DEFAULT_REGION}.amazonaws.com"
                        def tag = env.JOB_NAME.contains('aarch64')
                            ? 'main-ci-ecr-8ce5c7b:swift-ci-ubuntu2404-aarch64'
                            : 'main-ci-ecr-8ce5c7b:swift-ci-ubuntu2404'
                        env.DOCKER_IMAGE = "${env.DOCKER_SERVER}/${tag}"
                    }
                    sh "aws ecr get-login-password --region ${env.AWS_DEFAULT_REGION} | docker login --username AWS --password-stdin ${env.DOCKER_SERVER} 2>/dev/null"
                    sh "docker pull ${env.DOCKER_IMAGE}"
                }
            }
        }

        stage('Checkout') {
            steps {
                timeout(30) {
                    dir('llvm-project') {
                        checkout scm
                    }
                }
                timeout(10) {
                    dir('llvm-zorg') {
                        git url: 'https://github.com/llvm/llvm-zorg.git', branch: 'main'
                    }
                }
            }
        }

        stage('Download CMake') {
            steps {
                timeout(10) {
                    sh '''
                        CMAKE_DIR="cmake-${CMAKE_VERSION}-linux-$(uname -m)"
                        CMAKE_URL="https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}"
                        rm -rf cmake "${CMAKE_DIR}" "${CMAKE_DIR}.tar.gz" cmake-SHA-256.txt
                        curl -fsSL --retry 3 -o "${CMAKE_DIR}.tar.gz" "${CMAKE_URL}/${CMAKE_DIR}.tar.gz"
                        curl -fsSL --retry 3 -o cmake-SHA-256.txt "${CMAKE_URL}/cmake-${CMAKE_VERSION}-SHA-256.txt"
                        grep " ${CMAKE_DIR}.tar.gz$" cmake-SHA-256.txt | sha256sum -c -
                        tar -xzf "${CMAKE_DIR}.tar.gz"
                        mv "${CMAKE_DIR}" cmake
                        rm -f "${CMAKE_DIR}.tar.gz" cmake-SHA-256.txt
                    '''
                }
            }
        }

        stage('Print Machine Info') {
            steps {
                sh """
                    docker run --rm \\
                        -v "\${WORKSPACE}/cmake:/workspace/cmake:ro" \\
                        ${env.DOCKER_IMAGE} \\
                        bash -c "/workspace/cmake/bin/cmake --version; ninja --version; python3 --version; swig -version"
                """
            }
        }

        stage('Build and Test') {
            steps {
                timeout(240) {
                    catchError(buildResult: 'FAILURE', stageResult: 'FAILURE') {
                        writeFile file: 'build.sh', text: '''#!/usr/bin/env bash
set -ex

pip3 install --break-system-packages -r /workspace/llvm-zorg/zorg/jenkins/jobs/requirements.txt

/workspace/cmake/bin/cmake -G Ninja \
    -S /workspace/llvm-project/llvm \
    -B /workspace/llvm-build \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DLLDB_ENABLE_CURSES=ON \
    -DLLDB_ENABLE_LIBXML2=ON \
    -DLLDB_ENABLE_LUA=OFF \
    -DLLVM_ENABLE_LZMA=OFF \
    -DLLDB_ENABLE_PYTHON=ON \
    -DLLDB_ENABLE_SWIG=ON \
    -DLLVM_BUILD_TOOLS=TRUE \
    -DLLVM_ENABLE_ASSERTIONS:BOOL=TRUE \
    -DLLVM_ENABLE_LIBEDIT=FORCE_ON \
    -DLLVM_ENABLE_LIBXML2=FORCE_ON \
    -DLLVM_BUILD_UTILS=TRUE \
    -DLLVM_ENABLE_PROJECTS="clang;lldb;lld" \
    -DLLVM_ENABLE_RUNTIMES="libcxx;libcxxabi;libunwind;compiler-rt" \
    -DLLVM_OPTIMIZED_TABLEGEN:BOOL=TRUE \
    -DLLVM_TARGETS_TO_BUILD=Native \
    -DLLVM_USE_SPLIT_DWARF=TRUE \
    "-DLLVM_LIT_ARGS=-v --time-tests --param color_output --xunit-xml-output=/workspace/llvm-build/test/results.xml" \
    -DLLDB_ENFORCE_STRICT_TEST_REQUIREMENTS=ON

ninja -C /workspace/llvm-build check-lldb
'''
                        sh """
                            mkdir -p llvm-build/test
                            chmod -R 777 llvm-build
                            chmod +x build.sh
                            docker run --rm \\
                                --security-opt=no-new-privileges \\
                                --cap-add=SYS_PTRACE \\
                                --security-opt seccomp=unconfined \\
                                -e BUILD_TYPE=${params.BUILD_TYPE} \\
                                -e http_proxy \\
                                -e https_proxy \\
                                -e HTTP_PROXY \\
                                -e HTTPS_PROXY \\
                                -v "\${WORKSPACE}:/workspace" \\
                                ${env.DOCKER_IMAGE} \\
                                bash /workspace/build.sh
                        """
                    }
                }
            }
        }
    }

    post {
        always {
            junit allowEmptyResults: true, testResults: 'llvm-build/test/results.xml'
        }
        cleanup {
            deleteDir()
        }
    }
}
