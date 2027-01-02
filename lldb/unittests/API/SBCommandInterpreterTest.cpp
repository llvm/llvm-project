//===-- SBCommandInterpreterTest.cpp ------------------------===----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===/

// Use the umbrella header for -Wdocumentation.
#include "lldb/API/LLDB.h"

#include "TestingSupport/SubsystemRAII.h"
#include "lldb/API/SBDebugger.h"
#include "llvm/ADT/StringRef.h"
#include "gtest/gtest.h"
#include <cstring>
#include <functional>
#include <string>
#include <thread>

using namespace lldb;
using namespace lldb_private;

class SBCommandInterpreterTest : public testing::Test {
protected:
  void SetUp() override {
    debugger = SBDebugger::Create(/*source_init_files=*/false);
  }

  void TearDown() override { SBDebugger::Destroy(debugger); }

  SubsystemRAII<lldb::SBDebugger> subsystems;
  SBDebugger debugger;
};

class DummyCommand : public SBCommandPluginInterface {
public:
  DummyCommand(const char *message) : m_message(message) {}

  bool DoExecute(SBDebugger dbg, char **command,
                 SBCommandReturnObject &result) override {
    result.PutCString(m_message.c_str());
    result.SetStatus(eReturnStatusSuccessFinishResult);
    return result.Succeeded();
  }

private:
  std::string m_message;
};

TEST_F(SBCommandInterpreterTest, SingleWordCommand) {
  // We first test a command without autorepeat
  DummyCommand dummy("It worked");
  SBCommandInterpreter interp = debugger.GetCommandInterpreter();
  interp.AddCommand("dummy", &dummy, /*help=*/nullptr);
  {
    SBCommandReturnObject result;
    interp.HandleCommand("dummy", result, /*add_to_history=*/true);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked\n");
  }
  {
    SBCommandReturnObject result;
    interp.HandleCommand("", result);
    EXPECT_FALSE(result.Succeeded());
    EXPECT_STREQ(result.GetError(), "error: no auto repeat\n");
  }

  // Now we test a command with autorepeat
  interp.AddCommand("dummy_with_autorepeat", &dummy, /*help=*/nullptr,
                    /*syntax=*/nullptr, /*auto_repeat_command=*/nullptr);
  {
    SBCommandReturnObject result;
    interp.HandleCommand("dummy_with_autorepeat", result,
                         /*add_to_history=*/true);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked\n");
  }
  {
    SBCommandReturnObject result;
    interp.HandleCommand("", result);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked\n");
  }
}

TEST_F(SBCommandInterpreterTest, MultiWordCommand) {
  SBCommandInterpreter interp = debugger.GetCommandInterpreter();
  auto command = interp.AddMultiwordCommand("multicommand", /*help=*/nullptr);
  // We first test a subcommand without autorepeat
  DummyCommand subcommand("It worked again");
  command.AddCommand("subcommand", &subcommand, /*help=*/nullptr);
  {
    SBCommandReturnObject result;
    interp.HandleCommand("multicommand subcommand", result,
                         /*add_to_history=*/true);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked again\n");
  }
  {
    SBCommandReturnObject result;
    interp.HandleCommand("", result);
    EXPECT_FALSE(result.Succeeded());
    EXPECT_STREQ(result.GetError(), "error: no auto repeat\n");
  }

  // We first test a subcommand with autorepeat
  command.AddCommand("subcommand_with_autorepeat", &subcommand,
                     /*help=*/nullptr, /*syntax=*/nullptr,
                     /*auto_repeat_command=*/nullptr);
  {
    SBCommandReturnObject result;
    interp.HandleCommand("multicommand subcommand_with_autorepeat", result,
                         /*add_to_history=*/true);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked again\n");
  }
  {
    SBCommandReturnObject result;
    interp.HandleCommand("", result);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked again\n");
  }

  DummyCommand subcommand2("It worked again 2");
  // We now test a subcommand with autorepeat of the command name
  command.AddCommand(
      "subcommand_with_custom_autorepeat", &subcommand2, /*help=*/nullptr,
      /*syntax=*/nullptr,
      /*auto_repeat_command=*/"multicommand subcommand_with_autorepeat");
  {
    SBCommandReturnObject result;
    interp.HandleCommand("multicommand subcommand_with_custom_autorepeat",
                         result, /*add_to_history=*/true);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked again 2\n");
  }
  {
    SBCommandReturnObject result;
    interp.HandleCommand("", result);
    EXPECT_TRUE(result.Succeeded());
    EXPECT_STREQ(result.GetOutput(), "It worked again\n");
  }
}

/// Interrupts a script that runs a loop and expects that to stop it. The
/// script runs on the calling thread, or else on one of its own. Optionally,
/// another thread starts running Python first and stops once the script runs.
static void InterruptScript(SBDebugger &debugger, bool on_this_thread,
                            bool after_another_thread = false) {
  // The script stops when it is interrupted, or else after a minute. It
  // announces that it runs with an event bit the debugger does not use. The
  // loop is in a function because Python 3.11 to 3.13 do not catch an
  // interrupt at the end of a loop in the try block around that loop.
  static constexpr uint32_t started = 1u << 30;
  static constexpr uint32_t another_started = 1u << 29;
  static constexpr const char *another_script =
      "script listener = lldb.SBListener('another-script'); "
      "broadcaster = lldb.debugger.GetBroadcaster(); "
      "broadcaster.AddListener(listener, 1 << 30); "
      "broadcaster.BroadcastEventByType(1 << 29); "
      "listener.WaitForEvent(60, lldb.SBEvent())";
  static constexpr const char *script =
      "script exec(\"import time\\n"
      "deadline = time.time() + 60\\n"
      "def wait():\\n"
      "    while time.time() < deadline:\\n"
      "        pass\\n"
      "try:\\n"
      "    lldb.debugger.GetBroadcaster().BroadcastEventByType(1 << 30)\\n"
      "    wait()\\n"
      "    interrupted = False\\n"
      "except KeyboardInterrupt:\\n"
      "    interrupted = True\")\n";

  SBCommandInterpreter interpreter = debugger.GetCommandInterpreter();
  SBCommandReturnObject result;
  interpreter.HandleCommand("script print(47)", result);
  if (llvm::StringRef(result.GetOutput()).trim() != "47")
    GTEST_SKIP() << "Python is not available";

  // An interrupt reaches the script through the command interpreter that reads
  // the debugger's input.
  ASSERT_TRUE(debugger.SetInputString(script).Success());
  SBListener listener("interrupt-script");
  debugger.GetBroadcaster().AddListener(listener, started | another_started);

  std::thread another_thread;
  if (after_another_thread) {
    another_thread = std::thread([&] {
      SBCommandReturnObject another_result;
      interpreter.HandleCommand(another_script, another_result);
    });
    SBEvent event;
    EXPECT_TRUE(listener.WaitForEvent(/*num_seconds=*/60, event));
  }

  auto interrupt = [&] {
    SBEvent event;
    bool running = listener.WaitForEvent(/*num_seconds=*/60, event);
    if (another_thread.joinable())
      another_thread.join();
    if (!running)
      return;
    // The first interrupt goes to the command, the second to its script.
    debugger.DispatchInputInterrupt();
    debugger.DispatchInputInterrupt();
  };
  auto run = [&] {
    SBCommandInterpreterRunOptions options;
    options.SetEchoCommands(false);
    options.SetPrintResults(false);
    debugger.RunCommandInterpreter(options);
  };

  std::thread other_thread(on_this_thread ? std::function<void()>(interrupt)
                                          : std::function<void()>(run));
  if (on_this_thread)
    run();
  else
    interrupt();
  other_thread.join();

  interpreter.HandleCommand("script print(interrupted)", result);
  EXPECT_EQ(llvm::StringRef(result.GetOutput()).trim(),
            llvm::StringRef("True"));
}

// Python handles signals in the thread that initialized it, which is this one.
TEST_F(SBCommandInterpreterTest, InterruptScript) {
  InterruptScript(debugger, /*on_this_thread=*/true);
}

// A script on any other thread is interrupted without a signal.
TEST_F(SBCommandInterpreterTest, InterruptScriptOnAnotherThread) {
  InterruptScript(debugger, /*on_this_thread=*/false);
}

// A thread that no longer runs Python is not the one to interrupt.
TEST_F(SBCommandInterpreterTest, InterruptScriptAfterAnotherThread) {
  InterruptScript(debugger, /*on_this_thread=*/true,
                  /*after_another_thread=*/true);
}
