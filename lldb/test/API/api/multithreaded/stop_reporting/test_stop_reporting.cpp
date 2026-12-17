// LLDB C++ API Test: Verify that when the Debugger stdin
// is set to a FILE *, lldb can still successfully run a
// python command in a stop hook.

#include <cstdlib>
#include <errno.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <mutex>
#include <stdio.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "lldb/API/SBBreakpoint.h"
#include "lldb/API/SBBreakpointLocation.h"
#include "lldb/API/SBBroadcaster.h"
#include "lldb/API/SBCommandInterpreter.h"
#include "lldb/API/SBCommandReturnObject.h"
#include "lldb/API/SBDebugger.h"
#include "lldb/API/SBEvent.h"
#include "lldb/API/SBExecutionContext.h"
#include "lldb/API/SBExpressionOptions.h"
#include "lldb/API/SBFileSpec.h"
#include "lldb/API/SBListener.h"
#include "lldb/API/SBProcess.h"
#include "lldb/API/SBStream.h"
#include "lldb/API/SBTarget.h"
#include "lldb/API/SBThread.h"

#include "common.h"

#if !defined(PATH_MAX)
#define PATH_MAX 4096
#endif

using namespace lldb;

bool continue_to_breakpoint(SBDebugger dbg, SBProcess process, SBThread thread,
                            lldb::break_id_t bkpt_id, std::string &reason) {
  // And wait for it to start running and stop again:
  SBEvent event;
  SBListener proc_listener = dbg.GetListener();
  process.Continue();

  if (!proc_listener.WaitForEvent(10, event)) {
    reason = "Didn't get an event after Continue";
    return false;
  }

  if (SBProcess::GetStateFromEvent(event) != lldb::eStateRunning) {
    reason = "Didn't get a running event after Continue";
    return false;
  }

  if (!proc_listener.WaitForEvent(10, event)) {
    reason = "Didn't get an event after run event";
    return false;
  }

  if (SBProcess::GetStateFromEvent(event) != lldb::eStateStopped) {
    reason = "Didn't get a stop event after run event";
    return false;
  }

  if (!thread.IsValid()) {
    reason = "Traced thread is not valid.";
    return false;
  }

  if (thread.GetStopReason() != lldb::eStopReasonBreakpoint) {
    reason = "Tracked thread didn't stop for a breakpoint reason.";
    return false;
  }

  if (thread.GetStopReasonDataAtIndex(0) != bkpt_id) {
    reason = "Tracked thread didn't stop at the right breakpoint";
    return false;
  }
  return true;
  // That worked!
}

struct CallbackBaton {
  // Use signal_var for the test thread to tell the breakpoint thread that it
  // has started doing bad things, and the callback should as well.
  std::atomic<bool> signal_var{true};
  // Use ready_to_go first to signal to the test thread that the breakpoint
  // has been hit.
  // Use it again to tell the breakpoint callback that the test thread is done.
  std::atomic<bool> ready_to_go{false};
  size_t num_calls = 0;
};

// This is a C++ breakpoint callback which signals it has been hit using
// ready_to_go, then does num_calls (from the baton) expression evaluations,
// then waits on the test thread to be done, then returns true telling the
// process to stop.

bool bkpt_callback(void *baton_ptr, lldb::SBProcess &process,
                   lldb::SBThread &thread,
                   lldb::SBBreakpointLocation &location) {
  CallbackBaton *baton = (CallbackBaton *)baton_ptr;
  // printf("Hit my breakpoint.\n");
  SBFrame frame_0 = thread.GetFrameAtIndex(0);
  SBExpressionOptions options;
  options.SetStopOthers(true);
  options.SetTryAllThreads(false);

  baton->ready_to_go = true;

  while (baton->signal_var) {
    // printf("CALLBACK: waiting");
    usleep(10);
  }

  for (; baton->num_calls > 0; baton->num_calls--) {
    SBValue result = frame_0.EvaluateExpression("call_me_function(1)", options);
    if (result.GetError().Success()) {
      // printf("CALLBACK: evaluated expression, got: %s.\n",
      // result.GetValue());
      usleep(1);
    } else {
      // This will cause the test to fail since we check that we got to run
      // this till num_calls is 0.
      // printf("CALLBACK" expression failed: %s.\n",
      // result.GetError().AsCString());
      return true;
    }
  }

  baton->signal_var = true;
  while (baton->ready_to_go)
    usleep(10);

  return true;
}

void test(SBDebugger &dbg, std::vector<std::string> args) {
  // This is testing that between a stop event being received
  // and the completion of the PerformAction, the public
  // state of the process will stay at "Running".  This is
  // tricky because the PerformAction can call back into
  // the command line or Python and so IT has to see the
  // public state as stopped.  But no other thread can see
  // that or they could resume the process and destroy objects
  // that the PerformAction is still using.
  // To test this I have a breakpoint callback that just stalls
  // and then when I hit that breakpoint, I spawn another
  // thread that repeatedly does something that requires the
  // process be stopped.  I assert that the keeps failing.

  dbg.SetAsync(true);

  const char *exe_name = args.at(0).c_str();
  SBTarget target = dbg.CreateTarget(exe_name);
  if (!target.IsValid())
    throw Exception("invalid target");
  SBFileSpec main_spec("stop_reporting.cpp");

  SBBreakpoint start_bkpt = target.BreakpointCreateBySourceRegex(
      "Set a breakpoint in main", main_spec);
  if (!start_bkpt.IsValid() || start_bkpt.GetNumLocations() == 0)
    throw Exception("invalid breakpoint");

  SBCommandInterpreter interp = dbg.GetCommandInterpreter();
  SBCommandReturnObject result;

  SBProcess process = target.LaunchSimple(nullptr, nullptr, nullptr);

  if (!process.IsValid())
    throw Exception(std::string("Couldn't launch process."));

  if (process.GetState() != lldb::eStateStopped)
    throw Exception(std::string("Process not stopped after LaunchSimple."));

  SBThread main_thread = process.GetSelectedThread();

  // Continue from the stop point to our initial breakpoint:
  std::string error_str;
  if (!continue_to_breakpoint(dbg, process, main_thread, start_bkpt.GetID(),
                              error_str))
    throw Exception(error_str);

  // Now add our test breakpoint, and then add a callback to it:
  SBBreakpoint test_bkpt =
      target.BreakpointCreateBySourceRegex("Set a breakpoint here", main_spec);
  if (!test_bkpt.IsValid() || test_bkpt.GetNumLocations() == 0)
    throw Exception("invalid breakpoint in bkpt_function");

  CallbackBaton baton;
  int num_tries = 10;
  baton.num_calls = num_tries;

  test_bkpt.SetCallback(bkpt_callback, &baton);

  // Next step is to spawn the thread that will try to run
  // commands which will fail because the state is not yet started.
  // It will spin checking baton.ready_to_go in the baton we passed to
  // the callback.  When that indicates that we've hit our breakpoint
  // callback, it will start trying to call a function it shouldn't be
  // allowed to and make sure that fails.  Then it will use baton.ready_to_go
  // to tell the callback it can terminate so we can clean up nicely.

  std::string err_str;
  std::thread test_running_thread(
      [&interp, &err_str, &num_tries, &baton, &process]() {
        // Wait for the breakpoint callback to start running:
        while (!baton.ready_to_go) {
          // printf("TEST THREAD: waiting...\n");
          usleep(10);
        }

        // Now signal the callback that it can run:
        baton.signal_var = false;

        // Okay, the callback is now running, so let's make
        // some calls that are going to fail:
        SBCommandReturnObject expr_result;
        SBExecutionContext exe_ctx(process);

        // Now keep trying to do bad things till the callback tells us to stop.
        while (!baton.signal_var) {
          // printf("TEST THREAD: Doing a try: %zd\n", baton.num_calls);
          // First check the state, should always be running:
          StateType state = process.GetState();
          if (state != lldb::eStateRunning) {
            err_str = "Process state was: ";
            err_str.append(SBDebugger::StateAsCString(state));
            err_str.append(" expecting running.");
            // Be sure to tell the callback thread it can exit.
            baton.ready_to_go = false;
            return;
          }

          // Now see if we're allowed to do something we shouldn't, like run an
          // expression:

          interp.HandleCommand("expr call_me_function()", exe_ctx, expr_result);
          if (expr_result.Succeeded()) {
            err_str = "Expression succeeded while running";
            // Be sure to tell the callback thread it can exit.
            baton.ready_to_go = false;
            return;
          }

          usleep(10);
          // Be sure to tell the callback thread it can exit.  I would do this
          // with a scope_exit but these drivers can't find llvm.
          baton.ready_to_go = false;
        }
      });

  // Okay, our test thread is running, so continue the process:
  if (!continue_to_breakpoint(dbg, process, main_thread, test_bkpt.GetID(),
                              error_str))
    throw Exception(error_str);

  test_running_thread.join();
  // We should have gotten 10 tries at the expression, we shouldn't have
  // been interrupted
  // printf("\n\nMAIN: I joined my thread.\n\n");
  if (!err_str.empty()) {
    std::string err_msg = "Error running our test thread: ";
    err_msg.append(err_str);
    throw Exception(err_msg);
  }
  // Also make sure that the callback thread did in fact get a chance to
  // run:
  if (baton.num_calls != 0)
    throw Exception(std::string("Callback thread didn't call enough "
                                "expressions."));

  // Now make sure that we haven't messed the process up.  Just let it run
  // to completion.  To make that easy, just set the debugger to sync mode:
  dbg.SetAsync(false);

  process.Continue();
  StateType state = process.GetState();
  if (state != lldb::eStateExited) {
    std::string err_msg("State wasn't exited after Continue; got ");
    err_msg.append(SBDebugger::StateAsCString(state));
    throw Exception(err_msg);
  }
}
