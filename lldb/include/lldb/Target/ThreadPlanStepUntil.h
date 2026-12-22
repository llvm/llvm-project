//===-- ThreadPlanStepUntil.h -----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_THREADPLANSTEPUNTIL_H
#define LLDB_TARGET_THREADPLANSTEPUNTIL_H

#include "lldb/Target/Thread.h"
#include "lldb/Target/ThreadPlan.h"

namespace lldb_private {

class ThreadPlanStepUntil : public ThreadPlan {
public:
  ThreadPlanStepUntil(Thread &thread,
                      llvm::ArrayRef<ProcessAddress> address_list,
                      bool stop_others, uint32_t frame_idx = 0);

  ~ThreadPlanStepUntil() override;

  void GetDescription(Stream *s, lldb::DescriptionLevel level) override;
  bool ValidatePlan(Stream *error) override;
  bool ShouldStop(Event *event_ptr) override;
  bool StopOthers() override;
  lldb::StateType GetPlanRunState() override;
  bool WillStop() override;
  bool MischiefManaged() override;

protected:
  bool DoWillResume(lldb::StateType resume_state, bool current_plan) override;
  bool DoPlanExplainsStop(Event *event_ptr) override;

  void AnalyzeStop();

private:
  StackID m_stack_id;
  ProcessAddress m_step_from_insn;
  lldb::break_id_t m_return_bp_id;
  ProcessAddress m_return_addr;
  bool m_stepped_out;
  bool m_should_stop;
  bool m_ran_analyze;
  bool m_explains_stop;

  /// Keyed by address space and address.
  typedef std::map<std::pair<lldb::addr_space_t, lldb::addr_t>,
                   lldb::break_id_t>
      until_collection;
  until_collection m_until_points;
  bool m_stop_others;

  void Clear();
  void SetUntilPointsEnabled(bool enabled);

  ThreadPlanStepUntil(const ThreadPlanStepUntil &) = delete;
  const ThreadPlanStepUntil &operator=(const ThreadPlanStepUntil &) = delete;
};

} // namespace lldb_private

#endif // LLDB_TARGET_THREADPLANSTEPUNTIL_H
