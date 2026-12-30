# Fuzzing campaigns

## Introduction

Fuzzing and other automated testing can find bugs faster than developers can
triage them. If you plan to file a batch of related reports, discuss the
campaign on LLVM Discourse first. This helps maintainers and campaign
organizers agree on what to report and at what pace.

The process below is a suggestion for coordinating batch reports. For an
individual bug, follow {doc}`HowToSubmitABug`; a campaign thread is not needed.
The existing guidance for individual reports applies to every issue in a
campaign.

## The campaign thread

Start one [LLVM Discourse](https://discourse.llvm.org/) thread and add the
`fuzzing-campaign` tag. Use the thread for campaign coordination. In the first
post, include:

- The goals and scope: components covered, input constraints, and known
  exclusions.
- The testing method and the oracle used to identify findings. Examples include
  crashes, verifier failures, differential results, and semantic checks.
- The `llvm-project` commit tested.
- Any AI assistance, following the {doc}`AI policy <AIToolPolicy>`.
- A link to the findings list.

Keep reproduction steps, root-cause analysis, and other details about individual
findings in the findings list. Use the thread to agree on criteria, discuss
batch sign-offs, and link to filed issues.

## The findings list

Keep a public list of all findings outside the LLVM issue tracker. This will
usually be a repository maintained by the campaign organizer, but another
public document is fine if you can update it and link to individual findings.

Give each finding a unique, permanent ID. A descriptive filename can serve as
the ID. If you use a short ID such as `F010`, include a one-line summary with
it.

Include each reproducer in the list, or link to it. Add issue and pull request
links when available, and keep the status up to date. Findings that are not
ready to file do not need full reports.

## Campaign-specific criteria

Before filing a batch, agree in the campaign thread on which findings are worth
reporting. Ask maintainers to help set the criteria, not to review every
reproducer.

Possible criteria include:

- Whether the affected component is intended to support the triggering input.
- Whether a real frontend, tool, or upstream pass can produce that input.
- Whether the observed behavior is clearly wrong.
- Whether several findings share a root cause or duplicate an existing report.
- The expected impact on users.

The criteria and priorities may differ between campaigns. Adjust them as you
learn more about the findings.

## Batch sign-off

Before filing a batch, post a sign-off request in the campaign thread. List the
findings, the criteria they meet, and the proposed filing order and pace. A
table can track both the proposal and the resulting issues:

| Finding ID | Criteria | File? | Issue |
| ---------- | -------- | ----- | ----- |
| F010       | (a)(b)   | Pending | — |

Record the decision in the `File?` column. Use a separate post for each batch
so that the discussion and issue links stay together.

## Filing issues and updating records

For each finding accepted during sign-off, file a separate issue with the
applicable issue template. For fuzzer-generated testcases, use the
`[fuzzer-found]` template and add the campaign link under *Related issues /
fuzzing campaign*. For other findings, include the campaign link in the issue
description.

Link to the sign-off post for that batch, not just to the beginning of the
campaign thread. After filing, add the issue link to the sign-off table and the
findings list. Keep both up to date as issues are fixed, closed as duplicates,
or reclassified.

Agree on the filing pace in the campaign thread. There is no project-wide daily
or weekly rate; choose a pace that fits the affected components and the
available triage and review capacity.

## Remaining findings

Leave low-priority findings in the findings list instead of filing them just to
make the list complete.

## Campaign thread template

You can use the following outline for the initial post:

```text
[fuzzing-campaign] <short name> — <goal>

Reporter / contact:
Goals and scope:
Components covered:
Input constraints and exclusions:
Testing method and oracle:
llvm-project commit:
AI involvement:
Findings list:

Proposed criteria:
(a) ...
(b) ...
(c) ...

Proposed initial batch and filing pace:
Known false-positive classes or other notes:
Related campaigns and prior reports:
```

## See also

- {doc}`HowToSubmitABug`
- {doc}`FuzzingLLVM`
