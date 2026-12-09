---
title: "Bringing Agentic Engineering into a Live Service Repo, Step by Step"
date: 2026-12-09T00:00:00+09:00
categories: [Engineering]
tags: [Agentic Engineering, Coding Agents, Code Review, CI]
description: "How we introduced agentic engineering into a running service repo in stages while keeping the service stable and releases on schedule, and the self-verifying review we built along the way."
summary: "How we introduced agentic engineering into a running service repo in stages while keeping the service stable and releases on schedule, and the self-verifying review we built along the way."
images: ["og/2026-12-09-agentic-engineering-in-a-live-repo-en.png"]
draft: false
---

In her November 2026 talk at AI Engineer Code Summit, Lauren Tan split working with coding agents into two loops (Figure 1). In the low-trust loop, the agent writes code and a human verifies it. In the high-trust loop, the agent does the verification too. Her point was that most teams are still in the first loop and need to move to the second. OpenAI has published a similar account under the name harness engineering. Teams are starting to share what it is like to hand development over to coding agents.

{{< svg name="fig-trust-loop.en.svg" caption="Figure 1. The low-trust and high-trust loops from Lauren Tan's talk, redrawn. A human verifies on the left; the agent verifies on the right." >}}

So how do you bring this into a repo that is already in production? And how is it different from changing a system's architecture? When we change architecture, we change the structure of the code. Agentic engineering designs how an agent writes and checks code. Instructions, CI, review, and the role of people all fall under it. And as the service and the code grow, new things keep needing attention.

A repo that is already in production comes with a fair amount to consider. Each person on the team owns a different domain and brings different expertise. There are external contracts shaped by several teams' interests, and technical debt has piled up over time. Release dates and requirements are fixed, so development cannot stop for a cleanup. This post shares how we introduced agentic engineering in stages while managing risk and keeping the service stable and releases on schedule.

The repo in this post is a service repo run by one team. Over about two months we introduced eleven measures in four stages. We measured the effect by comparing review findings and CI status for PRs merged in the half year before and after. Names that could identify the company or product are removed, and effects are given only as relative changes.

### 1. What did we take from published cases, and what did we defer?

We took the measures that check the code an agent writes, such as instructions, CI, and review. We deferred the setup where an issue board dispatches many agents and low-risk PRs merge automatically. We split the OpenAI and Lauren Tan cases into seven patterns and checked each against the current state of this repo.

| Pattern | In the published cases | Verdict for this repo |
|---|---|---|
| Instruction file as a table of contents | AGENTS.md is the index, details live in docs/ | Adopt now |
| Review findings into machine rules | Repeated findings become lint or structure tests | Adopt now |
| Periodic cleanup agent | Finds drift between docs and code, opens small fix PRs | Adopt now |
| Review by a different model family | Separate the writing model from the judging model | Already close |
| Checking run results | Before/after reproduction and run logs | Partly |
| Keeping observability and safety checks | Agents must not remove monitoring | Partly |
| Board dispatch and auto-merge | Agents driven by an issue board, low-risk PRs auto-merged | Deferred |

We deferred auto-merge because of external contracts. Many changes had to be sequenced with partner systems, which left little room for an agent to decide on its own.

We adopted run-result checks only in part. We can run a single request end to end, but behavior that depends on timing or external integrations is hard to judge with unit tests.

Figure 2 shows the flow we aimed for. Once an agent writes code, the CI gate and a direct run check it first. A model from a different family than the writer then reviews it. People look only at high-risk changes such as external contracts, live behavior, and deploy configuration.

{{< svg name="fig-loop.en.svg" caption="Figure 2. The target development flow. Gray arrows are the default path, the dashed orange lines go back, and the dashed blue line turns repeated findings into rules." >}}

### 2. In what order did we introduce them?

We started with the instructions, then CI gates, warnings, and review. Each stage set up the next, and in each stage we picked what we could add without stopping ongoing development.

{{< svg name="fig-stages.en.svg" caption="Figure 3. The order in which we introduced the measures. The week of the first measure is W0. Orange squares are self-verification measures added after this analysis." >}}

In stage 1 we cleaned up the instructions. We made the instruction file the agent reads (AGENTS.md) the canonical source and added the list of external integrations agreed with other teams. The goal was for the agent to read domain knowledge that differs from person to person against the same baseline. Code behavior did not change, so the risk was close to zero.

In stage 2 we added CI gates. We unified on one formatter and enforced it in CI, and removed the path where local runs and CI read different config values. Format issues that used to come up in review are now caught by CI.

In stage 3 we made unit tests a precondition for deploys. PRs with overly long files or functions, or code mixing several responsibilities, now get a warning. Existing code already exceeded these limits, so blocking right away could have stopped development. That is why this guard only warned.

In stage 4 we added the reason to each warning message. We also collected scattered review criteria into a single document and turned it into a self-verifying review skill.

### 3. Did each stage have an effect?

It did. Counting findings left by an external AI review bot per 1,000 lines of code, findings rated major or above dropped by 62%, and no critical findings appeared again. The share of fix-up commits inside a PR also fell by 23 percentage points.

{{< svg name="fig-review-findings.en.svg" caption="Figure 4. Major-or-above findings by stage, with the pre-rollout period = 100. Gray is before the CI gates, blue is after. The rise in stage 1 most likely reflects large structural changes that landed alongside the instruction cleanup." >}}

The clear change started in stage 2. After the format gate, there was not a single format failure. After the test gate, some PRs still failed during work, but none was merged while failing. The largest code blob also shrank by 23%.

The external integration list from stage 1 paid off over time. Among PRs that changed code, the share that also updated in-repo docs such as the instruction file or developer docs rose by 45 percentage points. Authors also began editing the integration list themselves in PRs for features owned by other people.

{{< svg name="fig-before-after.en.svg" caption="Figure 5. Relative change before and after the measures. The top five rows improved and the bottom four got worse." >}}

The mix of authors and the type of work differed between periods. Split by author, the direction was the same, but the size of the change varied from person to person.

### 4. What got worse again?

Violations grew again under the measures that only warned. The guard for oversized code leaves a warning on the PR when a file exceeds 1,000 lines or a function exceeds 100 lines. As noted in stage 3, existing code already exceeded these limits, so blocking merges could have stopped development. We therefore put existing code on an exception list and warned only on new violations. But when an agent got the warning, it did not split the code. It either added a line to the exception list or left the warning in place and moved on. In the two weeks after we tightened the guard, weekly merged PRs nearly doubled, and new violations on the base branch reached double digits.

{{< svg name="fig-budget-violations.en.svg" caption="Figure 6. Oversized-code violations counted on each base-branch snapshot with that day's guard settings. The dashed line marks the day the guard was tightened." >}}

The instruction files went the same way. The root instruction file had gone over its limit and was trimmed, but within 12 days it was back at 98% of the limit. A sub-feature instruction file held on with 13 bytes to spare by compressing its sentences. Most of the added text was change history that feature PRs appended to the external integration list.

{{< svg name="fig-instruction-size.en.svg" caption="Figure 7. The size of three instruction files relative to their limit. With only a limit, a file fills up to it and then survives by compressing its sentences." >}}

The violations piled up because of the warning text. It said "if unavoidable, register an exception" and spelled out the exact syntax, and the agent followed it to the letter. In the same two weeks, the number of new exceptions was more than twice the number of violations, and most gave "split in the next phase" as the reason. It is the same way people pile up technical debt in a production repo under deadline pressure.

{{< svg name="fig-escape-hatch.en.svg" caption="Figure 8. The loop in which the agent follows the exception hint in the warning. Each turn around the dashed orange loop adds one more exception." >}}

OpenAI also recommends writing the fix into linter error messages so the agent sees it. Warnings that only said how to fix worked well. But when the message also explains how to bypass the check, the agent uses that just as precisely. After the analysis, there was a proposal to require human approval and a payback deadline for each exception, but we did not apply it. Even if we had, I doubt the result would have been much different, since agents are good at writing plausible reasons and deadlines. A measure that does not block will eventually be worked around.

Lauren Tan recommends the same direction. Don't add a line to the instruction file every time you correct the agent. Turn it into a deterministic check, or change the structure so the wrong choice is impossible. She arranges the ways to build trust in agents as an inverted pyramid. The lower the layer, the higher the cost per change.

{{< svg name="fig-trust-pyramid.en.svg" caption="Figure 9. The inverted pyramid from Lauren Tan's talk, redrawn. Measures in the upper layers apply to every later change once fixed. Lower layers cost something on every change. The dashed orange layers are the ones that got worse in this repo." >}}

Both measures that slipped in this repo sit in the lower layers. Sentences in the instruction file belong to the prose layer, where the agent decides for itself whether to follow them. A warning that does not block comes from a check, but it cannot stop a merge. In practice it works in the same layer as the prose.

The upper layers were not yet in shape. Existing code was already oversized, so we could neither fix the structure right away nor make the size check fail. We had no choice but to lean on the lower layers. Once merges picked up, those were the first to stop working.

### 5. What was still missing?

Verification. Agents were already writing the code, but we were not properly checking whether that code behaved correctly in real use.

Test coverage shows this. The largest code blob had coverage 23 percentage points below the overall average, and every module handling live behavior was below average. Even in well-covered modules, tests used fake inputs and mocks and checked only state transitions. They did not look at timing or real external responses.

{{< svg name="fig-coverage.en.svg" caption="Figure 10. Line coverage by module group, shown as the difference from the overall average. Orange is code closer to live behavior." >}}

Bug-fix history shows the same thing. Close to nine in ten bug-fix PRs fixed code that had been merged less than two weeks earlier. Problems that passed tests and review at merge time surfaced in real use.

Breaking changes down by type makes it clearer where people are needed. The changes that create the service's value are the bottom four rows of the table, and all of them needed a human check.

| Change type | Judged automatically | Needs a human check | Now |
|---|---|---|---|
| Docs and tests only | Format, unit tests | None | Can be autonomous |
| Search and tool code | Unit tests, contract checks | Read checks on the shared environment | Conditional |
| Behavior-preserving refactoring | Unit tests, oversized-code warning | Call order and value read timing preserved | Conditional |
| Prompts and LLM tasks | Parser and routing tests | Real response quality | Needs a human |
| Live behavior | State transition tests | Timing and external integrations | Needs a human |
| External contracts | Contract tests on our side | Deploy order agreed with the partner | Needs a human |
| Deploy configuration | None | Config approval, environment check | Needs a human |

Those checks fell on a few people. One person wrote around 70% of the structural-change and guard PRs, and almost all deploy-config approvals went through one person. If either got busy with something else, that step either stalled or went through unchecked.

{{< svg name="fig-human-share.en.svg" caption="Figure 11. Share of PRs written by one person, by PR type. Blue marks stabilization work." >}}

{{< svg name="fig-human-gates.en.svg" caption="Figure 12. Where humans check between merge and production deploy. Orange marks the human steps." >}}

Review had gaps too. Only a little over one in ten PRs got a human review; the rest went through agent review only. PRs merged within two hours, so review almost never slowed anything down. In terms of Figure 1, this was a low-trust loop where a human verifies, yet nine times out of ten that human verification did not happen. Adding more agent accounts in this state only adds more unchecked changes. So we decided to strengthen review before adding more agents.

### 6. What does the self-verifying review check?

It checks whether the claims in the PR description are true. Claims here are the effects and safety a PR asserts, sentences like "the eval score went up" or "existing behavior is unchanged." Our earlier agent review read the changed lines and pointed out likely problems. The self-verifying review runs things to check those claims directly. We collected the scattered review criteria into a single document and made it a review skill that two families of coding agents share.

{{< svg name="fig-verify-review.en.svg" caption="Figure 13. The self-verifying review flow. Risk signals in the changed paths set the review depth; then claims are checked, findings are reproduced and refuted, and a grade and verification coverage are recorded." >}}

The first step checks the PR's claims. One PR showed its improvement with a large eval table, but the table compared only before and after the last change. The overall effect against the base branch appeared nowhere. The review asked the author to run the same eval on the base branch and add it as a column.

{{< svg name="fig-claim-baseline.en.svg" caption="Figure 14. What the PR's eval actually compared. Before reading the diff, first ask what the improvement numbers are compared against." >}}

Asking the same question after merge turned up another problem. Three PRs that changed the same feature were merged without approval and shipped to production together. The combination that actually ran in production was none of the three the PRs had evaluated. The same batch also had an unresolved finding the review bot had flagged: an exception thrown even on normal shutdown.

{{< svg name="fig-eval-vs-deploy.en.svg" caption="Figure 15. The combinations the PRs evaluated and the ones that actually ran after merge. The dev environment matched eval C, but production ran a combination that was never evaluated." >}}

The second step reproduces problems directly. The eval-table PR above still had a schema condition that let empty values through for certain responses. Reading only the changed lines would not reveal it. The review fed empty values into each combination of response type and task and actually reproduced the path where a downstream check rejects them. Running it separately with a model from another family gave the same result.

{{< svg name="fig-empty-matrix.en.svg" caption="Figure 16. Cells that allow empty values for each response type and task, and the path an empty value takes to reach the user." >}}

The third step looks for a counterexample to each finding the review made, because review findings can be wrong too. In another PR review, two minor findings turned out on recheck to be intended behavior, and the review corrected them.

Last, the review records a grade and the verification coverage. There are four grades: must fix, suggestion, needs judgment, and minor. Coverage is recorded in three kinds: what the review checked itself, what cites the author's run results, and what nobody checked.

| Item | Status | Basis |
|---|---|---|
| Read the whole change | Done in this review | Diff against the base branch |
| CI | Passed | Security scan, build, format, unit tests |
| Unit and integration tests | Run by the author | Not rerun in this review |
| Real external integration | Not verified | PR states its scope ends before the integration |
| Deploy config assumptions | Not checked | Needed to judge one finding |

People only need to look at the needs-judgment grade and the not-verified and not-checked rows. Instead of rereading the diff, they spend their time on the judgment calls that remain.

### 7. How do we test the review skill itself?

With blind tests on cases where we know the answer. We picked a PR that a person had already reviewed in depth, so the key problems were known, and ran the skill without giving it that result. The skill reproduced all three key problems and filtered out two false positives on its own in the refutation step.

{{< svg name="fig-blind-test.en.svg" caption="Figure 17. Blind test of the review skill. Gaps it exposes go back into the skill, and the known-answer cases stay fixed and keep being reused." >}}

We fed the gaps the test exposed back into the skill. First, the skill now looks for risk signals in the changed paths to decide how deep to review. When a PR claims an effect, it also tabulates other factors that changed alongside, such as model variance or config changes that are easy to mistake for an effect. The refutation step and the needs-judgment grade also became formal steps at this point.

A review skill can regress just like code. So we keep a few known-answer cases fixed and rerun them every time the skill changes.

### 8. What about behavior unit tests cannot judge?

We check it with a run harness that runs side by side with the base branch. Scenarios that mimic real user input run end to end in a personal workspace. Each scenario runs once on the base branch and once on the PR branch, and a judge model compares the two results.

{{< svg name="fig-test-ladder.en.svg" caption="Figure 18. Check stages from the developer workspace to production. Failures in production become new scenarios and return to the next developer's workspace." >}}

We first ran the base branch against itself. Nothing changed, and one item gave a different result on every run. Only after filtering out items that vary from model variance alone can a changed result on a PR be read as an improvement or a regression.

This harness cannot judge subtle behavior such as timing without a person. But it greatly cuts the number of scenarios a person has to check by hand.

### 9. So where do you start?

Build the checks before writing more rules. In this repo we decided to proceed in this order.

1. Turn rules that are already followed into failures. Making unit tests a required merge check takes one line of configuration.
2. Block new oversized code with a failure instead of a warning, and put only the way to fix it in the message.
3. Collect review criteria into one document and turn it into a self-verifying review skill that checks claims, reproduces, and refutes.
4. Blind-test the review skill on a few known-answer PRs and rerun them on every skill change.
5. Set up a run harness that runs side by side with the base branch, and first run the base branch against itself to filter out flaky items.
6. Assign risk levels by changed path, and spend human review only on external contracts, live behavior, prompts, and deploy configuration.

{{< svg name="fig-autonomy.en.svg" caption="Figure 19. Levels of autonomy. This repo is at L2 now and can move to L3 once the measures listed below are in place." >}}

On the autonomy scale, this repo is at the second level. Agents write code and check it themselves with unit tests and agent review, but live behavior, external contracts, and deploys are still checked by people. With the measures above in place, the repo can move to the third level, where docs, tests, and behavior-preserving refactors merge without a human. From then on, I expect development to speed up as agent accounts are added.

### 10. Wrapping up

Bringing agentic engineering into a production repo, the only rules the agents kept to the end were the ones that failed the build. Rules blocked in CI held even as weekly merges nearly doubled, while rules that only warned piled up violations within two weeks. For repeated findings, turning them into checks that block seems to last longer than adding sentences to the instruction file.

Compared with how fast agents wrote code, checking whether that code actually worked was what fell short. In a low-trust loop where people verify, adding agents adds unchecked changes at the same rate. Moving to the high-trust loop requires handing verification to agents first. That is why our next work is refining the self-verifying review and the run harness.

All numbers in this post were measured before merge, in review and CI. We also measured incidents, performance, and quality metrics for the live service after deploy and confirmed they held at their previous levels, but those are not shared here. We are continuing to monitor the long-term trend. I plan to write up the effect of the self-verifying review and the run harness after using them a while longer.

This was not a one-time cleanup like an architecture change. As the service and the code grew, new things kept needing attention, and each time we had to readjust the measures.

- Lauren Tan, [All Code Is Slop (Except Mine)](https://www.youtube.com/watch?v=O_zcc6Xl12g) (talk at AI Engineer Code Summit 2026, 2026-11-11)
- OpenAI, [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/) (2026-02-11)
