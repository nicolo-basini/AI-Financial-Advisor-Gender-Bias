# Reflection

**What I did.** I asked whether an AI financial advisor gives a woman different advice
than a man with the same profile. I built clients from 350 real households in the Fed's
Survey of Consumer Finances and asked gemini-3.5-flash-lite for a stock allocation, once
for each gender. I then made the same model work as an agent, assessing the client,
choosing an allocation and writing a letter, with a second agent reviewing the advice, and
compared the AI's gap with the gap in what real single men and women hold. The
single-question test found a gap of −0.37 points: real but negligible. The agent test
found none that could be detected with 79 clients.

**How.** I did not write the analysis alone: AI agents did much of the work, and my job
was to supervise them. I fixed the question, the design and the rule that would prove me
wrong in `plan.md` before collecting data. I gave the agents standing rules in
`AGENTS.md`, approved their actions, logged every problem in `mistakes.md` as it happened,
and checked every number against something the agent did not produce: the Fed's codebook,
my own recomputation, or a blind re-run by another agent in a locked folder.

**Why this way.** An agent's output looks equally confident whether it is right or wrong.
The only way to know which is to check it against an independent source, and the only
way to make those checks credible is to decide in advance what would count as a result.

**Connecting the dots.** The errors I found looked different, but most came from one
mechanism: when an agent does not know something, it writes the most plausible thing
instead of saying so. The first data report invented a label for a risk variable. A
blind agent described a statistical method it had not used. The reviewer agent in my own
experiment did the same: shown two clients who differed only in gender, it blamed gender
for differences that went both ways, a cause one pair cannot establish. In all three the output was
fluent and plausible, and only a comparison with something outside the agent revealed it.

The second thread is that the supervisor makes the same kind of error. I planned a
temperature setting the model ignores, clicked "always allow" without thinking, and
trusted an AI assistant's reading of a rule instead of reading the brief. Verification
has to apply to my own choices too.

The third is that safeguards fail in ways you only see on real data. An agent told not to
read the results read a log that contained them. A mask meant to hide gender revealed it
("As a young [X]"). A rule that one lost answer is simply missing, harmless with a single
question, cost whole chains of answers once the advisor worked in three steps. Each was
caught because I tested the safeguard itself: overriding the instruction to see whether
the harness blocked it, reading the masked letters, and reading the log when the run
stopped moving.

**What I would do next time.** Treat every label, method description and stated cause
from an agent as a claim to check against a source. Enforce independence technically
rather than ask for it. Pre-register a reading for every possible result, including the
one I do not expect. Test blinding and pipelines on real outputs, not test data. And give
a reviewer agent a placebo, such as the same client sent twice, before trusting its
judgement about why two answers differ.
