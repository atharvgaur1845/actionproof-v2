# One-minute script (deck v5)

About 150 words. Slide numbers in brackets.

[1] In agentic RL, every rollout in a GRPO group meets the same hidden world: the same database, the same silent fault. We asked what GRPO learns then.

[2-3] Take a costly check, like reading a record back after a tool says "ok". GRPO divides by the group's standard deviation, but that spread belongs to one hidden world, so each world's stakes cancel. [4] What is left is a vote: GRPO learns to check if most worlds favour checking, however costly the rare ones are. Make a rare fault a thousand times costlier: GRPO's update does not move.

[5] On 731 registered analytical cases the theory predicted GRPO's decision in all 721 decided cells; one prediction failed and one was untestable. [6] On a 3.35B Cohere agent, the std-free estimator raised verified completion from 0.687 to 0.807; GRPO stayed exactly at the warm start, so that test is degenerate. [7] A one-run cost test matched the theory.

[10] The grouping structure of an RL objective can decide which parts of the reward an agent learns to care about.
