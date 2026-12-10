# AgentWindTunnel development guide

AgentWindTunnel is an open-source evaluation platform for tool-using AI agents operating in a simulated business environment.

## Work in stages

- Work incrementally. Keep each response within the current stage. Never implement the entire project in a single response.
- Inspect the existing repository files and applicable instructions before making changes.
- Before implementing a significant module, ask the project owner to explain the problem and propose their own solution. Wait for their response and challenge incorrect assumptions with concrete reasoning.
- Before implementing a significant architectural decision, explain its purpose, the trade-offs among relevant options, and why the chosen approach fits the current stage.
- At the end of the stage, provide the report below and wait for the project owner to explicitly request the next stage.

## Implementation and evidence

- Prefer straightforward solutions. Add frameworks only when they solve a concrete problem that justifies their complexity.
- Use typed Python, clear module boundaries, and dependency injection for external services and other replaceable dependencies.
- Write tests for every significant behavior, including consequential failure cases.
- Never fabricate benchmark results, performance numbers, completed functionality, or deployment claims. State which claims have been verified and which remain unverified.
- Include reproducible setup and execution instructions, with prerequisites and commands for running and testing the current implementation.

## Simulation and evaluation boundaries

- Run all simulated business actions in an isolated local environment. Use synthetic data and simulated transactions exclusively. Keep real customer data and real transactions out of the simulation.
- Keep evaluator answer keys and hidden test fixtures outside the evaluated agent's accessible context, including its prompts, tools, files, and tool outputs.
- Supply credentials through environment variables and never commit them.

## End-of-stage report

- Files created or modified.
- Architectural decisions and their trade-offs.
- Tests executed and their results. Say explicitly if no tests ran.
- Limitations and any verification that remains outstanding.
- Interview questions the project owner should be able to answer about the work in this stage.
