# Retrieval Showcase Queries

Use these live to demonstrate retrieval quality and limits.

## 1) Standards and conventions
- "What naming conventions are consistently used in this codebase?"
- "What code style patterns are repeated across modules?"
- "What standards appear to be enforced implicitly?"

## 2) Architecture patterns
- "What are the dominant architectural patterns (layering, modules, boundaries)?"
- "How does data flow from input to output in this codebase?"
- "What coupling points look risky?"

## 3) Error handling and resilience
- "How are errors handled and propagated?"
- "Where do we retry, fallback, or fail fast?"
- "What parts do not appear to handle failures explicitly?"

## 4) Testing and quality
- "What testing patterns are present and what is missing?"
- "How are integration points validated?"
- "What would likely break first if refactoring starts?"

## 5) Retrieval stress tests
- "Answer this only from source evidence: what does this repo do?"
- "Give confidence levels for each claim and show source files."
- "What can you not conclude from retrieved chunks yet?"

## 6) Demonstrate tuning live
- Ask the same question with `Top-K=3` and then `Top-K=8`.
- Compare citation coverage and answer confidence.
- Show one weak answer, then refine query wording and rerun.
