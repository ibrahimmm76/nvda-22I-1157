# nvda-22I-1157 — NVDA Market Intelligence Service

A self-operating MLOps service that estimates, at each NVDA session close, the
probability that the next session closes higher. In replay mode it polls the
instructor market API, validates data, checks drift, predicts, submits, and
retrains on drift without manual steps.

> Status: work in progress. See [PLAN.md](PLAN.md) for the plan and how it has
> changed. This README is filled in as each component lands.
