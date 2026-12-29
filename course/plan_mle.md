=== who | Who this course is for
You can already write Python and train a model with scikit-learn (the Python Foundations course and Machine Learning lessons 1 to 5 cover that). This course teaches what comes next: turning a model that works once on your laptop into a service that other people rely on every day, and keeping it working.

Every lesson has the same parts as the rest of Cormandria: definitions, worked examples you can edit and run, practice with new examples each time, a test after each topic (80% to pass, 3 tries, then a 1-hour wait), two final exams (3-hour wait after 3 tries) and a mini project with automatic tests. Everything runs in your browser, so the practice uses Python versions of the real tools: you write the logic of a pipeline, a model registry, a validation step or a drift check, exactly as you would in production.

=== level1 | Level 1 · From notebook to project
1. **What ML engineering is**: the ML lifecycle, who does what, and why most models never reach users.
2. **Reproducible projects**: random seeds, configuration files, pinned versions and project layout, so a result can be repeated next month.
3. **Data validation**: schemas, range and missing-value checks, and stopping bad data before it reaches a model.
4. **Feature pipelines**: scikit-learn Pipeline and ColumnTransformer, fitting on training data only, and avoiding leakage.
5. **Experiments and model selection**: cross-validation, tracking runs, comparing models fairly and choosing a metric that matches the business.

=== level2 | Level 2 · Shipping a model
6. **Packaging and versioning models**: saving and loading models, version numbers, a model registry and model cards.
7. **Serving predictions**: batch and online prediction, request validation, response formats and failing safely.
8. **Testing ML systems**: unit tests for features, data tests, model quality gates and tests that catch silent errors.
9. **CI/CD and containers**: what a pipeline runs on every change, what goes in a container, and release checklists.

=== level3 | Level 3 · Running it in production
10. **Monitoring and drift**: logging predictions, late labels, data drift with PSI and the KS test, and alerts that people act on.
11. **Retraining and safe rollouts**: when to retrain, shadow tests, canary releases, A/B tests and rollbacks.
12. **Speed and cost**: latency budgets, batching, caching, smaller models and the bill at the end of the month.
13. **Feature stores and data over time**: the same features in training and serving, and joins that never look into the future.

=== level4 | Level 4 · Systems people can trust
14. **Responsible ML in production**: checks across groups, privacy, records for an audit, and reviews after an incident.
15. **Running language models in products**: prompt versions, test sets, tracing, guardrails and cost control.
16. **Designing ML systems**: from a vague wish to requirements, a drawing, numbers and trade-offs, also for job interviews.
17. **Capstone: a production ML service**: build the whole loop for a hospital readmission model, from raw data to monitored releases.

=== skills | What you can do at the end
- Turn notebook code into a tested, versioned pipeline that anyone can rerun.
- Validate data and models automatically, and block a bad release.
- Design a prediction service with clear inputs, outputs and failure behaviour.
- Watch a live model, spot drift and decide when and how to retrain.
- Explain these decisions in a job interview, with the vocabulary teams use.
