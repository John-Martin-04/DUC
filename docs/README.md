# Project documents

These files track the state of the DUC project: what the system is, how it is evaluated, what was decided and why, what has been measured, what could go wrong, and what comes next. They are the working record behind the seminars and the source for the thesis chapters.

| File | Holds | Update when |
|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Components, data flow, message topics, run outputs, deployment options | A component, topic, output file or script changes |
| [PROTOCOL.md](PROTOCOL.md) | Splits, metric, seeds, selection rule, tuning budgets, reporting rules, acceptance target | A rule is decided; frozen on 16 December 2026 |
| [DECISIONS.md](DECISIONS.md) | Dated log of decisions, with the reason and the commit | Every time a choice is made, the same day |
| [RESULTS.md](RESULTS.md) | Every number that is presented: value, split, seeds, source folder, status | Before a number goes on a slide or into the report |
| [RISKS.md](RISKS.md) | Open concerns and foreseen problems, with impact and mitigation | A concern appears, changes or is closed |
| [ROADMAP.md](ROADMAP.md) | Work by week until the 14 January presentation, and later ideas | Each week, and after each seminar |

Rules that keep them useful:

- A number on a slide must have a row in RESULTS.md first, including whether it is a validation or a test score.
- A choice made in a chat, a meeting or a seminar goes into DECISIONS.md the same day.
- Items marked **[check]** are things not yet confirmed against the code or the data.
