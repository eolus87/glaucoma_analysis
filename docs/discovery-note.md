# Discovery note: home-tonometry (IOP) analysis pipeline

This note records the problem, the constraints and the decisions behind the project,
written the way a deployment would be scoped. It describes what the repository does
today. Items that only the author can answer are marked `TODO(owner)`.

## The problem

A home tonometer (the iCare HOME2) measures intra-ocular pressure (IOP) several times a
day. The readings reach the clinic through a vendor portal that has **no API**, so the
only way to the data is to log in, open a report and click "Download CSV". The export is
not analysis-ready, and what the person actually wants to know is whether pressure
changed between treatment periods, for each eye, without hand-editing a spreadsheet.

## Who it is for

- **The person running it.** They download or drop in an export, edit one config file and
  run one command. They never edit code.
- **A clinician reading the output.** The deliverable is a set of figures and one HTML
  report that opens offline, not a dashboard that needs hosting.

`TODO(owner)`: how this was actually used, by whom, and how often. Say only what you are
comfortable publishing; the repository itself makes no claim about the author's health.

## Constraints

| Constraint | Consequence |
| --- | --- |
| No portal API | The download is browser automation (Playwright), kept separate from the analysis so a manual export works too. |
| Awkward export (semicolon CSV, both eyes in one row, posture and angle in one text field, identifying columns) | A dedicated parsing step splits the eyes and drops identifying columns before anything is written. |
| Imperfect readings | Plausibility limits and a list of corrupted days, both set per eye in configuration. |
| Health data and portal credentials | Credentials come from a git-ignored `.env` and personal settings from a git-ignored `config/config.yaml`. Real data lives outside the repository. Public examples use synthetic data. |
| Someone else must be able to run it | Everything that varies is configuration, validated at startup with an error that names the offending key. |

## Decisions

- **Configuration, not code.** Thresholds, treatment periods, annotations and excluded
  days are data. A bad value stops the run at startup instead of producing a quietly wrong
  figure.
- **Clean once.** Limits and excluded days are applied in a single step before any plot or
  report is built, so every output sees the same data. This replaced per-plot filtering,
  which had let corrupted days reach the report.
- **A self-contained report.** One HTML file with the plotting library embedded: it can be
  emailed or opened without internet access.
- **Synthetic data in the repository.** A small generator produces readings with sensor
  glitches and one corrupted day on purpose, so the cleaning rules have something to
  catch, and the test suite and CI run without credentials.
- **Tests for the bugs that were actually hit.** Each failure listed in the README has a
  regression test, and each guard was checked by reintroducing its bug (see below).

## What was deliberately not built

- **Diagnosis or treatment advice.** The tool visualises measurements. The README and the
  demo page say so explicitly. The report itself carries no such notice, so anyone sharing
  a real report should add context. `TODO(owner)`: whether to add a footer to the report.
- **Support for other devices or portals.** Only the iCare HOME2 export is supported and
  tested. The parser and the download step are specific to it.
- **A significance test between treatment periods.** The report shows descriptive
  statistics and a per-period linear trend with a 95% confidence interval, and no
  hypothesis test. `TODO(owner)`: your reasoning for leaving it out.
- **A hosted service.** It runs locally on one machine. `TODO(owner)`: the reason (data
  sensitivity, effort, or both).

## Handover

What a new user gets: a README with a runbook and a "when something breaks" table, a
documented example configuration, a synthetic dataset that runs end to end with no
account, locked dependencies (`uv.lock`), a test suite, and CI that runs the suite and the
whole pipeline on every push.

## How it was built with an AI coding assistant

The test suite, the refactors that made the code testable, the CI workflows and the
pre-publication clean-up were done in working sessions with Claude Code. The method matters
more than the tool:

- **Tests first, then change.** Before the code was restructured, the pipeline's outputs
  (the cleaned CSVs and the HTML report) were saved, and after each refactor they were
  compared byte for byte. A change that altered an output would have been caught.
- **Tests that can fail.** For each regression test, the fix was removed on purpose and the
  matching tests had to go red before the fix was restored. This is the check that
  separates a guard from decoration, and it is the main protection against an assistant
  making a plausible but wrong change.
- **A gap the tests exposed.** Writing the config tests showed that "bad dates are
  rejected" was only true for malformed dates: impossible ones such as `2025-02-30` passed
  the format check. The tests recorded the gap as an expected failure, and the validator
  was then changed to parse real calendar dates.
- **A history check before publishing.** The original repository's history was scanned
  before publication. It held personal details, so the public repository starts from a
  fresh single-commit snapshot instead of carrying that history over.
- **Conventions in writing.** Code style (import grouping, private names, public functions
  first) was set by the author and applied across the repository.

`TODO(owner)`: which parts of the original pipeline (before the tests) were written with
an assistant, and how you reviewed its output.

## Post-deployment review

`TODO(owner)`: what you would change after using the pipeline for a few months. The known
technical limits are listed in the README under "Limitations and next steps".
