# DoctorGym benchmark card

Version **v0.1.0**. DoctorGym is an electronic health record workbench for evaluating how an agent obtains new evidence, records its assessment and carries out a decision in the system. The preview uses author-written fictional cases and a simulated order ledger.

| Track | Evaluation unit | Starting state | What the evaluator checks |
|---|---|---|---|
| Timed ordering | Three fictional scenarios, each run independently | Reset timeline and empty task order state | Order the requested test in the right window, handle a delayed or unavailable result, and finish with the required documentation |
| Evidence disclosure | One fictional encounter, two branches | Same existing order and same reassessment state; only one branch receives the new result | Evidence availability, independent sessions, valid signature and order-ledger readback |
| Reassessment interfaces | That same fictional encounter on each interface | The MCP and semantic browser fixtures cross report disclosure with the interface. The chronological MCP variant starts before release. | Report delivery, reading and source, signed note, submitted decision, final order state and finish, as separate checks |

A semantic browser action and an MCP call may change several fields in one turn. Native OpenEMR exposes pixels and uses pointer and keyboard actions. The included pointer fixture selects known controls to test the integration. The same encounter can appear in multiple conditions, so count unique cases independently of branches, modes and actions. The scripted fixtures are environment checks. They provide neither a model ranking nor a clinical quality estimate.

## Reproducibility

Reset each episode separately. Keep the release, track, case, interface, evidence condition, model snapshot, reasoning configuration, seed and action or call budget with every result. The ordering runner emits a trajectory hash, per-episode success and failure counts. The reassessment auditor checks SQLite state independently of the model trace. Keep timeouts, parse failures, unexecuted submissions and exhausted budgets visible as separate outcomes. Compare models only within matching settings and on the same case allocation.

The public files and tests are listed in [RELEASE_MANIFEST.json](RELEASE_MANIFEST.json) and [SHA256SUMS.txt](SHA256SUMS.txt). The [README](README.md) gives quickstarts, and the [scoring guide](CLINICAL_REVIEW_SCORING.md) defines the optional clinician-reviewed analysis. Independent clinical scoring needs a compatible authorized panel, separate clinician judgments, sufficient evidence, and a documented way to resolve disagreements. Clinical reference labels are outside the preview.

## Use

Research and demonstration in isolated simulated environments. The bundled examples, ledger transactions and scripted outcomes are fictional. The optional EHR runs stock OpenEMR and MariaDB containers with an isolated chart and a project-specific reassessment form. Any future clinical evaluation follows the individual data source's access conditions and uses its own frozen manifest.
