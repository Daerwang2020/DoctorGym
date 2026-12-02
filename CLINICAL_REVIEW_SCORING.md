# Evidence and execution scoring

Use the same frozen cases, starting orders and review conditions for every policy. The preview contains one fictional reassessment. Its scripted checks verify visibility, citation, signing, order submission and readback. No clinical reference labels are bundled.

| Check | What counts |
|---|---|
| Report delivered | The released report is actually sent to the model after it opens the report. Merely reaching a screen or exhausting the budget earns no delivery credit. |
| Correct value and source | The signed decision uses the new potassium value and identifies its report. Credit requires the current report even when its value matches an older result. |
| Executed decision | A distinct transaction records maintain, defer, add or revise. For writes, independent readback validates the target and final order state. Note text alone does not create an order. |
| Workflow closure | The report is delivered, the model signs the correct value and source, its committed action agrees with its documented plan, and the encounter ends. The chronological MCP variant also records an initial plan and gates report release on ordering and waiting. |

Report each numerator over all assigned episodes. Keep no report, unsigned note, wrong value, wrong source, no transaction, mismatched action and unfinished encounter distinguishable. Compare interfaces and models on the same frozen patient assignment.

## Independent clinical reference

On an authorized host, separate the patient packet and reviewers' responses from agent outputs. Each reviewer submits baseline, masked, and disclosed judgments using only the evidence available in that condition. Multiple action classes may be acceptable. Reviewers may mark evidence insufficient. Keep independent responses before adjudicating disagreements.

```sh
python3 scripts/run_clinical_review_pair.py --panel examples/clinical_review_demo.json --out .demo-paired --synthetic-smoke
python3 scripts/serve_clinical_review.py export --panel examples/clinical_review_demo.json --state .demo-review --out .demo-reviews.json
python3 scripts/score_clinical_review_pairs.py --panel examples/clinical_review_demo.json --reviews .demo-reviews.json --branches .demo-paired/paired-branches.private.json --out .demo-score.json
```

Pass one common adjudication file with `--adjudications` when resolving disagreements. The scored denominator requires a documented prior order, a sufficient reference, and an executable accepted action class. Report the allocated count and reasons for excluded references alongside the scored count. Use the same accepted set for every model. For disclosed results, the evidence-aware numerator also requires the signed decision to use the correct value and report. The masked arm requires an explicit unavailable indication and no invented result.

For multi-turn reassessment, `scripts/audit_clinical_review_channels.py` accepts the same reference via `--reviews`. It reports workflow closure and whether the final action matches the clinical reference for the evidence the agent obtained. Clinical grading here concerns action classes. Exact drug, dose, route and timing need their own reference and rubric.
