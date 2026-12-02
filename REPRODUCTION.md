# Reproducing DoctorGym

## What is available

| Item | Input | Reproduction available here |
|---|---|---|
| Four fictional workflow cases | Bundled JSON and SQLite sessions | Ordering, report disclosure, signing, native and semantic form interaction, MCP and ledger audit |
| Paper tables | Aggregate CSVs in paper/tables | Values, denominators, source-document digests, LaTeX rendering and paired training intervals |
| Restricted medication panel | Approved source extracts and controlled prior allocation/exclusion manifests | Panel construction, reserve selection, before/after disclosure, readback and optional blinded scoring |
| Multitask SFT and GRPO study | Prepared authorized training files, archived teacher actions, model weights and veRL runtime | Original preparation, reward, trainer and evaluation entry points |

The four fictional cases illustrate the interface contract. Reproducing a historical clinical score also requires its exact weights or gateway snapshot, cohort assignment, source extracts and evaluation configuration. The project code license covers project-owned code. It grants no rights to the upstream records, images, checkpoints or third-party software.

## Controlled data

MIMIC-IV Hosp/ICU supplies patient-linked labs, admissions, pharmacy orders and ICU events. eICU supplies the separate active-acquisition cohort. CheXpert supplies radiographs with image-level labels. OpenI and AbdomenAtlas are standalone reference tracks. Obtain these under their respective agreements. [MIMIC-IV](https://physionet.org/content/mimiciv/) · [eICU](https://physionet.org/content/eicu-crd/2.0/) · [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) · [OpenI](https://openi.nlm.nih.gov/) · [AbdomenAtlas](https://github.com/BodyMaps/AbdomenAtlas2.0)

Run restricted processing inside the approved environment. The full pool builder accepts project source indexes and the bundled catalog; see its command help for output arguments. CLINICAL_SQLITE_INDEX is the SQLite database with the pharmacy, poe and emar tables used by the panel builder. The private cohort index must also carry the stay-to-admission mapping. ICUSTAYS_CSV is the uncompressed ICU stays file. Patient-specific evidence and row-to-source locators stay with the data holder. The paper panel requires additional historical allocation and exclusion files because its patients were drawn from a previously evaluated pool. A fresh draw is an independent replication and should receive a different panel identifier.

```sh
python scripts/freeze_patient_pool.py --help
python scripts/prepare_clinical_review_panel.py --private "$PRIVATE_ROOT" --training "$TRAINING_ROOT" \
  --raw "$CLINICAL_SQLITE_INDEX" --icustays "$ICUSTAYS_CSV" --output "$NEW_PANEL_DIR" --limit 16
python scripts/freeze_clinical_review_reserve.py --help
```

Use the held-out panel only for evaluation and clinician review. The 228 timed legacy-evaluation patients have known prior exposure in this project. Primary versus reserve reassessment membership and the endpoint of each evaluation are described in the manuscript. A missing clinical reference yields no clinical score. The publicly bundled fixture includes the per-case schema for a new compatible panel.

## Training on the authorized host

The reported 4B run used veRL 0.10.0.dev0, Torch 2.14.0+cu130, vLLM 0.34.0, Transformers 5.18.0 and PyArrow 24.0.0. The veRL dev build's exact upstream commit was not recorded in the package metadata. The full-study recipe requires an existing warm 40-step SFT checkpoint and the protected manifests described below. Standard model weights alone cannot recover that run.

The preparation stage verifies hashes for a prior mixed-task SFT directory, a checked teacher directory, and a patient-indexed screening file. Its output includes SFT messages, GRPO prompts and rewards, development inputs, administration context and a file manifest. Use a fresh preparation directory and an empty checkpoint destination.

```sh
export DG_WORKBENCH="$PWD"
export PYTHONPATH="$PWD/scripts:$PWD"
export DG_PYTHON=/absolute/path/to/verl-environment/bin/python
export DG_DATA=/absolute/path/to/new-prepared-data
export DG_OUTPUTS=/absolute/path/to/checkpoints
export DG_WARM_CHECKPOINT=/absolute/path/to/warm-sft-hf
export DG_BASE_CHECKPOINT=/absolute/path/to/base-hf
export DG_RAY_TMP=/absolute/path/to/local-ray-tmp
"$DG_PYTHON" scripts/archive_teacher_posttrain.py prepare --source "$PRIOR_MIXED_SFT" \
  --teacher "$VERIFIED_TEACHER" --screening "$SCREENING_JSONL" --output "$DG_DATA"
"$DG_PYTHON" scripts/archive_teacher_posttrain.py preflight --data "$DG_DATA" --model "$DG_WARM_CHECKPOINT"
bash scripts/run_archive_teacher_posttrain.sh sft
bash scripts/run_archive_teacher_posttrain.sh grpo
```

For the archive study the learner generates the medication action from a saved state. The environment executes the remaining routed steps and rereads the ledger before assigning reward. A verified historical match with closure earns +1, a write on a historical maintenance target earns −1, and the remaining cases earn zero. Training batch size is four and GRPO samples four candidate actions per state. Clinical appropriateness and counterfactual outcomes require separate evidence. Evaluation fields, sample sizes and uncertainty are available in the paper tables. This distribution contains neither the protected training corpus nor trained model weights.

## Citation, terms and verification

Use the preprint's author list and identifier once assigned. The repository workflow runs the fictional ordering, MCP and browser checks on Python 3.12. Check file integrity with the manifest before replay. Use the hardware/runtime details in the paper for comparisons. No public clinical leaderboard is implied by the fixture scores.

From the repository root, run `python paper/render_tables.py` and then `cd paper && latexmk -pdf main.tex` to build the preprint. Set the author list in `paper/authors.tex` before attribution or submission. Use the upstream licenses for MIMIC, eICU, OpenI, CheXpert, AbdomenAtlas and model weights.
