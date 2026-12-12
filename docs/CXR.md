# CXR research workflow on CPU

PulmoAI provides local data preparation, inference and evaluation for adult AP/PA
chest radiographs. Use the separate CT commands for pulmonary nodule detection in
volumes. Model scores, abstentions and attribution maps are research outputs.

Install the base workflow with `python -m pip install -e ".[cxr]"`. PyTorch and
torchvision are needed for native model construction, export and Grad-CAM. Install
CPU wheels first if the computer has no NVIDIA card. The Gradio interface is
optional.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[cxr,cxr-models,cxr-demo,cxr-test,dev]"
pulmoai cxr --help
```

## Acquisition, labels and patient splits

Review access and compatibility with the providers for the specific release.
Keep each acquisition plan, local manifest and patient identity mapping private.
The source catalog in [PLAN.md](PLAN.md) contains the provider links and the
original cohort candidates. Each local source JSON contains `source`, `release`,
`license`, `citation`, `access_date`, `source_url`, `access_basis`,
`mapping_version` and `mapping`. Record the actual rights and access basis for
the local files. Keep signed URLs out of source provenance shared with others.

For selected provider-authorized direct HTTPS URLs, `cxr acquire` reads a local
JSON plan with `dataset`, `release`, `terms_url`, `access_basis`, `review_date`,
`authorized: true`, and `files`, a dictionary keyed by a locally chosen asset
name. Each entry has `url`, relative `path`, expected `size` in bytes and
`sha256`. The dry run lists sizes and resumable bytes without making network
requests. Add `--download` and set `PULMOAI_ALLOW_NETWORK=1` when authorized to
download the selected assets. A partial transfer is resumed when the server
accepts the exact remaining range. The loader verifies size and SHA-256 before
publishing the result. Complete any provider authentication or agreements using
the provider's own workflow. Assets acquired manually use the same local index.

```powershell
pulmoai cxr acquire --plan data/cxr/acquisition.json --select reviewed-metadata --output data/cxr/raw
pulmoai cxr prepare --index data/cxr/index.csv --source data/cxr/source.json --images data/cxr/raw --output data/cxr/manifest.json
pulmoai cxr cache --manifest data/cxr/manifest.json --images data/cxr/raw --normalization imagenet --size 224 --output data/cxr/cache
pulmoai cxr profile --manifest data/cxr/manifest.json --images data/cxr/raw --output data/cxr/profile.json
```

The index CSV needs `image_id,patient_id,study_id,image,view,age` and the source
label columns referenced by the mapping. Optional columns are `sex,split`.
Use pseudonymous patient/study IDs and image paths relative to the declared root.
Age in years and a confirmed AP/PA view determine eligibility. The mapping
associates each supported target with one audited source column. For example,
`{"Effusion":["Pleural Effusion"],"Nodule_Mass":["Nodule","Mass"]}` represents
a cohort with compatible source definitions. Use an ordered pair of compatible
labels for the composite. Omit broader labels such as CheXpert Lung Lesion from
the composite. Label values are `1` positive, `0` negative, `-1` explicitly
uncertain and blank for missing. Mapped original values and harmonized values
are retained. Missing labels stay masked in every uncertainty policy and test
metrics use known positives and negatives. No Finding must be explicit. A
positive No Finding alongside a mapped positive finding is rejected.

Supply reviewed official splits consistently using `train,validation,calibration,test`.
Leave the entire split column blank to generate seeded patient partitions with
the proposed 70/10/10/10 target. The manifest records split support and rejects
known cross-split patient/study and decoded-pixel overlap. Perceptual hash matches
are candidates for review. Cross-source identities and pretraining overlap require
separate evidence. The current DICOM reader supports single-frame monochrome CR/DX,
applies modality/VOI transforms and checks view metadata when present. Review
real image orientation and preprocessing compatibility for each source. Aspect
ratio is preserved through padding. The cache keys bind the image hash and
preprocessing version, size, view and normalization. The reported profile measures
file volume, decoded/tensor memory and elapsed time for each resolution and
thread count. End-to-end training memory is measured separately.

## Model bundles and a frozen scoring policy

Prepare a local bundle JSON with `schema_version: 1`, `preprocessing_version: 1`,
ordered `classes`, and one or more ordered `members`. Each member has an
ONNX `path` relative to the bundle directory, `sha256`, and `preprocessing`
(e.g. `{"size":224,"normalization":"imagenet"}`). Class order is
Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Pneumonia,
Pneumothorax, Nodule_Mass, No_Finding. Each ONNX model accepts one float32 NCHW
input and returns `logits` of shape `[1,9]` and optionally an `embedding`
of shape `[1,D]`. Models are evaluated sequentially and their logits averaged.
Record a compatible model's weight license, pretraining sources, input profile
and export provenance before evaluation. For a validation comparison, run a
single-model bundle and a multi-model bundle separately using the same evaluation
inventory and select `--split validation` in score and evaluate. Freeze membership
before test. Native local state dicts from this repository can be exported with
`cxr export --architecture efficientnet_b0 --weights PATH --sha256 DIGEST
--output MODEL.onnx`. This emits an ONNX model and its companion bundle JSON.

```powershell
pulmoai cxr score --bundle weights/cxr/bundle.json --manifest data/cxr/manifest.json --images data/cxr/raw --split calibration --output runs/cxr/calibration.json
pulmoai cxr calibrate --manifest data/cxr/manifest.json --scores runs/cxr/calibration.json --specificity 0.9 --output runs/cxr/policy.json
pulmoai cxr score --bundle weights/cxr/bundle.json --manifest data/cxr/manifest.json --images data/cxr/raw --split test --output runs/cxr/test.json
pulmoai cxr evaluate --manifest data/cxr/manifest.json --scores runs/cxr/test.json --policy runs/cxr/policy.json --bootstrap 200 --reliability-plot runs/cxr/reliability.png --output runs/cxr/evaluation.json
pulmoai cxr infer --bundle weights/cxr/bundle.json --policy runs/cxr/policy.json --image data/cxr/raw/example.png --view PA --output runs/cxr/prediction.json
pulmoai cxr demo --bundle weights/cxr/bundle.json --policy runs/cxr/policy.json
```

Calibration fits one positive temperature on the calibration split and freezes
class thresholds for the specified specificity goal. Unestimable thresholds are
recorded as null. For abstention, select `--ood disagreement` (at least two
members) or `--ood embedding` (provide `--train-scores` for training embeddings).
Both require `--ood-benchmark` with `calibration_predictions_sha256`,
`definition` and a boolean `out_of_distribution` mapping for every calibration
image ID. Each method reports attained in-distribution coverage and out-of-
distribution rejection on the development benchmark. Evaluate independent
holdout scores with the locked policy. Reports retain all rows in the global
denominator, and give accepted/rejected metrics, risk/coverage and predefined
subgroups with support and patient bootstrap intervals. Use `cxr seed-summary`
with a JSON list of `{"training_seed": 123, "report": "evaluation.json"}` records
for distinct runs on the same cohort and split. Its sample standard deviations
describe variation across training seeds. The Gradio demo calls
the same predictor as the CLI and runs on loopback with temporary upload cleanup.

For external evaluation, score the external manifest's test split, then supply
`--development` (the frozen development manifest) and `--external-evidence`
(the private cohort audit). The audit fields are `kind` (`independent_external`
or `rsna_same_source`), both manifest hashes (`development_sha256`,
`evaluation_sha256`), ordered `member_sha256`, `authorized`,
`label_compatibility_reference`, `patient_mapping_reference`,
`pretraining_reference`, `pretraining_overlap` (`none_found`),
`near_duplicates_reviewed` and `canonical_patients` (a mapping from source-
qualified patient IDs to reviewed common identifiers). The RSNA benchmark requires
the official NIH linkage and an evaluation subset disjoint from the development
and pretraining patients. If test data influenced changes, select a fresh cohort.

## Attribution and evidence

`cxr explain` accepts model architecture, local native state-dict path and expected
SHA-256, image/view, finding name and preprocessing profile used by the model.
It emits a heatmap in the oriented image coordinates and JSON with an occlusion
check and a randomized-weight comparison. Optional `--boxes` points to a JSON
list of oriented-image reference boxes in integer `[x1,y1,x2,y2]` coordinates,
with exclusive end coordinates. The localization control reports overlap with the
union of those boxes. Use boxes whose annotation definition matches the class.

`cxr record` creates linked research documentation from local `--metadata` and
optional `--manifest`, `--policy` and repeated `--evaluation` reports. The
metadata JSON has `intended_use`, `population`, `exclusions`, `limitations` and
`responsible_team`. Optional `training_provenance` can record the run IDs, weight
licenses, pretraining cohorts, environment, seeds, duration and peak memory.
Its `member_sha256` must match the bundle used by the policy. The optional
`reporting_matrix` maps CLAIM, TRIPOD+AI or STARD items to specific evidence or
an applicability rationale. Link actual runs and retain their artifact hashes.

A future clinical protocol requires a defined intended use, population, sites,
endpoints, adjudicated references, blinded analysis, sample size rationale,
consent/privacy review, monitoring and appropriate approvals. See the
[clinical validation planning issue](issues/020-clinical-validation-plan.md).
