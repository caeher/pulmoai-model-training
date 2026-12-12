# CXR planning issues

These twenty planning items are published as GitHub issues and preserved here
in English. See the [CPU workflow](../CXR.md) and [research plan](../PLAN.md).

| ID | Title | Status |
| --- | --- | --- |
| [#1](https://github.com/caeher/pulmoai-model-training/issues/1) | [Repository scaffolding and quality](001-repo-scaffolding.md) | Historical infrastructure implemented; extended by the CT MVP. |
| [#2](https://github.com/caeher/pulmoai-model-training/issues/2) | [Windows and PyTorch CUDA environment](002-windows-cuda-environment.md) | Historical diagnostic recorded; CT CUDA training remains unverified. |
| [#3](https://github.com/caeher/pulmoai-model-training/issues/3) | [Configuration and experiment tracking](003-tracking-configs.md) | Original infrastructure implemented; separate CT schema and pipeline integrated. |
| [#4](https://github.com/caeher/pulmoai-model-training/issues/4) | [Data access, licenses and provenance](004-data-access-licenses.md) | Local provenance contract implemented. Release-specific permissions and weight provenance require review. |
| [#5](https://github.com/caeher/pulmoai-model-training/issues/5) | [Explicit dataset acquisition adapters](005-dataset-acquisition.md) | Selected, checksummed HTTPS acquisition implemented. Provider plans require approved access and real verification. |
| [#6](https://github.com/caeher/pulmoai-model-training/issues/6) | [CXR taxonomy, availability masks and uncertainty](006-label-harmonization.md) | Versioned harmonization and masked BCE implemented and tested. |
| [#7](https://github.com/caeher/pulmoai-model-training/issues/7) | [Patient splits and leakage audit](007-patient-splits.md) | Split and duplicate audits implemented. Cross-source patient identities, NIH/RSNA linkage and pretraining audits need real inventories. |
| [#8](https://github.com/caeher/pulmoai-model-training/issues/8) | [CXR preprocessing, augmentation and caches](008-pipeline-cache-loaders.md) | Readers, preprocessing, caches and profiling implemented. Real-image QA and profiling require authorized data. |
| [#9](https://github.com/caeher/pulmoai-model-training/issues/9) | [DenseNet-121 ImageNet CXR baseline](009-baseline-densenet.md) | CPU model construction and loss tested. The baseline training run is pending. |
| [#10](https://github.com/caeher/pulmoai-model-training/issues/10) | [TorchXRayVision fine-tuning](010-torchxrayvision-finetune.md) | Single-channel layout supported. Native pretrained checkpoint compatibility and fine-tuning remain pending. |
| [#11](https://github.com/caeher/pulmoai-model-training/issues/11) | [ConvNeXt, EfficientNet and optional embeddings](011-model-comparators.md) | CPU model construction tested. Training comparisons remain pending. |
| [#12](https://github.com/caeher/pulmoai-model-training/issues/12) | [CXR evaluation and statistical uncertainty](012-cxr-evaluation-metrics.md) | Masked metrics, reliability plots, patient bootstrap and separate seed summaries implemented. |
| [#13](https://github.com/caeher/pulmoai-model-training/issues/13) | [Independent external validation and separate RSNA benchmark](013-external-validation.md) | CXR and CT support locked cohort evaluation. Cohort review and external results remain pending. |
| [#14](https://github.com/caeher/pulmoai-model-training/issues/14) | [Calibration, thresholds and optional ensembles](014-calibration-ensemble.md) | Calibration, thresholds and sequential ensembles implemented. Real comparisons and externally attained performance remain pending. |
| [#15](https://github.com/caeher/pulmoai-model-training/issues/15) | [Grad-CAM and explanation failure controls](015-gradcam-explainability.md) | Grad-CAM with randomization, occlusion and optional reference boxes implemented. Real localization experiments remain pending. |
| [#16](https://github.com/caeher/pulmoai-model-training/issues/16) | [Subgroup performance and underdiagnosis](016-subgroup-fairness.md) | Subgroup reports and support checks implemented. Results require real cohorts and checkpoints. |
| [#17](https://github.com/caeher/pulmoai-model-training/issues/17) | [Uncertainty, OOD detection and abstention](017-uncertainty-ood.md) | OOD scoring and abstention implemented and tested with synthetic data. The real benchmark and results remain pending. |
| [#18](https://github.com/caeher/pulmoai-model-training/issues/18) | [Research inference CLI and optional local Gradio demo](018-cli-demo-gradio.md) | CXR CLI and Gradio use the same hash-verified CPU predictor. |
| [#19](https://github.com/caeher/pulmoai-model-training/issues/19) | [Model cards, dataset sheets and reporting matrix](019-model-card-datasheets.md) | Evidence-linked reporting implemented. Real cards require trained runs. |
| [#20](https://github.com/caeher/pulmoai-model-training/issues/20) | [Future clinical validation protocol](020-clinical-validation-plan.md) | Draft study outline ready for clinical review and approvals. |
