# CXR taxonomy, availability masks and uncertainty

**Historical milestone:** M1

**Status:** Implemented and tested on CPU.

## Description

The [current CXR workflow](../CXR.md) defines nine findings with versioned source
mapping, four label states and a masked loss. The legacy example config has eight findings.

## Tasks

- Version label definitions and source mappings.
- Preserve positive, negative, uncertain and missing states.
- Implement U-Ones/U-Zeros/U-Ignore for explicit uncertainty only.
- Define Nodule OR Mass logic and initially mask broader CheXpert Lung Lesion.
- Document No Finding contradictions and masked BCE support.

## Acceptance criteria

Unknown labels must not act as negatives. Test truth tables and samples without eligible labels.

## Dependencies

004. See the [index](README.md) for linked items.
