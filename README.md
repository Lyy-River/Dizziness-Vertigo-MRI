# Structural MRI and clinical data

[OpenNeuro ds009074, version 1.0.0](https://doi.org/10.18112/openneuro.ds009074.v1.0.0)

Python 3.11 or 3.12. Run from the repository root.

## Synthetic example

~~~shell
python scripts/demo.py --out ../example_run
~~~

The example generates input tables, JSON sidecars and small numerical volumes. It runs steps 01 to 07 and calculates completeness. Two of four records meet the timing criteria. The example laboratory test has one missing value among the two retained records.

## Dataset checks

~~~shell
python scripts/05_validate_60d.py --bids-root ../dataset --published-counts
python scripts/completeness.py --input ../dataset/phenotype --output ../results/completeness.tsv
python scripts/06_privacy_qc.py --bids-root ../dataset --output-report ../results/screen.tsv
python scripts/07_manifest.py --bids-root ../dataset --output-dir ../results/manifest
~~~

Use a single-session export and new output paths. Completeness uses only clinical.tsv, blood.tsv, biochemical.tsv and ecg.tsv. The participant_id column links rows and is excluded from counts. The standalone script also accepts phenotype.zip or the dataset root. An unavailable code does not imply an unavailable clinical finding. Blank fields, n/a and NaN count as missing. Each percentage uses the number of participants as its denominator.

## Workflow

| Steps | Function |
| --- | --- |
| 01, 02 | Check existing study and episode mappings against clinical records and grouped MRI sidecars. |
| 03, 04 | Filter the prepared imaging and phenotype files and verify the retained participant set. |
| 05 | Check MRI timing during hospitalization or up to 60 days before admission. |
| 06, 07 | Screen metadata and NIfTI headers and calculate SHA-256 checksums. |
| 08, 09 | Run joint MRI ReFace and evaluate geometry and voxel changes. |

The workflow starts with matched records and prepared phenotype tables. The laboratory example illustrates nearest-time selection and unresolved ties. Run each script with `--help` for arguments.

## Imaging

~~~shell
python -m pip install -r requirements-imaging.txt
python scripts/08_reface.py --source-bids-root ../original --output-bids-root ../refaced --audit-dir ../restricted/audit --runner ../tools/run_mri_reface.sh
python scripts/09_reface_qc.py --source-bids-root ../original --refaced-bids-root ../refaced --qc-dir ../restricted/qc
~~~

Step 08 requires Linux, MRI ReFace 0.3.5, MATLAB Runtime R2022a with MCRROOT set, ANTs and NiftyReg. Audit and QC directories contain sensitive outputs and remain separate from the dataset. Step 09 accepts optional native-space brain masks and records visual review status.
