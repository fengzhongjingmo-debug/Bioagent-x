# Biomedical Know-How Skills

This work prepared 57 biomedical skill records for Biomni know-how loading.
The public source release includes 50 full know-how documents and 7 withheld
placeholder records. The withheld records are retained for auditability because
their source documents contained upstream proprietary/confidential distribution
restrictions.

Source package used during this work:

```text
<biomedical-skill-source-package>
```

Installed location:

```text
$BIOAGENTX_ROOT/biomni/know_how/openclaw_*.md
```

Biomni loads know-how documents from `biomni/know_how/*.md` through
`KnowHowLoader`. To enable a skill, keep the corresponding markdown file in
that directory. To disable it, move the file out of that directory.

Implementation note: the installed files currently keep the `openclaw_` prefix
for traceability to the original port and manifests. Public-facing project
documentation refers to them as biomedical skills.

## Skill Files

- `openclaw_bio_causal_genomics_colocalization_analysis.md`
- `openclaw_bio_causal_genomics_fine_mapping.md`
- `openclaw_bio_causal_genomics_mendelian_randomization.md`
- `openclaw_bio_cfdna_preprocessing.md`
- `openclaw_bio_clinical_databases_somatic_signatures.md`
- `openclaw_bio_copy_number_cnvkit_analysis.md`
- `openclaw_bio_crispr_screens_crispresso_editing.md`
- `openclaw_bio_crispr_screens_mageck_analysis.md`
- `openclaw_bio_crispr_screens_screen_qc.md`
- `openclaw_bio_differential_splicing.md`
- `openclaw_bio_epitranscriptomics_m6a_peak_calling.md`
- `openclaw_bio_epitranscriptomics_m6anet_analysis.md`
- `openclaw_bio_flow_cytometry_clustering_phenotyping.md`
- `openclaw_bio_flow_cytometry_fcs_handling.md`
- `openclaw_bio_genome_assembly_assembly_qc.md`
- `openclaw_bio_genome_assembly_hifi_assembly.md`
- `openclaw_bio_genome_engineering_base_editing_design.md`
- `openclaw_bio_genome_engineering_grna_design.md`
- `openclaw_bio_genome_engineering_off_target_prediction.md`
- `openclaw_bio_genome_engineering_prime_editing_design.md`
- `openclaw_bio_hi_c_analysis_compartment_analysis.md`
- `openclaw_bio_hi_c_analysis_tad_detection.md`
- `openclaw_bio_imaging_mass_cytometry_cell_segmentation.md`
- `openclaw_bio_imaging_mass_cytometry_data_preprocessing.md`
- `openclaw_bio_immunoinformatics_epitope_prediction.md`
- `openclaw_bio_immunoinformatics_mhc_binding_prediction.md`
- `openclaw_bio_immunoinformatics_neoantigen_prediction.md`
- `openclaw_bio_isoform_switching.md`
- `openclaw_bio_long_read_sequencing_clair3_variants.md`
- `openclaw_bio_long_read_sequencing_nanopore_methylation.md`
- `openclaw_bio_longread_alignment.md`
- `openclaw_bio_longread_qc.md`
- `openclaw_bio_longread_structural_variants.md`
- `openclaw_bio_machine_learning_model_validation.md`
- `openclaw_bio_machine_learning_survival_analysis.md`
- `openclaw_bio_metabolomics_metabolite_annotation.md`
- `openclaw_bio_metabolomics_normalization_qc.md`
- `openclaw_bio_metabolomics_xcms_preprocessing.md`
- `openclaw_bio_metagenomics_amr_detection.md`
- `openclaw_bio_metagenomics_kraken.md`
- `openclaw_bio_microbiome_differential_abundance.md`
- `openclaw_bio_microbiome_qiime2_workflow.md`
- `openclaw_bio_multi_omics_mofa_integration.md`
- `openclaw_bio_population_genetics_population_structure.md`
- `openclaw_bio_proteomics_dia_analysis.md`
- `openclaw_bio_proteomics_ptm_analysis.md`
- `openclaw_bio_single_cell_cell_communication.md`
- `openclaw_bio_single_cell_multimodal_integration.md`
- `openclaw_bio_single_cell_perturb_seq.md`
- `openclaw_bio_single_cell_scatac_analysis.md`
- `openclaw_bio_single_cell_trajectory_inference.md`
- `openclaw_bio_spatial_transcriptomics_spatial_communication.md`
- `openclaw_bio_spatial_transcriptomics_spatial_deconvolution.md`
- `openclaw_bio_spatial_transcriptomics_spatial_domains.md`
- `openclaw_bio_spatial_transcriptomics_spatial_preprocessing.md`
- `openclaw_bio_tcr_bcr_analysis_mixcr_analysis.md`
- `openclaw_bio_tcr_bcr_analysis_scirpy_analysis.md`

## Withheld Placeholder Records

These files are included only as public-release placeholders and intentionally
do not contain workflow guidance:

- `openclaw_bio_epitranscriptomics_m6a_peak_calling.md`
- `openclaw_bio_epitranscriptomics_m6anet_analysis.md`
- `openclaw_bio_genome_assembly_assembly_qc.md`
- `openclaw_bio_genome_assembly_hifi_assembly.md`
- `openclaw_bio_machine_learning_model_validation.md`
- `openclaw_bio_machine_learning_survival_analysis.md`
- `openclaw_bio_population_genetics_population_structure.md`

## Category Summary

- Causal genomics and population genetics
- cfDNA, CNV, long-read sequencing, genome assembly, and genome engineering
- CRISPR screens and editing analysis
- Single-cell, spatial transcriptomics, and multimodal omics
- Proteomics, metabolomics, metagenomics, and microbiome workflows
- Immunoinformatics, TCR/BCR analysis, and clinical database workflows
- Imaging mass cytometry, flow cytometry, and machine learning validation
