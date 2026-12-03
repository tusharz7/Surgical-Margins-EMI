# 🩺 🧬 Prediction of Surgical Margins Project
### Aim: 
The goal of this project was to build a classifier that is able to predict surgical margin status (positive versus negative) with gene expression data as input, across breast invasive carcinoma (BRCA), head and neck squamous cell carcinoma (HNSC), and sarcoma (SARC) samples from the Cancer Genome Atlas (TCGA). 
### Collaborators: 
Diego Vicente (Naval Health Research Center, Uniformed Services University of the Health Sciences), Wilson Lee (USC Mann School of Pharmacy and Pharmaceutical Sciences), Mario Alba (Cedars-Sinai Medical Center, Uniformed Services University of the Health Sciences), Kenneth Mitchell, Vaidhyanathan Mahaganapathy, Jerry Lee, Erika Li 

### Analysis Overview: 
-	Initial data cleaning and exploration 
-	Differentially expression analysis, pathway analysis
-	Machine learning model training
  
### Overall Results:
-	Differential expression analysis comparing positive and negative surgical margins revealed significant transcriptomic alterations in pathways associated with immune regulation, immune evasion, inflammation, and tumor microenvironment remodeling
-	Eleven genes showed significant differential expression between positive and negative margin samples consistently across all three cancer types (BRCA, HNSC, and SARC), although the direction of expression change (up- or down-regulated) differed for some genes between cancer types. The 11 genes were MYH7, AGBL1, PAGE2, KCNH5, LINC02864, IGHV1-3, IGHV4-4, CD177, IGHV5-10-1, PPP1R1A, and SLC30A8. 
-	Machine learning models consistently overpredicted negative margins and struggled to predict positive margins, primarily due to sample imbalance encountered in data

### Data Sources: 
-	All TCGA RNA-sequencing count data was queried through UCSC Xena
-	Gene annotations were accessed from GENCODE v36 GTF file

### Tools
-	easydars: https://github.com/eitm-org/easydars
-	R (4.5.1) Packages: DESeq2 (1.48.2), EnhancedVolcano (1.26.0), dplyr (1.1.4), pheatmap (1.0.13), janitor (2.2.1), tidyverse (2.0.0), purrr (1.1.0), fgsesa (1.34.2), readr (2.1.5), knitr (1.50), GSVA (2.2.1), survminer (0.5.1), survival (3.8-3) 
-	Python (3.9.6) Packages: torch (2.7.1), scikit-learn (1.7.0), numpy (2.2.5), pandas (2.3.0)
-	Custom scripts: https://github.com/eitm-org/surgical-margins 

### Repository contents
This repository contains source code, project documentation, and selected
non-patient reference inputs. Patient-level datasets, results, generated
reports, and model files are not included. In particular,
`gencode.v36.annotation.gff3` is excluded because it exceeds GitHub's file
size limit. Analysis scripts require additional input data to be supplied
separately.

The Hallmark and Reactome gene sets in `data/` are unmodified MSigDB v2024.1.Hs
files. MSigDB copyright (c) 2004-2025 Broad Institute, Inc., Massachusetts
Institute of Technology, and Regents of the University of California; licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the
[MSigDB license terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp)
and [Reactome](https://reactome.org/).

### Processing Steps
-	Load gene annotations from GENCODE v36 GTF file
-	Import RNA-seq count data from UCSC Xena for three cancer types (BRCA, HNSC, SARC)
-	Convert from log2 normalized to raw counts for DESeq2 input: round((2^x) - 1)
-	Load clinical data for each cancer type
-	Apply sample filters:
      - Remove samples present in clinical annotation files (flagged samples)
      - Keep only primary tumor samples (01A designation)
      - Select samples with "positive" or "negative" margin status only
      - Exclude samples by patient UUID matching
      - Format sample IDs by standardizing patient barcodes and adding "_01a" suffix for primary tumors

### Data Exploration: 
Margin Status count by Tissue Source Site

<img width="468" height="185" alt="image" src="https://github.com/user-attachments/assets/46d135cd-a963-4728-ace4-33ef619223f0" />

Sources of Positive Margins Cases

 <img width="256" height="205" alt="image" src="https://github.com/user-attachments/assets/72a69da1-15ea-4591-b2aa-eb5071311110" />

UMAP of Margin Status for All 3 Cancer Type Samples

 <img width="258" height="227" alt="image" src="https://github.com/user-attachments/assets/58275553-1ada-44ae-a2d0-a82daf31888b" />

UMAP of Cancer Type for All 3 Cancer Type Samples

 <img width="258" height="227" alt="image" src="https://github.com/user-attachments/assets/bcbbe599-2342-4cfb-aed9-e6fdebdc536d" />

Kaplan-Meier Plots

<img width="468" height="289" alt="image" src="https://github.com/user-attachments/assets/d79c9544-6345-49bd-8c08-43728de085dc" />
<img width="468" height="289" alt="image" src="https://github.com/user-attachments/assets/8811046f-2268-4b56-bd94-d6582b055cb9" />
<img width="468" height="289" alt="image" src="https://github.com/user-attachments/assets/7e6d65ce-2e6f-4cb0-b397-9e1e582562ed" />

### Differential Expression Analysis: 
-	Differential expression analysis using the DESeq2 package were performed for each of the three cancer types, comparing expression between positive and negative margin samples. PCA plots and volcano plots were created.
-	Pathway enrichment analysis using the FGSEA package were performed. Rankings were defined using the signed p-value method. Hallmark and Reactome gene sets were used. 

### Machine Learning Model: 
Several different classifiers were trained for this project, which are listed below. All include the use of synthetic minority oversampling technique (SMOTE), unless noted otherwise.  The bolded classifiers were highlighted in the 10/3/2025 poster presentation at Claremont McKenna College.
Logistic Regression (with L1 regularization), Random Forest Classifier, Gradient Boosting, XGBoost, MLP Classifier, and Neural Networks were trained on either all transcripts (~60,000), shared DE transcripts (11), or DE transcripts in at least 1/3 cancer types (~4,000), across all three cancer types. In addition, these models were also trained on all transcripts or DE transcripts for each cancer type individually. In addition, classifiers were trained on raw count data, transcripts per million (TPM) normalized data, and DESeq2 normalized data. Models were also trained with additional pathway enrichment scores calculated through single-sample gene set enrichment analysis (ssGSEA). 

•	Neural Network with shared differentially expressed transcripts (11) as features, all 3 cancer types

<img width="292" height="224" alt="image" src="https://github.com/user-attachments/assets/73d7f8a0-c488-4382-ab5b-38bfef864afe" />

•	Neural Network with all differentially expressed transcripts (~4,000) as features, all 3 cancer types

<img width="286" height="222" alt="image" src="https://github.com/user-attachments/assets/dec3512d-5862-4b4f-8e8f-bd1b9f1de6e3" />
<img width="279" height="220" alt="image" src="https://github.com/user-attachments/assets/3691c900-5f1f-4b55-a4f7-6cebf8538079" />

•	Neural Network with all differentially expressed transcripts (~4,000) and pathway enrichment scores (~400) as features, all 3 cancer types

<img width="287" height="215" alt="image" src="https://github.com/user-attachments/assets/8d8d9fd2-519c-41f0-9ce8-e70038070080" />
