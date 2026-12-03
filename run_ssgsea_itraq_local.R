# Run from the repository root after exporting the mapped protein matrix.
library(GSVA)
library(BiocParallel)

input_path <- "data/ssgsea/sample_protein_wide_itraq.RDS"
if (!file.exists(input_path)) {
  stop("Missing ", input_path, ". Export the mapped matrix from proteomics_analysis.Rmd.")
}
sample_protein_wide <- readRDS(input_path)
if (!"col_name" %in% names(sample_protein_wide) ||
    anyNA(sample_protein_wide$col_name) ||
    anyDuplicated(sample_protein_wide$col_name) ||
    anyDuplicated(names(sample_protein_wide))) {
  stop("Input must have unique columns and non-missing, unique col_name sample IDs.")
}

values <- sample_protein_wide[
  , setdiff(names(sample_protein_wide), "col_name"), drop = FALSE
]
if (!nrow(values) || !ncol(values) ||
    !all(vapply(values, is.numeric, logical(1)))) {
  stop("Input must contain samples and numeric protein measurement columns.")
}
protein_matrix <- t(as.matrix(values))
colnames(protein_matrix) <- sample_protein_wide$col_name
rownames(protein_matrix) <- toupper(rownames(protein_matrix))
if (anyNA(rownames(protein_matrix)) ||
    any(rownames(protein_matrix) == "") ||
    anyDuplicated(rownames(protein_matrix))) {
  stop("Protein symbols must be unique and non-missing after uppercasing.")
}

# Impute each protein across samples, matching the original local workflow.
for (i in seq_len(nrow(protein_matrix))) {
  finite <- is.finite(protein_matrix[i, ])
  if (!any(finite)) {
    stop("No finite measurements for protein ", rownames(protein_matrix)[i])
  }
  protein_matrix[i, !finite] <- median(protein_matrix[i, finite])
}

read_filtered_gmt <- function(path) {
  if (!file.exists(path)) stop("Missing gene-set file: ", path)
  records <- strsplit(readLines(path, warn = FALSE), "\t", fixed = TRUE)
  if (!length(records) || any(lengths(records) < 3L)) {
    stop("Empty or malformed GMT file: ", path)
  }
  pathway_names <- vapply(records, `[[`, character(1), 1L)
  if (any(pathway_names == "") || anyDuplicated(pathway_names)) {
    stop("Empty or duplicate pathway names in ", path)
  }
  pathways <- lapply(records, function(record) {
    intersect(toupper(record[-c(1L, 2L)]), rownames(protein_matrix))
  })
  names(pathways) <- pathway_names
  pathways <- pathways[lengths(pathways) > 5L]
  if (!length(pathways)) {
    stop("No pathways have more than five measured genes in ", path)
  }
  pathways
}

gmt_files <- c(
  hallmark = "data/h.all.v2024.1.Hs.symbols.gmt",
  reactome = "data/c2.cp.reactome.v2024.1.Hs.symbols.gmt"
)
output_dir <- "results/ssgsea"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

for (collection in names(gmt_files)) {
  pathways <- read_filtered_gmt(gmt_files[[collection]])
  params <- ssgseaParam(
    expr = protein_matrix,
    geneSets = pathways,
    normalize = TRUE
  )
  scores <- gsva(params, BPPARAM = SerialParam())
  if (!setequal(colnames(scores), sample_protein_wide$col_name) ||
      any(!is.finite(scores))) {
    stop("Invalid ssGSEA output for ", collection)
  }
  output <- data.frame(
    pathway = rownames(scores),
    scores,
    check.names = FALSE,
    row.names = NULL
  )
  output_path <- file.path(
    output_dir, paste0("ssgsea_", collection, "_itraq_scores.csv")
  )
  write.csv(output, output_path, row.names = FALSE)
  cat("Wrote", output_path, "with", nrow(scores), "pathways and",
      ncol(scores), "samples.\n")
}
