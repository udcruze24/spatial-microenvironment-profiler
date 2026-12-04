#!/usr/bin/env Rscript
# Standalone Background R Subprocess Worker for spacexr (RCTD + CSIDE)
# Decoupled from Python memory via temporary Parquet/Matrix Market IPC files.

suppressPackageStartupMessages({
  library(optparse)
  library(jsonlite)
  library(Matrix)
  library(arrow)
})

option_list <- list(
  make_option(c("-w", "--workdir"), type = "character", default = NULL,
              help = "Path to temporary IPC directory containing mtx and parquet inputs",
              metavar = "character")
)

opt_parser <- OptionParser(option_list = option_list)
opt <- parse_args(opt_parser)

if (is.null(opt$workdir)) {
  print_help(opt_parser)
  stop("Error: --workdir must be specified.", call. = FALSE)
}

workdir <- normalizePath(opt$workdir, mustWork = TRUE)
message(sprintf("[R-Worker] Initializing spacexr RCTD+CSIDE worker in: %s", workdir))

param_file <- file.path(workdir, "params.json")
if (!file.exists(param_file)) {
  stop(sprintf("Parameters file not found at %s", param_file), call. = FALSE)
}
params <- jsonlite::fromJSON(param_file)

if (!requireNamespace("spacexr", quietly = TRUE)) {
  stop("Bioconductor / GitHub package 'spacexr' is not installed in the R environment.", call. = FALSE)
}
library(spacexr)

spatial_counts_file <- file.path(workdir, "spatial_counts.mtx")
spatial_coords_file <- file.path(workdir, "spatial_coords.parquet")
spatial_genes_file  <- file.path(workdir, "spatial_genes.parquet")

if (!file.exists(spatial_counts_file) || !file.exists(spatial_coords_file)) {
  stop("Missing required spatial input files (spatial_counts.mtx, spatial_coords.parquet).", call. = FALSE)
}

spatial_counts <- Matrix::readMM(spatial_counts_file)
coords_df <- arrow::read_parquet(spatial_coords_file)
spatial_genes <- arrow::read_parquet(spatial_genes_file)$gene

rownames(spatial_counts) <- spatial_genes
colnames(spatial_counts) <- rownames(coords_df)

coords_mat <- as.matrix(coords_df[, c("x", "y")])
rownames(coords_mat) <- rownames(coords_df)
colnames(coords_mat) <- c("x", "y")

puck <- SpatialRNA(
  coords = coords_mat,
  counts = spatial_counts,
  nUMI = colSums(spatial_counts)
)

ref_counts_file <- file.path(workdir, "ref_counts.mtx")
ref_meta_file   <- file.path(workdir, "ref_meta.parquet")
ref_genes_file  <- file.path(workdir, "ref_genes.parquet")

if (!file.exists(ref_counts_file) || !file.exists(ref_meta_file)) {
  stop("Missing required reference input files (ref_counts.mtx, ref_meta.parquet).", call. = FALSE)
}

ref_counts <- Matrix::readMM(ref_counts_file)
ref_meta   <- arrow::read_parquet(ref_meta_file)
ref_genes  <- arrow::read_parquet(ref_genes_file)$gene

cell_type_col <- ifelse(!is.null(params$cell_type_col), params$cell_type_col, "cell_type")
cell_types <- as.factor(ref_meta[[cell_type_col]])
names(cell_types) <- rownames(ref_meta)

rownames(ref_counts) <- ref_genes
colnames(ref_counts) <- rownames(ref_meta)

reference <- Reference(
  counts = ref_counts,
  cell_types = cell_types,
  nUMI = colSums(ref_counts)
)

message(sprintf("[R-Worker] Running RCTD in doublet_mode='%s' with max_cores=%d...",
                params$doublet_mode, params$max_cores))

myRCTD <- create.RCTD(
  spatialRNA = puck,
  reference = reference,
  max_cores = as.integer(params$max_cores),
  CELL_MIN_INSTANCE = as.integer(params$CELL_MIN_INSTANCE),
  UMI_min = as.integer(params$UMI_min)
)

myRCTD <- run.RCTD(myRCTD, doublet_mode = params$doublet_mode)

weights <- as.matrix(myRCTD@results$weights)
norm_weights <- normalize_weights(weights)
norm_weights_df <- as.data.frame(norm_weights)

out_weights_file <- file.path(workdir, "rctd_weights.parquet")
arrow::write_parquet(norm_weights_df, out_weights_file)
message(sprintf("[R-Worker] Wrote deconvolved weights (%d spots x %d cell types) to %s",
                nrow(norm_weights_df), ncol(norm_weights_df), out_weights_file))

# Export spot assignment classification metadata when generated (doublet/multi mode)
if (!is.null(myRCTD@results$results_df)) {
  spot_df <- as.data.frame(myRCTD@results$results_df)
  spot_df$barcode <- rownames(spot_df)
  arrow::write_parquet(spot_df, file.path(workdir, "rctd_spot_classes.parquet"))
}

# Optional CSIDE Cell-Type-Specific Spatial Differential Expression
cside_status <- "SKIPPED"
cside_genes_found <- 0L
run_cside <- isTRUE(params$run_cside)

if (run_cside) {
  cside_thresh <- ifelse(!is.null(params$cside_cell_type_threshold), as.numeric(params$cside_cell_type_threshold), 0.20)
  cside_fdr    <- ifelse(!is.null(params$cside_fdr), as.numeric(params$cside_fdr), 0.05)
  regions_file <- file.path(workdir, "spatial_regions.parquet")

  tryCatch({
    if (file.exists(regions_file)) {
      reg_df <- arrow::read_parquet(regions_file)
      reg_vals <- as.factor(reg_df$region)
      names(reg_vals) <- rownames(coords_df)
      # Keep regions corresponding to spots preserved in myRCTD
      kept_barcodes <- rownames(myRCTD@spatialRNA@coords)
      reg_kept <- droplevels(reg_vals[kept_barcodes])
      region_list <- split(kept_barcodes, reg_kept)

      if (length(region_list) >= 2) {
        message("[R-Worker] Running CSIDE region-based cell-type spatial DE...")
        myRCTD <- spacexr::run.CSIDE.regions(
          myRCTD,
          cell_types = levels(cell_types),
          region_list = region_list,
          cell_type_threshold = cside_thresh,
          fdr = cside_fdr
        )
      } else {
        message("[R-Worker] <2 distinct regions; falling back to CSIDE nonparametric spatial DE...")
        myRCTD <- spacexr::run.CSIDE.nonparam(
          myRCTD,
          df = 5,
          cell_type_threshold = cside_thresh,
          fdr = cside_fdr
        )
      }
    } else {
      message("[R-Worker] Running CSIDE nonparametric spatial DE...")
      myRCTD <- spacexr::run.CSIDE.nonparam(
        myRCTD,
        df = 5,
        cell_type_threshold = cside_thresh,
        fdr = cside_fdr
      )
    }

    if (!is.null(myRCTD@de_results$all_gene_list)) {
      de_tables <- list()
      for (ct in names(myRCTD@de_results$all_gene_list)) {
        tbl <- myRCTD@de_results$all_gene_list[[ct]]
        if (is.data.frame(tbl) && nrow(tbl) > 0) {
          tbl$gene <- rownames(tbl)
          tbl$cell_type <- ct
          de_tables[[ct]] <- tbl
        }
      }
      if (length(de_tables) > 0) {
        cside_df <- do.call(rbind, de_tables)
        rownames(cside_df) <- NULL
        arrow::write_parquet(cside_df, file.path(workdir, "cside_de_genes.parquet"))
        cside_genes_found <- nrow(cside_df)
        cside_status <- "SUCCESS"
      } else {
        cside_status <- "NO_SIGNIFICANT_GENES"
      }
    }
  }, error = function(e) {
    cside_status <<- paste0("SKIPPED_OR_WARN: ", e$message)
    message(sprintf("[R-Worker] CSIDE notice: %s", e$message))
  })
}

summary_info <- list(
  status = "SUCCESS",
  n_spots_deconvolved = nrow(norm_weights_df),
  n_cell_types = ncol(norm_weights_df),
  cell_types = colnames(norm_weights_df),
  doublet_mode = params$doublet_mode,
  cside_status = cside_status,
  cside_genes_found = cside_genes_found
)
write(jsonlite::toJSON(summary_info, auto_unbox = TRUE, pretty = TRUE),
      file = file.path(workdir, "summary.json"))

message("[R-Worker] RCTD+CSIDE worker completed successfully.")
