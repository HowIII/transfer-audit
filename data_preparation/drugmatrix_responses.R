#!/usr/bin/env Rscript
# Expression responses to 47 compounds in rat liver and kidney (DrugMatrix).
#
#   Rscript data_preparation/drugmatrix_responses.R RAW_DIR data/splits/drugmatrix_samples.csv data/drugmatrix
#
# RAW_DIR holds liver.rds and kidney.rds. The sample table lists, for each tissue and compound, the
# treated samples and the control samples of halves a and b. The response is the mean of the treated
# samples minus the mean of one control half. Each output file holds 47 compounds by 31,099 probes in
# compound order as little-endian 64-bit floats, with the probes of one compound contiguous.

args <- commandArgs(TRUE)
samples <- read.csv(args[2], stringsAsFactors = FALSE)
dir.create(args[3], recursive = TRUE, showWarnings = FALSE)

for (tissue in c("liver", "kidney")) {
  # The files hold Biobase ExpressionSet objects. The expression matrix is read through attributes,
  # so Biobase is not needed.
  object <- readRDS(file.path(args[1], paste0(tissue, ".rds")))
  x <- get("exprs", envir = attr(object, "assayData"), inherits = FALSE)
  for (half in c("a", "b")) {
    response <- sapply(0:46, function(i) {
      s <- samples[samples$tissue == tissue & samples$compound_index == i, ]
      rowMeans(x[, s$sample_id[s$role == "treated"]]) -
        rowMeans(x[, s$sample_id[s$role == paste0("control_", half)]])
    })
    con <- file(file.path(args[3], paste0(tissue, "_", half, ".f64")), "wb")
    writeBin(as.double(response), con, size = 8, endian = "little")
    close(con)
  }
}
