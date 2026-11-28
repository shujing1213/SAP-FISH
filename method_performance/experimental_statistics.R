# Experimental-unit Welch statistics; base R only. No plotting.
# Two-sided unpaired Welch tests on independent experiment means.
# Probe inputs must contain the three formal experiment means for each probe.
args <- commandArgs(trailingOnly=TRUE)
value <- function(flag, default=NULL) {
  i <- match(flag,args); if (is.na(i)) return(default)
  if (i == length(args)) stop(paste("Missing value for",flag)); args[i+1]
}
output <- value("--output")
if (is.null(output) || file.exists(output)) stop("Provide --output pointing to a NEW CSV")
rows <- list()
compare <- function(x,y,label,family) {
  if (length(x)!=3 || length(y)!=3 || any(!is.finite(c(x,y)))) stop("Requires 3 finite independent experiment means per group")
  test <- t.test(x,y,paired=FALSE,var.equal=FALSE,alternative="two.sided")
  data.frame(comparison=label,family=family,n_left=3,n_right=3,
             left_mean=mean(x),right_mean=mean(y),t=unname(test$statistic),
             df=unname(test$parameter),p_raw=test$p.value)
}
probe <- value("--probe-replicates")
if (!is.null(probe)) {
  # Comma-separated formal target replicate-mean CSVs.
  for (file in strsplit(probe,",",fixed=TRUE)[[1]]) {
    d <- read.csv(file,check.names=FALSE,fileEncoding="UTF-8-BOM")
    stopifnot(all(c("target","probe","replicate","mean_spots_per_cell") %in% names(d)))
    for (target in unique(d$target)) {
      z <- d[d$target==target,]
      if(anyDuplicated(z[c("probe","replicate")])) stop("Duplicate probe/experiment")
      x <- z$mean_spots_per_cell[z$probe=="P4"]
      for (p in setdiff(paste0("P",1:8),"P4")) {
        y <- z$mean_spots_per_cell[z$probe==p]
        rows[[length(rows)+1]] <- compare(x,y,paste(target,"P4 vs",p),paste0("P1P8_",target))
      }
    }
  }
}
benchmark <- value("--benchmark")
if (!is.null(benchmark)) {
  d <- read.csv(benchmark,check.names=FALSE,fileEncoding="UTF-8-BOM",nrows=3)
  if (!setequal(d$replicate,c("Rep1","Rep2","Rep3"))) stop("Expected first three rows to be Rep1-3; descriptive footer is not input")
  d <- d[d$replicate %in% c("Rep1","Rep2","Rep3"),]
  if(anyDuplicated(d$replicate)) stop("Duplicate benchmark experiment")
  for (other in c("BOLORAMIS_50nM","MiP-seq_50nM")) {
    rows[[length(rows)+1]] <- compare(d[["SAP-FISH_50nM"]],d[[other]],paste("SAP-FISH vs",other),"Actin_50nM_two_planned")
  }
}
if (!length(rows)) stop("Provide --benchmark and/or --probe-replicates")
out <- do.call(rbind,rows)
out$p_holm <- ave(out$p_raw,out$family,FUN=function(p) p.adjust(p,"holm"))
out$method <- "two-sided unpaired Welch t; Holm within stated family"
dir.create(dirname(output),recursive=TRUE,showWarnings=FALSE)
write.csv(out,output,row.names=FALSE,fileEncoding="UTF-8")
print(out)
