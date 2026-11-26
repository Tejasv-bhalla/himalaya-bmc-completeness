# Gate A: run the author's rseismNet on its own reference data and on fixed fixtures,
# and write every input and output to CSV so the Python port can be compared exactly.
#
# Usage (from project root):  Rscript r/00_reproduce_reference.R
# Requires: rseismNet installed from ref/rseismNet_src (commit pinned in session_info.txt).
#
# Reference data = the catalogue and station list used in rseismNet's own examples
# (Southern California, Hauksson et al. 2012). Reduced to a sub-region for runtime.

suppressPackageStartupMessages(library(rseismNet))

out <- "outputs/reference_parity/r"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
raw <- "data/raw/reference_socal"
w <- function(x, f) write.csv(x, file.path(out, f), row.names = FALSE)

# ---------------------------------------------------------------- 1. mc.val on fixtures
fx <- list.files("tests/fixtures", pattern = "^mags_.*\\.csv$", full.names = TRUE)
rows <- list()
for (f in fx) {
  m <- read.csv(f)$m
  d <- density(m, from = min(m) - 1, to = max(m) + 1)
  rows[[length(rows) + 1]] <- data.frame(
    fixture = basename(f), n = length(m),
    bw = bw.nrd0(m),
    peak_x = d$x[which.max(d$y)],
    mode = mc.val(m, "mode"),
    mbass = tryCatch(mc.val(m, "mbass"), error = function(e) NA),
    gft = tryCatch(mc.val(m, "gft"), error = function(e) NA),
    beta = beta.mle(m, mc.val(m, "mode"))
  )
}
w(do.call(rbind, rows), "mcval_fixtures.csv")

# density curve for one fixture (to compare the whole kernel estimate, not only its peak)
m <- read.csv("tests/fixtures/mags_angular_n200.csv")$m
d <- density(m, from = min(m) - 1, to = max(m) + 1)
w(data.frame(x = d$x, y = d$y), "density_angular_n200.csv")

# ---------------------------------------------------------------- 2. reference inputs
dat <- readLines(file.path(raw, "hs_1981_2011_06_comb_K2_A.cat_so_SCSN_v01"))
seism <- data.frame(
  yr  = as.numeric(substr(dat, 1, 4)),
  lat = as.numeric(substr(dat, 35, 42)),
  lon = as.numeric(substr(dat, 44, 53)),
  m   = as.numeric(substr(dat, 63, 67))
)
box <- c(-118, -116, 33, 35)
seism <- subset(seism, yr >= 2008 & lon >= box[1] & lon < box[2] & lat >= box[3] & lat < box[4] & !is.na(m))

# The SCEDC list format changed after the rseismNet example was written (now HTML with
# per-channel epochs and full dates), so fixed-column parsing from the example no longer
# aligns. Parse by pattern instead; the filtering logic below is the example's.
st <- readLines(file.path(raw, "scedc_weblist.txt"), encoding = "latin1")
pat <- "^(\\S+)\\s+(\\S+)\\s+\\S+\\s+\\S+\\s+.*?\\s+(-?[0-9]+\\.[0-9]+)\\s+(-?[0-9]+\\.[0-9]+)\\s+-?[0-9]+\\s+([0-9]{4})/[0-9]{2}/[0-9]{2}\\s+([0-9]{4})/[0-9]{2}/[0-9]{2}"
st <- st[grepl(pat, st, perl = TRUE)]
mm <- regmatches(st, regexec(pat, st, perl = TRUE))
stations <- data.frame(
  network = sapply(mm, `[`, 2), name = sapply(mm, `[`, 3),
  lat = as.numeric(sapply(mm, `[`, 4)), lon = as.numeric(sapply(mm, `[`, 5)),
  on = as.numeric(sapply(mm, `[`, 6)), off = as.numeric(sapply(mm, `[`, 7))
)
stations <- subset(stations, network == "CI" & off > min(seism$yr) & on < max(seism$yr))
stations <- subset(stations, duplicated(name) == FALSE)
stations <- stations[, c("lon", "lat", "name")]
w(seism, "input_seism.csv")
w(stations, "input_stations.csv")
cat("events:", nrow(seism), " stations:", nrow(stations), "\n")

# ---------------------------------------------------------------- 3. maps (deterministic)
g   <- mc.geogr(seism, "mode", "grid", box = box, dbin = 0.1)
cst <- mc.geogr(seism, "mode", "circle.cst", box = box, dbin = 0.1, R = 10)
opt <- mc.geogr(seism, "mode", "circle.opt", box = box, dbin = 0.1, stations = stations, kth = 4)
gg  <- mc.geogr(seism, "gft", "grid", box = box, dbin = 0.5)
w(g, "map_grid_mode.csv"); w(cst, "map_cst_mode.csv"); w(opt, "map_opt_mode.csv"); w(gg, "map_grid_gft.csv")

# ---------------------------------------------------------------- 4. priors
for (k in 3:5) {
  p <- bmc.prior(opt, stations, kth = k, support = "calibrated")
  w(as.data.frame(p[[1]]), sprintf("prior_calibrated_k%d.csv", k))
  w(p[[2]], sprintf("prior_calibrated_k%d_data.csv", k))
  pd <- bmc.prior(g, stations, kth = k, support = "data")
  p1 <- pd[[1]]
  fell_back <- is.list(p1[[1]])  # rseismNet quirk: on nls failure params = list(params, data)
  if (fell_back) p1 <- p1[[1]]
  p1 <- lapply(p1[c("c1", "c2", "c3", "sigma", "kth", "support")], unname)
  w(data.frame(p1, nls_failed = fell_back), sprintf("prior_data_k%d.csv", k))
}

# ---------------------------------------------------------------- 5. bayes with fixed sigma.obs
p4 <- bmc.prior(opt, stations, kth = 4, support = "calibrated")
mc.pred <- p4[[1]]$c1 * p4[[2]]$d.kth ^ p4[[1]]$c2 + p4[[1]]$c3
opt.s <- opt
opt.s$sigma.obs <- ifelse(is.na(opt$mc.obs), NA, 0.1 + 0.002 * seq_len(nrow(opt)) %% 50)
w(opt.s, "bayes_input.csv")
w(bmc.bayes(opt.s, mc.pred, rep(p4[[1]]$sigma, nrow(opt))), "bayes_output.csv")

# ---------------------------------------------------------------- 6. full wrapper (bootstrap: statistical comparison only)
set.seed(59912)
t0 <- Sys.time()
res <- bmc(seism, stations, box = box, dbin = 0.1)
w(res, "bmc_wrapper.csv")
cat("bmc() wrapper seconds:", as.numeric(Sys.time() - t0, units = "secs"), "\n")

# ---------------------------------------------------------------- provenance
sink(file.path(out, "session_info.txt"))
cat("rseismNet commit:", system("git -C ref/rseismNet_src rev-parse HEAD", intern = TRUE), "\n")
print(sessionInfo())
sink()
