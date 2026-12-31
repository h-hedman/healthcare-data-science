# Tobacco-use surveillance: reproducible descriptive analysis
# Hayden Hedman | 2023 project, reproducible demonstration
# Run in RStudio with Source, or use: Rscript analysis.R

# 1. CONFIGURATION -------------------------------------------------------------

# TRUE: synthetic demonstration; no external files are read.
# FALSE: authorized local CSVs only. See the README before changing this.
USE_SYNTHETIC_DATA <- TRUE
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(2023)

# Locate the script when run from the command line or sourced in RStudio.
script_dir <- local({
  paths <- unlist(lapply(sys.frames(), function(frame) frame$ofile), use.names = FALSE)
  cli_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  path <- if (length(paths)) tail(paths, 1L) else if (length(cli_file)) cli_file[1L] else NULL
  if (is.null(path)) getwd() else dirname(normalizePath(path, winslash = "/", mustWork = TRUE))
})

# These names match the analysis inputs used by the earlier R workflow.
INPUT_FILES <- c(
  raw_survey = "compiled_cn_survey_data.csv",
  adult_survey = "cn_tob_data_2023-09-27.csv",
  current_use = "cn_data_current_use_ggplot_ready.csv",
  state_adults = "Compiled_OK_Department_Health_Data_2023-09-15.csv",
  youth_survey = "YRBS_OK_2019_2021_2023-09-17.csv"
)

mode <- if (USE_SYNTHETIC_DATA) "SYNTHETIC - NOT REAL POPULATION ESTIMATES" else
  "RESTRICTED LOCAL DATA - NOT FOR PUBLIC RELEASE"

# 2. INPUTS AND SAFEGUARDS -----------------------------------------------------

inside_directory <- function(path, directory) {
  path <- normalizePath(path, winslash = "/", mustWork = FALSE)
  directory <- normalizePath(directory, winslash = "/", mustWork = FALSE)
  if (.Platform$OS.type == "windows") {
    path <- tolower(path)
    directory <- tolower(directory)
  }
  path == directory || startsWith(path, paste0(sub("/$", "", directory), "/"))
}

in_git_worktree <- function(path) {
  path <- normalizePath(path, winslash = "/", mustWork = FALSE)
  repeat {
    if (file.exists(file.path(path, ".git")) || dir.exists(file.path(path, ".git"))) return(TRUE)
    parent <- dirname(path)
    if (identical(parent, path)) return(FALSE)
    path <- parent
  }
}

read_local_csv <- function(path) {
  if (!file.exists(path)) stop("Required input is missing: ", basename(path), call. = FALSE)
  # Older spreadsheet exports may use Windows-1252 rather than UTF-8.
  lines <- readLines(path, encoding = "UTF-8", warn = FALSE)
  encoding <- if (all(!is.na(iconv(lines, from = "UTF-8", to = "UTF-8")))) "UTF-8-BOM" else "CP1252"
  read.csv(path, check.names = FALSE, fileEncoding = encoding,
           na.strings = c("", "NA", "N/A"), stringsAsFactors = FALSE)
}

load_restricted_inputs <- function() {
  input_dir <- Sys.getenv("CN_DATA_DIR")
  if (!nzchar(input_dir) || !dir.exists(input_dir)) {
    stop("Set CN_DATA_DIR to the authorized local input folder.", call. = FALSE)
  }
  if (inside_directory(input_dir, script_dir) || in_git_worktree(input_dir)) {
    stop("Restricted inputs must be outside the public release and any Git working tree.", call. = FALSE)
  }
  lapply(INPUT_FILES, function(filename) read_local_csv(file.path(input_dir, filename)))
}

resolve_output_dir <- function() {
  if (USE_SYNTHETIC_DATA) return(file.path(script_dir, "outputs", "synthetic"))
  path <- Sys.getenv("CN_OUTPUT_DIR")
  if (!nzchar(path) || !dir.exists(path)) {
    stop("Create and set CN_OUTPUT_DIR to a secure local folder outside Git.", call. = FALSE)
  }
  path <- normalizePath(path, winslash = "/", mustWork = TRUE)
  if (inside_directory(path, script_dir) || in_git_worktree(path)) {
    stop("Restricted outputs must be outside the public release and any Git working tree.", call. = FALSE)
  }
  input_dir <- Sys.getenv("CN_DATA_DIR")
  if (inside_directory(path, input_dir) || inside_directory(input_dir, path)) {
    stop("Use separate directories for restricted inputs and outputs.", call. = FALSE)
  }
  path
}

generate_synthetic_inputs <- function() {
  # Independent synthetic values, not sampled, calibrated, or derived from
  # any real tribal records. Geography uses invented area labels.
  demographic_groups <- list(sex = c("Female", "Male"),
                             age_group = c("18-34", "35-64", "65+"),
                             county = paste("Example area", LETTERS[1:4]))
  products <- c("smoking", "ecig", "smokeless")
  current_use <- do.call(rbind, lapply(names(demographic_groups), function(demographic) {
    grid <- expand.grid(sub_demo = demographic_groups[[demographic]], indicator = products,
                        stringsAsFactors = FALSE)
    data.frame(demographic = demographic, grid,
               prevalance = round(runif(nrow(grid), 4, 32), 1), year = 2023)
  }))
  rownames(current_use) <- NULL

  categories <- c("18-34" = "18-34_years_of_age", "35-64" = "35-64_years_of_age",
                  "65+" = "greater_than_or_equal_to_65_years_of_age")
  category <- current_use$sub_demo
  is_age <- current_use$demographic == "age_group"
  category[is_age] <- unname(categories[category[is_age]])
  outcome <- c(smoking = "smoking_prevalence", ecig = "e_cig_vaping_prevalence",
               smokeless = "smokeless_tobacco_prevalence")
  adult <- data.frame(year = current_use$year,
                      outcome_type = unname(outcome[current_use$indicator]), tobacco_use = 1L,
                      category = category, subcategory = "current_user",
                      sample_size = sample(80:450, nrow(current_use), replace = TRUE),
                      mean_percentage = current_use$prevalance)

  # Include synthetic cessation-summary rows in the same legacy table format.
  cessation <- data.frame(year = 2023, outcome_type = "smoking_cessation_behaviors_among_current_smokers",
                          tobacco_use = 1L, category = "Overall",
                          subcategory = c("are_you_seriously_thinking_about_quitting_yes",
                                          "do_you_want_to_quit_smoking_yes",
                                          "have_you_tried_to_quit_smoking_past_12_months_yes"),
                          sample_size = sample(60:180, 3), mean_percentage = round(runif(3, 25, 70), 1))
  adult <- rbind(adult, cessation)
  margin <- runif(nrow(adult), 2, 7)
  adult$min_CI_95 <- round(pmax(0, adult$mean_percentage - margin), 1)
  adult$max_CI_95 <- round(pmin(100, adult$mean_percentage + margin), 1)

  # Intervals are synthetic placeholders, not survey-weighted estimates.
  raw <- adult[c("outcome_type", "tobacco_use", "category", "subcategory")]
  raw$raw_string <- sprintf("%d (%.1f%%) (%.1f, %.1f)", adult$sample_size, adult$mean_percentage,
                            adult$min_CI_95, adult$max_CI_95)

  # The state-style export has a wider legacy schema; unused metadata are
  # left blank rather than inventing source-specific technical details.
  state_columns <- c("Indicator Name", "What Is This Indicator", "cleaned_indicator", "Location Type",
                     "Location", "Indicator Rate Value", "Indicator Rate Value Units",
                     "Rate Lower Confidence Interval", "Rate Upper Confidence Interval",
                     "Indicator Count Value", "Indicator Count Value Units", "Count Lower Confidence Interval",
                     "Count Upper Confidence Interval", "Indicator Value Unstable", "Period of Measure",
                     "Data Source", "Technical Note", "Breakout Title", "Breakout Category",
                     "Breakout Subcategory", "Breakout Rate Value", "Breakout Rate Value Units",
                     "Breakout Rate Lower Confidence Interval", "Breakout Rate Upper Confidence Interval",
                     "Breakout Count Value", "Breakout Count Value Units", "Breakout Count Lower Confidence Interval",
                     "Breakout Count Upper Confidence Interval", "Breakout Unstable", "Breakout Footer")
  state <- as.data.frame(setNames(rep(list(rep(NA_character_, 3)), length(state_columns)), state_columns),
                         check.names = FALSE, stringsAsFactors = FALSE)
  state[["Indicator Name"]] <- c("Example adult smoking", "Example adult e-cigarette use", "Example adult smokeless use")
  state$cleaned_indicator <- products
  state[["Location Type"]] <- "Example geography"
  state$Location <- "Example region"
  state[["Indicator Rate Value"]] <- round(runif(3, 4, 32), 1)
  state[["Indicator Rate Value Units"]] <- "Percent"
  state[["Indicator Count Value"]] <- sample(100:900, 3)
  state[["Indicator Count Value Units"]] <- "Count"
  state[["Period of Measure"]] <- "2023 (synthetic)"
  state[["Data Source"]] <- "Synthetic demonstration"

  youth <- expand.grid(year = c(2021, 2023), question = c("Example youth tobacco indicator A",
                       "Example youth tobacco indicator B"), stringsAsFactors = FALSE)
  youth$ai_an_proportion <- round(runif(nrow(youth), 5, 30), 1)
  youth$ai_an_ci_lwr <- pmax(0, youth$ai_an_proportion - 4)
  youth$ai_an_ci_upr <- pmin(100, youth$ai_an_proportion + 4)
  youth$ai_an_sample_size <- sample(100:600, nrow(youth))
  # Exercise the missing-estimate handling in the demonstration.
  youth[1L, c("ai_an_proportion", "ai_an_ci_lwr", "ai_an_ci_upr")] <- NA_real_

  list(raw_survey = raw, adult_survey = adult, current_use = current_use,
       state_adults = state, youth_survey = youth)
}

# 3. VALIDATION AND TABLE PREPARATION ------------------------------------------

require_columns <- function(data, columns, label) {
  missing <- setdiff(columns, names(data))
  if (length(missing)) stop(label, ": missing columns: ", paste(missing, collapse = ", "), call. = FALSE)
  if (!nrow(data)) stop(label, ": input has no rows.", call. = FALSE)
}

numeric_field <- function(x, label, upper = Inf) {
  raw <- trimws(as.character(x))
  missing <- is.na(raw) | tolower(raw) %in% c("", "na", "n/a", "suppressed", "*", "--", "not available")
  value <- suppressWarnings(as.numeric(gsub(",", "", raw, fixed = TRUE)))
  value[missing] <- NA_real_
  if (any(!missing & (is.na(value) | !is.finite(value) | value < 0 | value > upper))) {
    stop(label, ": expected nonnegative numeric values within the permitted range, or missing values.", call. = FALSE)
  }
  value
}

parse_survey_summary <- function(data) {
  require_columns(data, c("outcome_type", "tobacco_use", "category", "subcategory", "raw_string"), "Raw survey")
  # Extract the reported count, percentage, and lower/upper limits from
  # strings such as '100 (12.3%) (8.0, 16.6)'. Do not infer missing estimates.
  parse_row <- function(value) {
    if (is.na(value) || !nzchar(trimws(value))) return(rep(NA_real_, 4))
    # Remove thousands separators in the leading count only.
    leading_count <- regexpr("^\\s*[0-9]{1,3}(,[0-9]{3})+(?=\\s|\\()", value, perl = TRUE)
    if (leading_count[1L] > 0L) {
      count_text <- regmatches(value, leading_count)
      regmatches(value, leading_count) <- gsub(",", "", count_text, fixed = TRUE)
    }
    if (!grepl("^\\s*[0-9]", value) || grepl("[A-Za-z]", value)) return(rep(NA_real_, 4))
    tokens <- regmatches(value, gregexpr("-?[0-9]+(?:\\.[0-9]+)?", value, perl = TRUE))[[1L]]
    if (length(tokens) != 4L) return(rep(NA_real_, 4))
    result <- as.numeric(tokens)
    if (any(!is.finite(result)) || any(result < 0) || any(result[2:4] > 100) || result[3] > result[4]) {
      return(rep(NA_real_, 4))
    }
    result
  }
  parsed <- as.data.frame(t(vapply(data$raw_string, parse_row, numeric(4))))
  names(parsed) <- c("sample_size", "mean_percentage", "min_percentage", "max_percentage")
  result <- cbind(data, parsed)
  result$parse_status <- ifelse(is.na(result$sample_size), "unparsed_or_missing", "parsed")
  if (any(result$parse_status != "parsed")) warning("Some raw summaries could not be parsed; review flagged rows locally.", call. = FALSE)
  result
}

format_reported_summary <- function(data, count_col, percent_col, label) {
  require_columns(data, c(count_col, percent_col), label)
  n <- numeric_field(data[[count_col]], paste(label, "count"))
  p <- numeric_field(data[[percent_col]], paste(label, "percentage"), 100)
  data$round_perc <- round(p, 1)
  # Preserve source-reported percentages; the count may have a different
  # definition in each source. Never calculate prevalence from this pairing.
  data$n_prev <- ifelse(is.na(n) | is.na(p), NA_character_,
                        paste0(format(n, trim = TRUE, scientific = FALSE), " (", sprintf("%.1f", data$round_perc), ")"))
  data
}

prepare_current_use <- function(data) {
  require_columns(data, c("demographic", "sub_demo", "indicator", "prevalance", "year"), "Current use")
  key <- c("demographic", "sub_demo", "indicator", "year")
  if (any(vapply(data[key], function(x) any(is.na(x) | !nzchar(trimws(as.character(x)))), logical(1)))) {
    stop("Current use: missing demographic, subgroup, indicator, or period.", call. = FALSE)
  }
  data$prevalance <- numeric_field(data$prevalance, "Current-use prevalence", 100)
  if (any(!data$demographic %in% c("sex", "age_group", "county"))) stop("Current use: unsupported demographic.", call. = FALSE)
  if (any(!data$indicator %in% c("smoking", "ecig", "smokeless"))) stop("Current use: unsupported indicator.", call. = FALSE)
  if (anyDuplicated(data[key])) stop("Current use: duplicate subgroup/product/period rows; resolve before plotting.", call. = FALSE)
  data
}

# 4. FIGURES -----------------------------------------------------------------

plot_current_use <- function(data, output_dir) {
  labels <- c(smoking = "Cigarettes", ecig = "E-cigarettes", smokeless = "Smokeless tobacco")
  colors <- c(smoking = "#0072B2", ecig = "#E69F00", smokeless = "#009E73")
  demographics <- c(sex = "Sex", age_group = "Age group", county = "Area")
  # Use a shared scale across all panels. Periods are kept separate rather
  # than pooled, and absent estimates are left blank, not rendered as zero.
  xmax <- if (all(is.na(data$prevalance))) 100 else min(100, max(10, ceiling(max(data$prevalance, na.rm = TRUE) / 10) * 10))
  filename_period <- function(period) gsub("[^A-Za-z0-9_-]", "_", as.character(period))
  periods <- sort(unique(as.character(data$year)))
  for (period_i in seq_along(periods)) {
    period <- periods[period_i]
    for (demo in names(demographics)) {
      panel <- data[data$demographic == demo & as.character(data$year) == period, ]
      if (!nrow(panel)) next
      groups <- unique(as.character(panel$sub_demo))
      values <- matrix(NA_real_, nrow = length(labels), ncol = length(groups), dimnames = list(names(labels), groups))
      for (i in seq_len(nrow(panel))) values[panel$indicator[i], panel$sub_demo[i]] <- panel$prevalance[i]
      file <- file.path(output_dir, sprintf("current_use_by_%s_%02d_%s.png", demo, period_i, filename_period(period)))
      png(file, width = 1800, height = max(850, 300 + 120 * length(groups)), res = 160, bg = "white")
      tryCatch({
        layout(matrix(c(1, 2), ncol = 1), heights = c(1, max(3, length(groups))))
        par(mar = c(0, 0, 0, 0), family = "sans")
        plot.new()
        text(0.5, 0.80, paste("Current tobacco use by", tolower(demographics[demo]), "|", period), font = 2, cex = 1.2)
        text(0.5, 0.50, mode, col = "#9C2C20", font = 2, cex = 0.76)
        legend("bottom", legend = unname(labels), fill = unname(colors), horiz = TRUE, bty = "n", cex = 0.8)
        par(mar = c(4.5, 10.5, 0.8, 1.5), family = "sans", las = 1, xaxs = "i")
        if (all(is.na(values))) {
          plot.new(); text(0.5, 0.5, "No reported estimates")
        } else {
          # Horizontal bars are drawn bottom-up; reverse to retain the
          # visual order of both group labels and the product legend.
          barplot(values[rev(seq_len(nrow(values))), rev(seq_len(ncol(values))), drop = FALSE],
                  beside = TRUE, horiz = TRUE, col = rev(unname(colors)), border = NA,
                  xlim = c(0, xmax), xlab = "Reported prevalence (%)", cex.names = 0.85,
                  space = c(0.12, 0.65), axes = TRUE)
        }
        mtext("Missing estimates are not displayed.", side = 1, line = 3.4, adj = 0, cex = 0.65, col = "#555555")
      }, finally = dev.off())
    }
  }
}

# 5. RUN AND EXPORT ------------------------------------------------------------

main <- function() {
  inputs <- if (USE_SYNTHETIC_DATA) generate_synthetic_inputs() else load_restricted_inputs()
  # Validate before writing outputs, then use the same workflow in both modes.
  parsed <- parse_survey_summary(inputs$raw_survey)
  adult <- format_reported_summary(inputs$adult_survey, "sample_size", "mean_percentage", "Adult survey")
  state <- format_reported_summary(inputs$state_adults, "Indicator Count Value", "Indicator Rate Value", "State adult indicators")
  youth <- format_reported_summary(inputs$youth_survey, "ai_an_sample_size", "ai_an_proportion", "Youth survey")
  current_use <- prepare_current_use(inputs$current_use)
  if (USE_SYNTHETIC_DATA) {
    stopifnot(all(parsed$parse_status == "parsed"), anyNA(youth$n_prev), nrow(adult) == nrow(parsed))
  }

  output_dir <- resolve_output_dir()
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
  if (!dir.exists(output_dir)) stop("Unable to create output directory.", call. = FALSE)
  tables <- list(parsed_survey_summary = parsed, adult_survey_summary = adult,
                 state_adult_indicators = state, youth_survey_summary = youth)
  for (name in names(tables)) {
    table <- tables[[name]]
    table$data_status <- mode
    write.csv(table, file.path(output_dir, paste0(name, ".csv")), row.names = FALSE, na = "")
  }
  plot_current_use(current_use, output_dir)
  writeLines(c(mode, "Descriptive reporting only; no weighting or new inference is performed.",
               "Synthetic intervals are illustrative placeholders, not survey-weighted estimates.", "Seed: 2023", "", capture.output(sessionInfo())),
             file.path(output_dir, "run_metadata.txt"))
  message(mode, "\nOutputs written to: ", normalizePath(output_dir, winslash = "/"))
  invisible(output_dir)
}

main()
