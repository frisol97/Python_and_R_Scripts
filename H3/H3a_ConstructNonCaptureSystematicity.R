#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(openxlsx)
})

get_script_path <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = FALSE))
  }
  normalizePath(getwd(), winslash = "/", mustWork = FALSE)
}

SCRIPT_DIR <- dirname(get_script_path())
ROOT_DIR <- dirname(SCRIPT_DIR)
PROFILE_DIR <- file.path(ROOT_DIR, "Profiles")
INTERVIEW_PROFILE_FILE <- file.path(PROFILE_DIR, "interview_profile.xlsx")
SURVEY_PROFILE_FILE <- file.path(PROFILE_DIR, "survey_profile.xlsx")
OUTPUT_FILE <- file.path(SCRIPT_DIR, "h3a_construct_noncapture_systematicity.xlsx")
N_PERMUTATIONS <- 20000L
RANDOM_SEED <- 42L
REVERSED_CONSTRUCTS <- c("Arbeidspress", "Rollekonflikt", "Jobbusikkerhet")

if (!file.exists(INTERVIEW_PROFILE_FILE)) {
  stop(sprintf("Missing file: %s", INTERVIEW_PROFILE_FILE), call. = FALSE)
}
if (!file.exists(SURVEY_PROFILE_FILE)) {
  stop(sprintf("Missing file: %s", SURVEY_PROFILE_FILE), call. = FALSE)
}

normalize_text <- function(x) {
  x <- ifelse(is.na(x), "", as.character(x))
  x <- gsub("[\r\n]+", " ", x)
  x <- gsub("[[:space:]]+", " ", x)
  trimws(x)
}

exact_two_sided_sign_test <- function(values) {
  values <- values[is.finite(values)]
  positives <- sum(values > 0)
  negatives <- sum(values < 0)
  n <- positives + negatives
  if (n == 0) {
    return(NA_real_)
  }
  stats::binom.test(positives, n, p = 0.5, alternative = "two.sided")$p.value
}

interview_df <- read.xlsx(INTERVIEW_PROFILE_FILE, sheet = "interview_profiles_long")
survey_df <- read.xlsx(SURVEY_PROFILE_FILE, sheet = "survey_profiles_long")

interview_df$person_id <- normalize_text(interview_df$person_id)
survey_df$person_id <- normalize_text(survey_df$person_id)
interview_df$construct <- normalize_text(interview_df$construct)
survey_df$construct <- normalize_text(survey_df$construct)

all_df <- merge(
  interview_df,
  survey_df[, c(
    "person_id",
    "construct",
    "construct_mean",
    "abs_distance_from_person_median",
    "survey_prominence_rank_desc"
  )],
  by = c("person_id", "construct"),
  all.x = TRUE,
  sort = FALSE
)

all_df$is_reversed_construct <- ifelse(all_df$construct %in% REVERSED_CONSTRUCTS, 1L, 0L)
all_df$survey_raw_score <- all_df$construct_mean
all_df$survey_adjusted_score <- ifelse(all_df$is_reversed_construct == 1, 6 - all_df$survey_raw_score, all_df$survey_raw_score)
all_df$adjusted_rank_desc <- ave(-all_df$survey_adjusted_score, all_df$person_id, FUN = function(x) rank(x, ties.method = "min"))
all_df$capture_status <- ifelse(all_df$is_present_in_interview == 1, "captured", "not_captured")
all_df$is_not_captured <- ifelse(all_df$is_present_in_interview == 1, 0L, 1L)
all_df$survey_abs_distance_from_person_median <- all_df$abs_distance_from_person_median

not_captured_df <- all_df[all_df$is_not_captured == 1, , drop = FALSE]

person_summary_df <- aggregate(
  cbind(is_not_captured) ~ person_id,
  data = all_df,
  FUN = sum
)
names(person_summary_df)[2] <- "n_not_captured_constructs"
person_counts <- aggregate(construct ~ person_id, data = all_df, FUN = length)
names(person_counts)[2] <- "n_constructs_total"
person_summary_df <- merge(person_summary_df, person_counts, by = "person_id", all.x = TRUE, sort = FALSE)
person_summary_df$not_capture_rate <- person_summary_df$n_not_captured_constructs / person_summary_df$n_constructs_total
person_summary_df <- person_summary_df[order(-person_summary_df$n_not_captured_constructs, -person_summary_df$not_capture_rate, person_summary_df$person_id), ]

construct_rows <- list()
for (construct in unique(all_df$construct)) {
  part <- all_df[all_df$construct == construct, , drop = FALSE]
  nc <- part[part$is_not_captured == 1, , drop = FALSE]
  construct_rows[[length(construct_rows) + 1]] <- data.frame(
    construct = construct,
    is_reversed_construct = unique(part$is_reversed_construct)[1],
    n_persons_total = nrow(part),
    n_persons_not_captured = sum(part$is_not_captured, na.rm = TRUE),
    n_persons_captured = sum(1 - part$is_not_captured, na.rm = TRUE),
    not_capture_rate = mean(part$is_not_captured, na.rm = TRUE),
    mean_survey_raw_score_when_not_captured = mean(nc$survey_raw_score, na.rm = TRUE),
    mean_survey_adjusted_score_when_not_captured = mean(nc$survey_adjusted_score, na.rm = TRUE),
    mean_survey_prominence_when_not_captured = mean(nc$survey_abs_distance_from_person_median, na.rm = TRUE),
    mean_adjusted_rank_when_not_captured = mean(nc$adjusted_rank_desc, na.rm = TRUE),
    stringsAsFactors = FALSE
  )
}
construct_summary_df <- do.call(rbind, construct_rows)
construct_summary_df <- construct_summary_df[order(-construct_summary_df$not_capture_rate, -construct_summary_df$mean_survey_adjusted_score_when_not_captured, construct_summary_df$construct), ]

score_comparison_df <- data.frame(
  capture_status = c("not_captured", "captured", "association"),
  n_rows = c(
    nrow(all_df[all_df$is_not_captured == 1, , drop = FALSE]),
    nrow(all_df[all_df$is_not_captured == 0, , drop = FALSE]),
    nrow(all_df)
  ),
  mean_survey_raw_score = c(
    mean(all_df$survey_raw_score[all_df$is_not_captured == 1], na.rm = TRUE),
    mean(all_df$survey_raw_score[all_df$is_not_captured == 0], na.rm = TRUE),
    suppressWarnings(cor(as.numeric(all_df$is_present_in_interview), all_df$survey_raw_score, use = "pairwise.complete.obs"))
  ),
  mean_survey_adjusted_score = c(
    mean(all_df$survey_adjusted_score[all_df$is_not_captured == 1], na.rm = TRUE),
    mean(all_df$survey_adjusted_score[all_df$is_not_captured == 0], na.rm = TRUE),
    suppressWarnings(cor(as.numeric(all_df$is_present_in_interview), all_df$survey_adjusted_score, use = "pairwise.complete.obs"))
  ),
  mean_survey_prominence = c(
    mean(all_df$survey_abs_distance_from_person_median[all_df$is_not_captured == 1], na.rm = TRUE),
    mean(all_df$survey_abs_distance_from_person_median[all_df$is_not_captured == 0], na.rm = TRUE),
    suppressWarnings(cor(as.numeric(all_df$is_present_in_interview), all_df$survey_abs_distance_from_person_median, use = "pairwise.complete.obs"))
  )
)

run_permutation_test <- function(data_df) {
  construct_levels <- sort(unique(data_df$construct))
  person_ids <- unique(data_df$person_id)

  observed_counts <- aggregate(is_not_captured ~ construct, data = data_df, FUN = sum)
  observed_counts <- merge(data.frame(construct = construct_levels), observed_counts, by = "construct", all.x = TRUE, sort = TRUE)
  observed_counts$is_not_captured[is.na(observed_counts$is_not_captured)] <- 0
  total_not_captured <- sum(observed_counts$is_not_captured)
  expected_per_construct <- total_not_captured / length(construct_levels)
  observed_chi_square <- sum((observed_counts$is_not_captured - expected_per_construct)^2 / expected_per_construct)

  person_not_captured <- aggregate(is_not_captured ~ person_id, data = data_df, FUN = sum)
  permutation_stats <- numeric(N_PERMUTATIONS)

  set.seed(RANDOM_SEED)
  for (perm_index in seq_len(N_PERMUTATIONS)) {
    perm_counts <- stats::setNames(rep(0, length(construct_levels)), construct_levels)
    for (person_id in person_ids) {
      person_constructs <- data_df$construct[data_df$person_id == person_id]
      k <- person_not_captured$is_not_captured[person_not_captured$person_id == person_id][1]
      if (is.na(k) || k <= 0) next
      sampled_constructs <- sample(person_constructs, size = k, replace = FALSE)
      perm_counts[sampled_constructs] <- perm_counts[sampled_constructs] + 1
    }
    permutation_stats[perm_index] <- sum((perm_counts - expected_per_construct)^2 / expected_per_construct)
  }

  list(
    overview = data.frame(
      metric = c(
        "chi_square_dispersion",
        "expected_not_captured_per_construct",
        "total_not_captured_rows",
        "n_constructs",
        "n_permutations",
        "random_seed",
        "permutation_p_value",
        "permutation_mean_chi_square",
        "permutation_sd_chi_square"
      ),
      value = c(
        observed_chi_square,
        expected_per_construct,
        total_not_captured,
        length(construct_levels),
        N_PERMUTATIONS,
        RANDOM_SEED,
        mean(permutation_stats >= observed_chi_square),
        mean(permutation_stats),
        stats::sd(permutation_stats)
      )
    ),
    construct_counts = data.frame(
      construct = observed_counts$construct,
      n_not_captured = observed_counts$is_not_captured,
      expected_not_captured = expected_per_construct,
      deviation_from_expected = observed_counts$is_not_captured - expected_per_construct
    )
  )
}

perm_test <- run_permutation_test(all_df)

build_person_level_score_tests <- function(data_df, score_col) {
  rows <- list()
  for (person in unique(data_df$person_id)) {
    part <- data_df[data_df$person_id == person, , drop = FALSE]
    captured <- part[part$is_not_captured == 0, score_col]
    not_captured <- part[part$is_not_captured == 1, score_col]
    rows[[length(rows) + 1]] <- data.frame(
      person_id = person,
      mean_not_captured = mean(not_captured, na.rm = TRUE),
      mean_captured = mean(captured, na.rm = TRUE),
      difference = mean(not_captured, na.rm = TRUE) - mean(captured, na.rm = TRUE)
    )
  }
  person_df <- do.call(rbind, rows)
  diffs <- person_df$difference[is.finite(person_df$difference)]
  t_out <- stats::t.test(diffs, mu = 0)
  wilcox_out <- suppressWarnings(stats::wilcox.test(diffs, mu = 0, exact = FALSE))
  list(
    person = person_df,
    tests = data.frame(
      score_type = score_col,
      n_persons = length(diffs),
      mean_difference = mean(diffs),
      median_difference = median(diffs),
      t_statistic = unname(t_out$statistic),
      t_df = unname(t_out$parameter),
      t_p_value = t_out$p.value,
      t_ci_low = t_out$conf.int[1],
      t_ci_high = t_out$conf.int[2],
      wilcoxon_statistic = unname(wilcox_out$statistic),
      wilcoxon_p_value = wilcox_out$p.value,
      sign_test_p_value = exact_two_sided_sign_test(diffs)
    )
  )
}

raw_tests <- build_person_level_score_tests(all_df, "survey_raw_score")
adjusted_tests <- build_person_level_score_tests(all_df, "survey_adjusted_score")
person_level_score_df <- merge(raw_tests$person, adjusted_tests$person, by = "person_id", suffixes = c("_raw", "_adjusted"), all = TRUE)
person_level_tests_df <- rbind(raw_tests$tests, adjusted_tests$tests)

overview_df <- data.frame(
  threshold = 0.60,
  n_persons = length(unique(all_df$person_id)),
  n_person_construct_rows_total = nrow(all_df),
  n_not_captured_rows = nrow(not_captured_df),
  not_capture_rate_overall = mean(all_df$is_not_captured, na.rm = TRUE),
  mean_not_captured_constructs_per_person = mean(person_summary_df$n_not_captured_constructs, na.rm = TRUE),
  median_not_captured_constructs_per_person = median(person_summary_df$n_not_captured_constructs, na.rm = TRUE),
  mean_survey_raw_score_not_captured = mean(not_captured_df$survey_raw_score, na.rm = TRUE),
  mean_survey_adjusted_score_not_captured = mean(not_captured_df$survey_adjusted_score, na.rm = TRUE),
  mean_survey_prominence_not_captured = mean(not_captured_df$survey_abs_distance_from_person_median, na.rm = TRUE),
  correlation_capture_with_raw_score = score_comparison_df$mean_survey_raw_score[score_comparison_df$capture_status == "association"],
  correlation_capture_with_adjusted_score = score_comparison_df$mean_survey_adjusted_score[score_comparison_df$capture_status == "association"],
  correlation_capture_with_prominence = score_comparison_df$mean_survey_prominence[score_comparison_df$capture_status == "association"],
  permutation_chi_square_dispersion = perm_test$overview$value[perm_test$overview$metric == "chi_square_dispersion"],
  permutation_p_value = perm_test$overview$value[perm_test$overview$metric == "permutation_p_value"],
  n_permutations = perm_test$overview$value[perm_test$overview$metric == "n_permutations"],
  permutation_random_seed = perm_test$overview$value[perm_test$overview$metric == "random_seed"]
)

wb <- createWorkbook()
addWorksheet(wb, "overview")
writeData(wb, "overview", overview_df)
addWorksheet(wb, "permutation_test")
writeData(wb, "permutation_test", perm_test$overview)
addWorksheet(wb, "perm_constructs")
writeData(wb, "perm_constructs", perm_test$construct_counts)
addWorksheet(wb, "construct_summary")
writeData(wb, "construct_summary", construct_summary_df)
addWorksheet(wb, "person_summary")
writeData(wb, "person_summary", person_summary_df)
addWorksheet(wb, "score_summary")
writeData(wb, "score_summary", score_comparison_df)
addWorksheet(wb, "person_level_scores")
writeData(wb, "person_level_scores", person_level_score_df)
addWorksheet(wb, "person_level_tests")
writeData(wb, "person_level_tests", person_level_tests_df)
addWorksheet(wb, "all_construct_status")
writeData(wb, "all_construct_status", all_df)
addWorksheet(wb, "not_captured_only")
writeData(wb, "not_captured_only", not_captured_df)
saveWorkbook(wb, OUTPUT_FILE, overwrite = TRUE)

cat(sprintf("Wrote workbook: %s\n", OUTPUT_FILE))
cat(sprintf("Interview profile file: %s\n", INTERVIEW_PROFILE_FILE))
cat(sprintf("Survey profile file: %s\n", SURVEY_PROFILE_FILE))
print(overview_df, row.names = FALSE)
