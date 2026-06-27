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
OUTPUT_FILE <- file.path(SCRIPT_DIR, "h2a_within_person_construct_correspondence.xlsx")

if (!file.exists(INTERVIEW_PROFILE_FILE)) {
  stop(sprintf("Missing file: %s", INTERVIEW_PROFILE_FILE), call. = FALSE)
}
if (!file.exists(SURVEY_PROFILE_FILE)) {
  stop(sprintf("Missing file: %s", SURVEY_PROFILE_FILE), call. = FALSE)
}

safe_spearman <- function(x, y) {
  if (length(unique(stats::na.omit(x))) < 2 || length(unique(stats::na.omit(y))) < 2) {
    return(NA_real_)
  }
  suppressWarnings(stats::cor(x, y, method = "spearman"))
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

interview_df$person_id <- trimws(interview_df$person_id)
survey_df$person_id <- trimws(survey_df$person_id)
interview_df$construct <- trimws(interview_df$construct)
survey_df$construct <- trimws(survey_df$construct)

merged_df <- merge(
  interview_df,
  survey_df[, c(
    "person_id",
    "construct",
    "construct_mean",
    "person_median_construct_score",
    "distance_from_person_median",
    "abs_distance_from_person_median",
    "survey_rank_desc",
    "survey_prominence_rank_desc"
  )],
  by = c("person_id", "construct"),
  all.x = TRUE,
  sort = FALSE
)

persons <- unique(merged_df$person_id)
rows <- list()

for (person in persons) {
  part <- merged_df[merged_df$person_id == person, , drop = FALSE]

  rho <- safe_spearman(
    part$n_meaning_units_with_construct_hit_over_060,
    part$abs_distance_from_person_median
  )

  survey_top3 <- part$construct[order(-part$abs_distance_from_person_median, part$construct)][1:3]
  interview_top3 <- part$construct[
    order(-part$n_meaning_units_with_construct_hit_over_060, -part$share_meaning_units_with_construct_hit_over_060, part$construct)
  ][1:3]

  rows[[length(rows) + 1]] <- data.frame(
    person_id = person,
    spearman_h2a = rho,
    n_constructs_captured = sum(part$is_present_in_interview, na.rm = TRUE),
    n_meaning_units = unique(part$n_meaning_units)[1],
    top3_survey_prominence_constructs = paste(survey_top3, collapse = " | "),
    top3_interview_constructs = paste(interview_top3, collapse = " | "),
    top3_overlap_count = length(intersect(survey_top3, interview_top3)),
    stringsAsFactors = FALSE
  )
}

person_df <- do.call(rbind, rows)
person_df <- person_df[order(-person_df$spearman_h2a, person_df$person_id), , drop = FALSE]

t_test <- stats::t.test(person_df$spearman_h2a, mu = 0)
wilcoxon_test <- suppressWarnings(
  stats::wilcox.test(person_df$spearman_h2a, mu = 0, alternative = "two.sided", exact = FALSE)
)

overview_df <- data.frame(
  n_persons = nrow(person_df),
  mean_spearman = mean(person_df$spearman_h2a, na.rm = TRUE),
  median_spearman = median(person_df$spearman_h2a, na.rm = TRUE),
  min_spearman = min(person_df$spearman_h2a, na.rm = TRUE),
  max_spearman = max(person_df$spearman_h2a, na.rm = TRUE),
  n_positive = sum(person_df$spearman_h2a > 0, na.rm = TRUE),
  n_negative = sum(person_df$spearman_h2a < 0, na.rm = TRUE),
  n_zero = sum(person_df$spearman_h2a == 0, na.rm = TRUE),
  sign_test_p_value = exact_two_sided_sign_test(person_df$spearman_h2a),
  mean_top3_overlap = mean(person_df$top3_overlap_count, na.rm = TRUE),
  median_top3_overlap = median(person_df$top3_overlap_count, na.rm = TRUE),
  mean_n_constructs_captured = mean(person_df$n_constructs_captured, na.rm = TRUE),
  median_n_constructs_captured = median(person_df$n_constructs_captured, na.rm = TRUE),
  one_sample_t_statistic = unname(t_test$statistic),
  one_sample_t_df = unname(t_test$parameter),
  one_sample_t_p_value = t_test$p.value,
  one_sample_t_ci_low = t_test$conf.int[1],
  one_sample_t_ci_high = t_test$conf.int[2],
  wilcoxon_statistic = unname(wilcoxon_test$statistic),
  wilcoxon_p_value = wilcoxon_test$p.value
)

wb <- createWorkbook()
addWorksheet(wb, "overview")
writeData(wb, "overview", overview_df)
addWorksheet(wb, "person_summary")
writeData(wb, "person_summary", person_df)
addWorksheet(wb, "merged_profiles")
writeData(wb, "merged_profiles", merged_df)
saveWorkbook(wb, OUTPUT_FILE, overwrite = TRUE)

cat(sprintf("Wrote workbook: %s\n", OUTPUT_FILE))
cat(sprintf("Interview profile file: %s\n", INTERVIEW_PROFILE_FILE))
cat(sprintf("Survey profile file: %s\n", SURVEY_PROFILE_FILE))
print(overview_df, row.names = FALSE)
