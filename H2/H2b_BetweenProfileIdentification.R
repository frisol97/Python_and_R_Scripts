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
OUTPUT_FILE <- file.path(SCRIPT_DIR, "h2b_between_profile_identification.xlsx")
N_PERMUTATIONS <- 10000
RANDOM_SEED <- 42

if (!file.exists(INTERVIEW_PROFILE_FILE)) {
  stop(sprintf("Missing file: %s", INTERVIEW_PROFILE_FILE), call. = FALSE)
}
if (!file.exists(SURVEY_PROFILE_FILE)) {
  stop(sprintf("Missing file: %s", SURVEY_PROFILE_FILE), call. = FALSE)
}

cohens_d_unpaired <- function(x, y) {
  x <- x[is.finite(x)]
  y <- y[is.finite(y)]
  if (length(x) < 2 || length(y) < 2) {
    return(NA_real_)
  }
  pooled_sd <- sqrt((((length(x) - 1) * stats::var(x)) + ((length(y) - 1) * stats::var(y))) / (length(x) + length(y) - 2))
  if (!is.finite(pooled_sd) || pooled_sd == 0) {
    return(NA_real_)
  }
  (mean(x) - mean(y)) / pooled_sd
}

permutation_mean_self_match <- function(corr_matrix, n_perm = N_PERMUTATIONS, seed = RANDOM_SEED) {
  set.seed(seed)
  observed <- mean(diag(corr_matrix), na.rm = TRUE)
  n <- nrow(corr_matrix)
  perm_means <- numeric(n_perm)
  for (i in seq_len(n_perm)) {
    perm <- sample.int(n)
    perm_means[i] <- mean(corr_matrix[cbind(seq_len(n), perm)], na.rm = TRUE)
  }
  list(
    observed = observed,
    chance_mean = mean(perm_means),
    p_value = mean(perm_means >= observed)
  )
}

rank_of_target_desc <- function(values, target_index) {
  order_idx <- order(-values, seq_along(values))
  match(target_index, order_idx)
}

permutation_identification_tests <- function(corr_matrix, person_df, n_perm = N_PERMUTATIONS, seed = RANDOM_SEED) {
  set.seed(seed)
  n <- nrow(corr_matrix)
  observed_top1 <- mean(person_df$is_top1_exact, na.rm = TRUE)
  observed_mean_rank <- mean(person_df$self_rank, na.rm = TRUE)
  perm_top1 <- numeric(n_perm)
  perm_mean_rank <- numeric(n_perm)

  for (i in seq_len(n_perm)) {
    perm <- sample.int(n)
    top1_hits <- 0
    ranks <- integer(n)
    for (row_index in seq_len(n)) {
      target_col <- perm[row_index]
      row_vals <- corr_matrix[row_index, ]
      rank <- rank_of_target_desc(row_vals, target_col)
      ranks[row_index] <- rank
      if (rank == 1) {
        top1_hits <- top1_hits + 1
      }
    }
    perm_top1[i] <- top1_hits / n
    perm_mean_rank[i] <- mean(ranks)
  }

  exact_hits <- sum(person_df$is_top1_exact, na.rm = TRUE)
  chance_top1 <- 1 / n
  binom_p <- stats::binom.test(exact_hits, n = n, p = chance_top1, alternative = "greater")$p.value

  list(
    observed_top1 = observed_top1,
    chance_top1 = chance_top1,
    binomial_p_value = binom_p,
    permutation_top1_p_value = mean(perm_top1 >= observed_top1),
    observed_mean_rank = observed_mean_rank,
    chance_mean_rank = (n + 1) / 2,
    permutation_mean_rank_p_value = mean(perm_mean_rank <= observed_mean_rank)
  )
}

interview_df <- read.xlsx(INTERVIEW_PROFILE_FILE, sheet = "interview_profiles_long")
survey_df <- read.xlsx(SURVEY_PROFILE_FILE, sheet = "survey_profiles_long")

interview_df$person_id <- trimws(interview_df$person_id)
survey_df$person_id <- trimws(survey_df$person_id)
interview_df$construct <- trimws(interview_df$construct)
survey_df$construct <- trimws(survey_df$construct)

persons <- sort(unique(interview_df$person_id))
constructs <- survey_df$construct[order(survey_df$construct_order)]
constructs <- unique(constructs)

interview_profiles <- matrix(NA_real_, nrow = length(persons), ncol = length(constructs), dimnames = list(persons, constructs))
survey_profiles <- matrix(NA_real_, nrow = length(persons), ncol = length(constructs), dimnames = list(persons, constructs))

for (person in persons) {
  interview_part <- interview_df[interview_df$person_id == person, , drop = FALSE]
  survey_part <- survey_df[survey_df$person_id == person, , drop = FALSE]
  interview_profiles[person, interview_part$construct] <- interview_part$n_meaning_units_with_construct_hit_over_060
  survey_profiles[person, survey_part$construct] <- survey_part$abs_distance_from_person_median
}

corr_matrix <- matrix(NA_real_, nrow = length(persons), ncol = length(persons), dimnames = list(persons, persons))
for (i in seq_along(persons)) {
  for (j in seq_along(persons)) {
    corr_matrix[i, j] <- suppressWarnings(stats::cor(interview_profiles[i, ], survey_profiles[j, ], method = "spearman"))
  }
}

self_match <- diag(corr_matrix)
cross_match <- corr_matrix[row(corr_matrix) != col(corr_matrix)]

person_rows <- list()
for (i in seq_along(persons)) {
  row_vals <- corr_matrix[i, ]
  self_val <- row_vals[i]
  others <- row_vals[-i]
  ranks <- rank(-row_vals, ties.method = "min")
  top_value <- max(row_vals, na.rm = TRUE)

  person_rows[[length(person_rows) + 1]] <- data.frame(
    person_id = persons[i],
    self_match = self_val,
    mean_cross_match = mean(others, na.rm = TRUE),
    median_cross_match = median(others, na.rm = TRUE),
    best_other_match = max(others, na.rm = TRUE),
    self_minus_best_other = self_val - max(others, na.rm = TRUE),
    self_rank = ranks[i],
    is_top1_exact = as.integer(which.max(row_vals) == i),
    is_top1_including_ties = as.integer(isTRUE(all.equal(self_val, top_value)) || self_val == top_value),
    stringsAsFactors = FALSE
  )
}
person_df <- do.call(rbind, person_rows)
person_df <- person_df[order(-person_df$self_match, person_df$person_id), , drop = FALSE]

self_match_test <- permutation_mean_self_match(corr_matrix)
ident_tests <- permutation_identification_tests(corr_matrix, person_df)

overview_df <- data.frame(
  n_persons = length(persons),
  n_constructs = length(constructs),
  mean_self_match = mean(self_match, na.rm = TRUE),
  median_self_match = median(self_match, na.rm = TRUE),
  mean_cross_match = mean(cross_match, na.rm = TRUE),
  median_cross_match = median(cross_match, na.rm = TRUE),
  mean_self_minus_cross = mean(self_match, na.rm = TRUE) - mean(cross_match, na.rm = TRUE),
  cohens_d_self_vs_cross = cohens_d_unpaired(self_match, cross_match),
  top1_exact_accuracy = mean(person_df$is_top1_exact, na.rm = TRUE),
  top1_tie_inclusive_accuracy = mean(person_df$is_top1_including_ties, na.rm = TRUE),
  top1_exact_accuracy_chance_rate = ident_tests$chance_top1,
  top1_exact_accuracy_binomial_p_value = ident_tests$binomial_p_value,
  top1_exact_accuracy_permutation_p_value = ident_tests$permutation_top1_p_value,
  mean_self_rank = mean(person_df$self_rank, na.rm = TRUE),
  median_self_rank = median(person_df$self_rank, na.rm = TRUE),
  chance_mean_self_rank = ident_tests$chance_mean_rank,
  mean_self_rank_permutation_p_value = ident_tests$permutation_mean_rank_p_value,
  permutation_p_value_self_match_vs_cross = self_match_test$p_value
)

tests_df <- data.frame(
  test = c(
    "self_match_vs_cross_match_permutation",
    "top1_exact_accuracy_binomial",
    "top1_exact_accuracy_permutation",
    "mean_self_rank_permutation"
  ),
  observed_value = c(
    self_match_test$observed,
    ident_tests$observed_top1,
    ident_tests$observed_top1,
    ident_tests$observed_mean_rank
  ),
  chance_value = c(
    self_match_test$chance_mean,
    ident_tests$chance_top1,
    ident_tests$chance_top1,
    ident_tests$chance_mean_rank
  ),
  p_value = c(
    self_match_test$p_value,
    ident_tests$binomial_p_value,
    ident_tests$permutation_top1_p_value,
    ident_tests$permutation_mean_rank_p_value
  ),
  stringsAsFactors = FALSE
)

matrix_df <- as.data.frame(corr_matrix)
matrix_df <- cbind(interview_person = rownames(corr_matrix), matrix_df)

wb <- createWorkbook()
addWorksheet(wb, "overview")
writeData(wb, "overview", overview_df)
addWorksheet(wb, "person_summary")
writeData(wb, "person_summary", person_df)
addWorksheet(wb, "tests")
writeData(wb, "tests", tests_df)
addWorksheet(wb, "correspondence_matrix")
writeData(wb, "correspondence_matrix", matrix_df)
saveWorkbook(wb, OUTPUT_FILE, overwrite = TRUE)

cat(sprintf("Wrote workbook: %s\n", OUTPUT_FILE))
cat(sprintf("Interview profile file: %s\n", INTERVIEW_PROFILE_FILE))
cat(sprintf("Survey profile file: %s\n", SURVEY_PROFILE_FILE))
print(overview_df, row.names = FALSE)
