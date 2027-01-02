-- Empirical Bayes shrinkage macro for multi-label hierarchical taxonomic priors.
CREATE OR REPLACE MACRO bayesian_rates(pos_counts, prior_rates, n, alpha) AS
  list_transform(
    pos_counts,
    lambda p, i: (p + alpha * prior_rates[i]) / (n + alpha)
  );
