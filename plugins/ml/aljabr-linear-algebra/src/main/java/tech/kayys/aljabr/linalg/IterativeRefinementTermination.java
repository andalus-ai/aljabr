package tech.kayys.aljabr.linalg;

/** Reason an LU iterative-refinement process stopped. */
public enum IterativeRefinementTermination {
    /** Both normwise and componentwise backward errors meet the requested tolerance. */
    CONVERGED,
    /** The next correction failed the acceptance policy or made no useful progress. */
    STAGNATED,
    /** The configured number of correction attempts was exhausted before convergence. */
    ITERATION_LIMIT
}
