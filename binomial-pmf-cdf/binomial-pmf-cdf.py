import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    def compute_prob(i: int) -> float:
        return math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    
    pmf = compute_prob(k)
    cdf = sum(compute_prob(i) for i in range(k + 1))

    return {
        "pmf": pmf,
        "cdf": cdf,
    }