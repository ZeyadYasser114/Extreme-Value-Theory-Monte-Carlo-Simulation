
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
trials = 10_000
sizes = [5, 10, 100, 1000]

# name: (draw data, rescale maxima, limit CDF, plot range)
cases = {
    "Gumbel": (lambda s: rng.exponential(1, s),
               lambda m, n: m - np.log(n),
               lambda x: np.exp(-np.exp(-x)),
               (-3, 8)),
    "Weibull": (lambda s: rng.uniform(0, 1, s),
                lambda m, n: n * (m - 1),
                lambda x: np.exp(np.minimum(x, 0)),
                (-6, 0)),
    "Frechet": (lambda s: rng.pareto(2, s) + 1,
                lambda m, n: m / np.sqrt(n),
                lambda x: np.exp(-np.maximum(x, 1e-9) ** -2.0),
                (0, 8)),
}

for name, (draw, rescale, cdf, limits) in cases.items():
    x = np.linspace(*limits, 500)
    for n in sizes:
        maxima = draw((trials, n)).max(axis=1)
        z = np.sort(rescale(maxima, n))
        empirical = np.arange(1, trials + 1) / trials
        gap = np.max(np.abs(empirical - cdf(z)))
        print(f"{name:8} n={n:5} gap={gap:.3f}")
    plt.figure()
    plt.hist(z, bins=60, range=limits, density=True, label="Simulation")
    plt.plot(x, np.gradient(cdf(x), x), label="Theory")
    plt.title(f"{name}, n={n}")
    plt.legend()
    plt.savefig(f"{name}.png")
    plt.close()
