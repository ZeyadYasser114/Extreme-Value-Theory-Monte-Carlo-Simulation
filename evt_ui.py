import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np # type: ignore
import matplotlib  # type: ignore
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  #type: ignore
from matplotlib.figure import Figure # type: ignore


def exact_exponential(t, n):
    return (1 - min(np.exp(-t) / n, 1)) ** n


def exact_uniform(t, n):
    return float(np.clip(1 + t / n, 0, 1)) ** n


def exact_pareto(t, n):
    return (1 - 1 / max(n * t * t, 1)) ** n if t > 0 else 0.0


CASES = {
    "Gumbel": {
        "draw": lambda rng, s: rng.exponential(1, s),
        "rescale": lambda m, n: m - np.log(n),
        "cdf": lambda x: np.exp(-np.exp(-x)),
        "pdf": lambda x: np.exp(-x - np.exp(-x)),
        "exact": exact_exponential,
        "limits": (-3, 8),
        "t": 2.0,
        "unscale": lambda z, n: z + np.log(n),
    },
    "Weibull": {
        "draw": lambda rng, s: rng.uniform(0, 1, s),
        "rescale": lambda m, n: n * (m - 1),
        "cdf": lambda x: np.exp(np.minimum(x, 0)),
        "pdf": lambda x: np.where(x <= 0, np.exp(np.minimum(x, 0)), 0),
        "exact": exact_uniform,
        "limits": (-6, 0),
        "t": -1.0,
        "unscale": lambda z, n: 1 + z / n,
    },
    "Frechet": {
        "draw": lambda rng, s: rng.pareto(2, s) + 1,
        "rescale": lambda m, n: m / np.sqrt(n),
        "cdf": lambda x: np.where(x > 0, np.exp(-np.maximum(x, 1e-9) ** -2.0), 0),
        "pdf": lambda x: np.where(
            x > 0,
            2 * np.maximum(x, 1e-9) ** -3.0 * np.exp(-np.maximum(x, 1e-9) ** -2.0),
            0,
        ),
        "exact": exact_pareto,
        "limits": (0, 8),
        "t": 2.0,
        "unscale": lambda z, n: z * np.sqrt(n),
    },
}


def simulate(case, n, trials, seed):
    rng = np.random.default_rng(seed)
    maxima = np.empty(trials)
    for start in range(0, trials, 1000):
        rows = min(1000, trials - start)
        maxima[start:start + rows] = case["draw"](rng, (rows, n)).max(axis=1)
    return case["rescale"](maxima, n)


def ks_gap(z, cdf):
    z = np.sort(z)
    theory = cdf(z)
    steps = np.arange(len(z) + 1) / len(z)
    return max(np.max(steps[1:] - theory), np.max(theory - steps[:-1]))


matplotlib.rcParams.update(
    {"font.size": 7, "axes.titlesize": 8, "legend.fontsize": 7}
)

CHOICES = {
    "Waiting times (exponential, Gumbel)": "Gumbel",
    "Numbers from 0 to 1 (uniform, Weibull)": "Weibull",
    "Rare huge losses (Pareto, Frechet)": "Frechet",
}

TRIALS = 10000


INK, MUTED, PAPER, PANEL = "#14283c", "#5d7083", "#eef3f7", "#ffffff"
WATER, ALARM = "#2478b5", "#d1432f"
FONT = "Segoe UI"


def label(parent, text="", size=10, color=INK, bg=PANEL, weight="normal", **options):
    return tk.Label(parent, text=text, fg=color, bg=bg, justify="left",
                    font=(FONT, size, weight), **options)


class App:
    def __init__(self, root):
        root.title("Extremonte")
        root.geometry("1150x700")
        root.minsize(950, 620)
        root.configure(bg=PAPER)

        self.choice = tk.StringVar(value=next(iter(CHOICES)))
        self.n = tk.StringVar(value="100")
        self.level = tk.StringVar()
        self.question = tk.StringVar()
        self.simulated = tk.StringVar()
        self.predicted = tk.StringVar()
        self.last = None

        side = tk.Frame(root, bg=PANEL, padx=22, pady=22)
        side.pack(side="left", fill="y")
        label(side, "Extremonte", 22, weight="bold").pack(anchor="w")
        label(side, "How big can the biggest value get?", 10, MUTED).pack(anchor="w")

        data = ttk.Combobox(side, textvariable=self.choice, values=list(CHOICES),
                            state="readonly", width=36, font=(FONT, 10))
        size = ttk.Entry(side, textvariable=self.n, font=(FONT, 12))
        level = ttk.Entry(side, textvariable=self.level, font=(FONT, 12))
        for title, help_text, widget in (
            ("Type of data", "The random values we generate", data),
            ("Values per group", "We keep only the largest one (2 to 5000)", size),
            ("Level to beat", "How often is the largest above this?", level),
        ):
            label(side, title, 11, weight="bold").pack(anchor="w", pady=(22, 0))
            label(side, help_text, 9, MUTED).pack(anchor="w", pady=(0, 5))
            widget.pack(fill="x", ipady=3)

        tk.Button(side, text="Run simulation", command=self.run, bg=WATER, fg="white",
                  activebackground=INK, activeforeground="white", relief="flat",
                  font=(FONT, 11, "bold"), cursor="hand2").pack(
                      fill="x", pady=28, ipady=6)

        main = tk.Frame(root, bg=PAPER, padx=18, pady=18)
        main.pack(side="left", fill="both", expand=True)
        label(main, size=13, bg=PAPER, textvariable=self.question).pack(anchor="w")

        cards = tk.Frame(main, bg=PAPER)
        cards.pack(fill="x", pady=12)
        for column, (title, note, value, color) in enumerate((
            ("Monte Carlo", "counted from 10,000 simulated groups",
             self.simulated, WATER),
            ("Extreme Value Theory", "predicted by formula",
             self.predicted, ALARM),
        )):
            card = tk.Frame(cards, bg=PANEL, padx=18, pady=10)
            card.grid(row=0, column=column, sticky="nsew", padx=(0, 12))
            cards.columnconfigure(column, weight=1, uniform="card")
            label(card, title, 11, weight="bold").pack(anchor="w")
            label(card, size=30, color=color, weight="bold",
                  textvariable=value).pack(anchor="w")
            label(card, note, 9, MUTED).pack(anchor="w")

        self.figure = Figure(layout="constrained", facecolor=PANEL)
        self.evt_axis, self.mc_axis = self.figure.subplots(1, 2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=main)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=(0, 12))

        data.bind("<<ComboboxSelected>>", lambda event: self.run())
        size.bind("<FocusOut>", self.suggest_level)
        root.bind("<Return>", lambda event: self.run())
        self.run()

    def suggest_level(self, event=None):
        key = (self.choice.get(), self.n.get())
        if key == self.last:
            return
        try:
            n = int(self.n.get())
        except ValueError:
            return
        if 2 <= n <= 5000:
            case = CASES[CHOICES[self.choice.get()]]
            self.level.set(f"{case['unscale'](case['t'], n):.4g}")
            self.last = key

    def run(self):
        self.suggest_level()
        try:
            n = int(self.n.get())
            level = float(self.level.get())
            if not (2 <= n <= 5000 and np.isfinite(level)):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Check the inputs",
                "Values per group: a whole number from 2 to 5000.\n"
                "Level to beat: any number.",
            )
            return

        case = CASES[CHOICES[self.choice.get()]]
        z = simulate(case, n, TRIALS, 42)
        t = float(case["rescale"](level, n))
        low, high = case["limits"]
        x = np.linspace(low, high, 500)

        running = np.cumsum(z > t) / np.arange(1, TRIALS + 1)
        simulated = running[-1]
        predicted = float(1 - case["cdf"](t))

        for axis in (self.evt_axis, self.mc_axis):
            axis.clear()
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(colors=MUTED)

        edges = np.linspace(low, high, 51)
        weights = np.full(TRIALS, 1 / (TRIALS * (edges[1] - edges[0])))
        self.evt_axis.hist(z, bins=edges, weights=weights, color=WATER,
                           alpha=0.45, label="Simulation")
        self.evt_axis.plot(x, case["pdf"](x), color=INK, label="EVT curve")
        self.evt_axis.axvline(t, color=ALARM, linewidth=2, label="Your level")
        self.evt_axis.set_title("Largest values", color=INK)
        self.evt_axis.set_xlabel("Largest value (rescaled)", color=MUTED)
        self.evt_axis.set_yticks([])
        self.evt_axis.legend(frameon=False)

        self.mc_axis.plot(np.arange(1, TRIALS + 1), running * 100, color=WATER,
                          label="Monte Carlo")
        self.mc_axis.axhline(predicted * 100, color=ALARM, linestyle="--",
                             label="EVT")
        self.mc_axis.set_xscale("log")
        self.mc_axis.set_title("The estimate settles", color=INK)
        self.mc_axis.set_xlabel("Groups simulated", color=MUTED)
        self.mc_axis.set_ylabel("Chance (%)", color=MUTED)
        self.mc_axis.legend(frameon=False)

        self.question.set(
            f"Chance that the largest of {n} values is above {level:g}"
        )
        self.simulated.set(f"{simulated:.1%}")
        self.predicted.set(f"{predicted:.1%}")
        self.canvas.draw()


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()