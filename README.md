# Magnetic Source Identification with a Multi-Task Neural Network

**MTH 5320 — Project 1 · Strider Settgast**

**Status: completed course project.** The study in this repository is finished. Four training experiments and a cross-experiment analysis are written up in the report dated 22 June 2026. The report names follow-up directions — recovering the dipole moment, a physics-informed inversion, and fuller geographic coverage. The repository stops at the reported experiments. Later commits add figures and local-environment files.

The study was done solo: the simulator, the model, the training, and the analysis.

Start with the written report: [`Settgast_Project1_Report.md`](Settgast_Project1_Report.md).

## The problem

A ground magnetometer records the local magnetic field. The inverse problem is to infer, from those records, where a source is and what kind of source it is. This project studies a controlled version of that question in simulation.

The inputs are simultaneous three-component readings (Bx, By, Bz) at 29 magnetometer sites. The site coordinates come from a real array, loaded from [`L058.txt`](L058.txt). The fields themselves are computed, not measured. Each example is 87 numbers. The targets are the source position (X, Y, Z) and a label: magnetic monopole or magnetic dipole.

Sources sit uniformly at random on a spherical shell from 800 to 3,100 km altitude (geocentric radii 7,171–9,471 km). Two source types are used:

- **Monopole.** An idealized point source, not physically realized in nature, used as a limiting case. Its field falls off as 1/r² and is fixed by position and strength, so the inverse problem is well-posed.
- **Dipole.** A magnetic dipole with a randomly oriented moment, the leading term for a compact current system. The field falls off as 1/r³ and depends on both position and moment direction, so different configurations can produce nearly the same readings. With the moment unknown, the inverse problem is ill-posed.

![The 29 magnetometer stations (triangles) on Earth's surface, with monopole and dipole sources scattered on the shell above them. Station coverage is uneven.](figures/Array%20and%20source%20distribution.png)

## Method

All fields come from a custom Magnetometer Time Series Simulator (MTSS). It evaluates the exact monopole or dipole formula at the 29 stations, draws a moment magnitude uniformly from 10¹² to 10¹⁴ A·m² and a random moment direction, and adds independent Gaussian noise of standard deviation 0.01 on each field component.

A fully connected multi-task network (`MultiTaskMagneticNet`) shares a trunk between two heads. One head regresses the scaled position. The other classifies the source type. The loss is a weighted sum of Huber loss on position and cross-entropy on type. Inputs are robust-scaled per field axis. Positions are scaled to the unit interval.

Experiments 1–3 are Optuna searches (30 trials each, TPE sampler). Experiment 1 searches the architecture. Experiment 2 locks that architecture and searches the loss and optimizer. Experiment 3 keeps those settings, fixes gradient clipping so the tuned threshold is actually applied, and spends the data budget on distinct positions. Experiment 4 is a single controlled run: the Experiment 3 hyperparameters and data, with the position head constrained to the source shell. [`05_Analysis.ipynb`](05_Analysis.ipynb) only reloads the four saved checkpoints and scores them on one shared noiseless test set, so the comparison is independent of which test grid each training run originally used.

The test set is noiseless on purpose. It measures how well the network learned the inverse map, apart from how it handles sensor noise. The training fields are noisy. Test positions are drawn with a different seed from the training positions.

| Notebook | What it varies | Unique positions | Noise draws | Samples |
|----------|----------------|------------------|-------------|---------|
| [`01_Experiment_1.ipynb`](01_Experiment_1.ipynb) | Architecture, 14 hyperparameters | 400 | 20 | 16,000 |
| [`02_Experiment_2.ipynb`](02_Experiment_2.ipynb) | Loss and optimizer; architecture locked | 400 | 20 | 16,000 |
| [`03_Experiment_3.ipynb`](03_Experiment_3.ipynb) | More distinct positions, and a gradient-clip fix | 3,200 | 10 | 64,000 |
| [`04_Experiment_4.ipynb`](04_Experiment_4.ipynb) | Position head constrained to the shell | 3,200 | 10 | 64,000 |
| [`05_Analysis.ipynb`](05_Analysis.ipynb) | Shared-test rescore, per-type errors, and a model-free degeneracy check | — | — | loads [`winners/`](winners) |

Repeated noise draws of one source are correlated. Extra distinct positions add spatial coverage. Experiment 3 spends the sample budget on positions: 8× the distinct positions of Experiments 1–2, at 4× the sample count. The Optuna study inside Experiment 3 searched a 1,600-position subset; the saved model was trained on the full 3,200.

[`00_Setup_and_Simulation.ipynb`](00_Setup_and_Simulation.ipynb) is an optional walkthrough of the simulator and the array. The experiment notebooks re-include that code and run on their own.

## Findings

The numbers below are the uniform rescore on the shared clean test set (report Section 5 and `05_Analysis.ipynb`). An experiment notebook can print a slightly different aggregate: Experiments 1 and 2 were originally scored on a smaller test grid.

**Key finding:** the aggregate position error hides two regimes. *Monopole* sources are localized well (median ~720 km) and improve with more data; *dipole* sources sit at a median of ~8,300 km — the geocentric-radius scale — in every Cartesian experiment and never respond to data, architecture, or loss changes, because their inverse problem is limited by moment ambiguity.

**Source type is recoverable.** On the common test set, classification accuracy runs from 96.99% (Experiment 2) to 97.64% (Experiment 1). The Experiment 3 checkpoint in `winners/` is at 97.42%. In that model, monopole precision and dipole recall are both 1.000: every source labeled a monopole is one, and about 5% of monopoles are labeled dipoles. The 1/r² and 1/r³ patterns separate even when the position does not.

**The position number is a mixture.** Experiment 3's aggregate 3D RMSE is 6,078 km. Split by source type, the same models give:

| Experiment | Monopole median (km) | Monopole RMSE (km) | Dipole median (km) | Dipole RMSE (km) |
|------------|----------------------|--------------------|--------------------|------------------|
| 1 — architecture search | 1,238 | 2,305 | 8,450 | 8,506 |
| 2 — loss and optimizer | 1,257 | 2,514 | 8,335 | 8,358 |
| 3 — more positions, Cartesian head | 723 | 2,005 | 8,331 | 8,358 |
| 4 — shell-constrained head | 722 | 1,647 | 10,977 | 10,967 |

![Experiment 3 position error by source type. Monopole errors cluster near a median of 723 km. Dipole errors cluster near a median of 8,331 km. The aggregate RMSE averages the two populations.](figures/error_by_source_type.png)

Monopole median error fell from about 1,240 km to 723 km when the training set grew from 400 to 3,200 distinct positions. 723 km is about 8% of the mean shell radius. Dipole median error stayed near 8,300 km across the architecture search, the loss search, and that larger dataset. A prediction at Earth's center misses by the source's geocentric radius. The mean shell radius is ≈ 8,322 km; the Experiment 3 dipole median is 8,331 km.

The search itself optimized per-axis RMSE on scaled coordinates. For the Experiment 3 checkpoint that value is 0.1875, and the scaled 3D RMSE on the common test set is 0.3249 (≈ √3 times the per-axis figure). The kilometre column is that same rescore converted back to physical distance. A second, independent Optuna run of Experiment 3 landed at 0.1874 and 97.64% type accuracy, with a different network depth. The notebook in the repository is the 0.1875 run.

Experiment 4 separates the two regimes. Forcing every prediction onto the shell leaves the monopole median unchanged at 722 km and moves the dipole error to about 11,000 km, the mean separation of two random points on the shell (4R/3 ≈ 11,100 km). The unconstrained head was hedging ambiguous dipoles toward the center, which minimizes squared error when the readings do not identify a position. Taking that hedge away leaves a guess on the shell. Aggregate 3D RMSE rises from 6,078 km to 7,842 km. The aggregate median falls from 7,117 km to 3,152 km because the two populations separate around the 50th percentile. The per-type table is the result to cite.

The same split is visible with no trained model. The field is linear in source strength, so for a reference reading one can measure how much of the shell can reproduce it within the sensor noise. A dipole reading is consistent with most of the shell (median about 68%). A monopole reading is consistent with a thin slice of it (median about 0.2%). In this simulator the dipole signal-to-noise ratio is about 0.001 and the monopole ratio is about 4.9. Trained on the noisy fields, the network learns the center hedge and applies it on the clean test set as well.

![Fraction of the source shell consistent with a clean reference reading, within the sensor noise, computed from the forward map with no trained model. Dipole readings match most of the shell. Monopole readings match a thin slice.](figures/forward_map_degeneracy.png)

The error distributions for all four models, the predicted-versus-true scatter, and the closed-form argument are in the report (Sections 5 and 6).

## Repository map

| Path | What it is |
|------|------------|
| [`Settgast_Project1_Report.md`](Settgast_Project1_Report.md) | Written report. Read this first. |
| [`00_Setup_and_Simulation.ipynb`](00_Setup_and_Simulation.ipynb) | Optional simulator and array overview. |
| [`01_Experiment_1.ipynb`](01_Experiment_1.ipynb)–[`04_Experiment_4.ipynb`](04_Experiment_4.ipynb) | The four experiments. Each re-includes the simulator and the sensor loader. |
| [`05_Analysis.ipynb`](05_Analysis.ipynb) | Cross-experiment rescore and the forward-map check. |
| [`figures/`](figures) | Plots used in the report. Listed below. |
| [`winners/`](winners) | Saved checkpoint from each experiment. |
| [`L058.txt`](L058.txt) | The 29 station coordinates. |
| [`requirements.txt`](requirements.txt), [`environment.yml`](environment.yml) | Python 3.12 environment. |

### Figures

| Figure | What it shows |
|--------|----------------|
| [Array and source distribution](figures/Array%20and%20source%20distribution.png) | Stations on the Earth sphere and both source types on the shell. |
| [Error by source type](figures/error_by_source_type.png) | Experiment 3 monopole and dipole error, as a density and a cumulative curve. |
| [Error distributions](figures/error_distributions_cdf.png) | Aggregate error for all four models on the common test set. Every distribution is bimodal. |
| [Predicted vs. true positions](figures/611495551-8726fead-8185-4141-bf00-c20c88f94ed8.png) | Where Experiment 3 and Experiment 4 place a 300-sample subset, against the true positions. |
| [Forward-map degeneracy](figures/forward_map_degeneracy.png) | How much of the shell agrees with one reading, with no model in the loop. |

## Running the notebooks

The notebooks target a Google Colab GPU runtime. Each file has its own runtime. Variables do not carry from one notebook to the next.

1. Upload a notebook at [colab.research.google.com](https://colab.research.google.com) (**File → Upload notebook**).
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the first cell. It installs `optuna` and `tqdm`, then loads `L058.txt` from the working directory, or asks for an upload.
4. **Runtime → Run all.**

A training run writes an Optuna study (`optuna_experiment*.db`, Experiments 1–3) and a checkpoint (`magnetic_model_experiment*.pt`). Download both from the Colab file panel before the session ends. `05_Analysis.ipynb` reads the four archived checkpoints already stored at `winners/magnetic_model_experiment1.pt` through `winners/magnetic_model_experiment4.pt`.

Locally:

```
pip install -r requirements.txt
jupyter lab
```

Keep `L058.txt` in the same directory as the notebook. A GPU is the runtime these notebooks were written for. Training on CPU runs, slowly.

## Reproducibility

Data generation uses seed 42 for the training grid and seed 123 for the test grid. The train/validation split uses `random_state=42`. Weight initialization uses `torch.manual_seed(42)`. The Optuna sampler is `TPESampler(seed=42)`. A clean run follows the same search. Reported metrics can still shift by a small margin from GPU floating-point nondeterminism.
