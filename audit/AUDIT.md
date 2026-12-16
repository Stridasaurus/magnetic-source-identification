# Audit of the forward-map ambiguity analysis

December 2026. An outside check of the finished MTH 5320 Project 1 study, done at Strider's request before the work is cited in applications. **No notebook, output, checkpoint, figure, README text or report text is changed by this audit.** The only additions are this file and `audit/forward_map_audit.py`, which reproduces every number below on a CPU in about a minute:

```
python audit/forward_map_audit.py
```

The script runs the simulator, model and scoring code by executing the cells of `05_Analysis.ipynb` as committed, so it tests the code in the repository, not a re-implementation.

## Bottom line

The saved numbers are correct. Every per-type median, RMSE and accuracy in the README and report reproduces exactly from the four checkpoints, and Section 6.3's 67.8% / 0.17% reproduces exactly from its cell.

The **interpretation** needs correcting in three places:

1. Moment ambiguity is real in this simulation, but it is not what produced the ~8,300 km dipole error. At equal signal strength, the region of the shell consistent with a dipole reading is 1.5–2× larger than for a monopole; that extra spread is the unknown moment. In the experiments as run, though, every dipole reading is about 1,000 times below the noise floor, so the network received no dipole information and the moment effect could not show. The fair framing is "real but secondary, and masked by low signal in these runs".
2. The 68% "compatible fraction" for dipoles is an artifact of how the test was written. With the test done as described in the prose, the answer is 100% of the shell, and an empty sky (no source at all) also fits every dipole reading.
3. The Experiment 4 dipole predictions are not random shell points. All 5,647 of them are one fixed point on the inner edge of the shell. The 4R/3 match is a coincidence of statistics.

Monopole results and the aggregate-versus-per-type lesson stand.

## What reproduces

| Quantity | Report / README | Re-run here |
|---|---|---|
| Per-type medians, Exp 1–4 (km) | mono 1,238 / 1,257 / 723 / 722; dip 8,450 / 8,335 / 8,331 / 10,977 | identical |
| Type accuracy, Exp 1–4 | 97.64 / 96.99 / 97.42 / 97.54% | identical |
| Section 6.3 compatible fraction (40 refs) | dipole median 67.8%, monopole median 0.17% (mean 7.22%) | identical |
| Signal-to-noise (‖B‖ / σ√87) | "monopole ~4.9, dipole ~0.001" | median 4.73 and 0.00117 over 2,000 random sources |

The SNR values are typed into a `print` string in cell 30, not computed there. They are approximately right. They are medians of wide distributions: monopole 5th–95th percentile 0.52–26.6, dipole 0.0001–0.016. About 11% of monopoles are also below the noise floor. No dipole is above it.

## Confirmed errors

### E1. Moment ambiguity is real, but low signal-to-noise is what limited dipoles in these runs.

Section 6.3 compares a monopole at SNR ≈ 5 with a dipole at SNR ≈ 0.001. The two source types differ in both falloff and number of free parameters, *and* in SNR by a factor of about 4,000. So the comparison cannot say which difference causes the failure. Scaling only the dipole moment separates them (300 references each, compatible fraction is the share of 1,500 candidate shell positions that pass):

| Case | SNR median | Compatible fraction, median | No-source model also fits |
|---|---|---|---|
| Monopole (as simulated) | 4.48 | 0.4% | 10% of readings |
| Dipole (as simulated) | 0.0010 | 100% | 100% |
| Dipole, moment ×100 | 0.10 | 100% | 88% |
| Dipole, moment ×1,000 | 1.04 | 25% | 48% |
| Dipole, moment ×4,000 | 4.17 | 0.5% | 13% |
| Dipole, moment ×10,000 | 10.4 | 0% | 5% |

(Column: "feasible in prior", defined in E2. Notebook as written gives the same 0.5% at ×4,000.)

Comparing the two types at the same SNR, reading by reading, isolates the effect of the unknown moment. Each reference reading is rescaled to an exact SNR, and the strength prior is removed so only the residual test applies (300 references per cell):

| SNR | Monopole: share of shell consistent (mean) | Dipole: share (mean) | Monopole: width of consistent region (median, deg) | Dipole: width (median, deg) | Dipole / monopole |
|---|---|---|---|---|---|
| 2 | 3.23% | 4.78% | 22.2 | 32.0 | 1.48 |
| 3 | 1.31% | 1.99% | 12.5 | 19.0 | 1.53 |
| 5 | 0.40% | 0.64% | 7.0 | 10.0 | 1.61 |
| 10 | 0.07% | 0.11% | 3.9 | 4.4 | 1.75 |
| 20 | 0.01% | 0.02% | 1.8 | 2.3 | 1.91 |

("Width" is the largest angle between the true position and any consistent candidate.)

So the unknown moment does make dipoles harder to locate: at every tested SNR the consistent region is about 1.5–2× larger, and wider, than for a monopole. This is the moment ambiguity the report describes, and it is real in this simulator. It is a modest effect, though. It does not stop localization once the signal is above the noise.

In the experiments as run, the dipole signal is about 1,000× below the noise floor. The network therefore received no dipole information at all (E3), and the moment effect never had a chance to show. The ~8,300 km dipole error measures the missing signal, not the moment ambiguity. The report's statement that the residual error is "dominated by dipole moment ambiguity" should become: moment ambiguity is present and measurable, but in these runs it was masked by low signal.

Why the gap exists: positions are in km while μ₀/4π = 10⁻⁷ is SI. With that mix the dipole value comes out numerically in nanotesla, and σ = 0.01 is 10 pT. A 10¹²–10¹⁴ A·m² dipole at 800–3,100 km gives about 10⁻⁴ nT at the stations. Giving the monopole "charge" the same number as the dipole moment is a free choice with no physical tie between the two, so the SNR gap between types is a design setting, not a consequence of 1/r² versus 1/r³. The code comment in Section 2 ("Scale moments up drastically so the field isn't wiped out by 1/r^3") shows the intent was the opposite of what happened.

Affected text (attribution only; the existence of moment ambiguity is fine): README "Key finding" ("because their inverse problem is limited by moment ambiguity"); report Abstract, §5.3 "Net interpretation", §6.1, §6.3 closing paragraph, §7.2, §7.4, §8 item 4, and the Future Work paragraph ("target the moment ambiguity directly").

### E2. The 68% figure measures the strength filter, not ambiguity.

The prose says a candidate counts if *some* source of allowed strength there reproduces the reading within noise. The code instead takes the least-squares moment at each candidate and requires *that* moment's size to fall in [10¹², 10¹⁴]. Because every dipole reading is far below the noise floor, the residual test passes at every candidate, and only the size filter rejects anything. Done as the prose says (clip the least-squares strength into the prior, then test the residual):

- Dipole: 100% of the shell, for every reference (was 68%).
- A "no source" model fits 100% of dipole readings within noise.
- Monopole: median 0.4% (was 0.17%; the 40-reference sample gave a lower median), mean 11%, 90th percentile 43%. The low-SNR monopoles are ambiguous too.

The monopole test also allows negative charges (`np.abs(q)`), which the simulator never makes. Fixing that barely changes the result.

### E3. Experiment 4 dipoles are one fixed point, not random shell guesses.

All 5,647 Experiment 4 dipole predictions sit at radius 7,171 km (the shell's inner edge), at one location (spread under 30 km per axis). The constrained head still hedges toward Earth's centre as far as the constraint allows. The Cartesian models do the same thing: each Experiment 1–3 model sends every dipole to a single point 390–1,710 km from the centre.

The distance from a fixed point at r = 7,171 km to random shell sources has median 10,956 km and RMS 10,997 km. The measured values are 10,977 and 10,967. The report's anchor, 4R/3 ≈ 11,100 km, is the *mean* distance between two *random* shell points. That pair has median 11,729 and RMS 11,801 km, which do not match. So:

- "Taking that hedge away leaves a guess on the shell" / "random-shell-point scale" should become "the constrained head still hedges, to the point on the shell closest to the centre".
- The §5.3 sentence that the Experiment 4 scatter shows "the asymmetrical degeneracy caused by the uneven sensor distribution" is not supported: the dipole predictions collapse to one point, and that figure is a random 300-sample subset.
- The "two *different* geometric constants" argument in §6.2 holds for Experiments 1–3 (error ≈ source radius) and, with the corrected constant, for Experiment 4. It shows the network extracts no dipole information. It does not show *why*.

### E4. Type classification is signal detection, not 1/r² versus 1/r³ pattern separation.

The monopoles labelled "dipole" are the faint ones. In the Experiment 3 model, 291 monopoles are misclassified. Their SNR median is 0.35 against 5.3 for correctly classified monopoles, and 92% of them are below the noise floor (89–97% across the four models). Dipole recall of 1.000 follows from every dipole reading being near zero. The classifier has learned "field present versus field absent".

Affected text: README "Source type is recoverable … The 1/r² and 1/r³ patterns separate even when the position does not"; report §5.4.

## Scoping issues (not wrong numbers, but claims broader than the test)

- **Threshold compatibility is not a proof.** Section 6.3 is a fixed-threshold residual test on a 1,500-point candidate grid (spacing about 5° of arc, or 700 km), with 40 references. It is not a proof of non-identifiability or an information-theoretic bound. A threshold at the *mean* noise norm also has no stated confidence level. A defensible version would use a χ² test at a stated level, or report a Cramér–Rao bound or likelihood width as a function of SNR. "Irreducible", "no model can recover" and "physical floor" are stronger than the evidence. They hold only for this simulator, this noise level and this moment range.
- **"Ionospheric."** The 800–3,100 km shell lies above the main ionospheric current layers (about 100–150 km) and the moment range gives fields of about 10⁻⁴ nT. Real ground disturbances from ionospheric currents are tens to thousands of nT. The README already avoids the word, but the report title, abstract and §2.1 use it.
- **Array geometry.** It is asserted (Europe and North America dense, Pacific and poles sparse) but never tested. No result in the repository is broken down by location.
- **Monopole improvement attribution.** Experiment 3 changed the data (400 → 3,200 positions) *and* fixed gradient clipping, widened two search ranges and raised early-stopping patience. "Monopoles improved as independent spatial coverage grew" is the most likely reading, but the design does not isolate it. Each experiment is one training seed. Only Experiment 3 has a second run.
- **Noiseless test set.** Dipole test inputs are about 10⁻⁴ while training dipole inputs are pure noise at 10⁻². This explains why the network outputs one constant for every clean dipole.

## Proposed wording changes (not applied; for Strider to decide)

The report is the June 22 course submission. These suggestions are for the README and any corrected version, not for the original.

- README Key finding: "…dipole sources sit at a median of ~8,300 km… because, at the simulated moment range, every dipole reading is about 1,000× below the sensor noise. The network outputs one fixed position for every dipole. At matched signal strength the unknown moment roughly doubles the region of the shell consistent with a reading, so moment ambiguity is real but secondary here (see `audit/AUDIT.md`)."
- README forward-map paragraph: replace "consistent with most of the shell (median about 68%)" with "consistent with the whole shell, and with no source at all", and keep the monopole figure as "a small slice for most readings (median about 0.4%), but much more for faint ones".
- README classification sentence: "The classifier separates readings with a detectable field from readings without one; the monopoles it misses are the faint ones."
- Experiment 4 paragraph: "Forcing every prediction onto the shell moves the hedge to the nearest shell point: every dipole is placed at one point on the inner edge, and the error (median 10,977 km) matches the distance from that point to random sources (10,956 km)."

## Uncertainties

- The matched-SNR comparison uses the notebook's own threshold test and a 1,500-point candidate grid. It shows moment ambiguity is present but modest (1.5–2×). A finer grid or a likelihood (Cramér–Rao) analysis would measure the moment–position trade-off more precisely.
- No model was retrained at matched SNR. Whether the network would localize dipoles at higher moments is a prediction, not a result.
- CV check (Dec 16, Drive PDFs only, not Overleaf): no CV uses "moment ambiguity". The Dec 15 Bredesen CV states the 68% figure (see E2). The general CV and Brag Document are accurate as written.
