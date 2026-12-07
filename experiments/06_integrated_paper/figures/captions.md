# Figure captions (paper-ready, English)

**Fig. 1 — Main comparison (two panels: desync50, desync100).**
Key-rank (GE) versus number of attack traces for six methods on ASCAD v1 fixed-key
transferred to (a) desync50 and (b) desync100. Curves are the mean over seeds
(Source Only, DANN, CDAN, CDPA-MMD, CDAN-SCA full: n = 3; curriculum: n = 5);
shaded bands span the minimum–maximum over seeds. The y-axis is the full 0–256 range;
the log version maps rank 0 to 0.5. All models use the official five-layer CNN,
RMSprop (lr = 1e-5), batch 200, 75 epochs and raw int8 traces. Stable GE = 0 values:
CDPA-MMD 3/3 (d50) and 1/3 (d100); shift augmentation reaches 3/3 on both; the
adversarial variants and the entropy-weighted CDAN-SCA do not exceed 1/3.

**Fig. 2 — 2 × 2 ablation: shift augmentation × MMD.**
Stable NTGE (tracks, censored at 10k) for the four combinations of shift augmentation
(S = 100, zero-fill, 15-epoch warm-up) and MMD alignment, on desync50 (left) and
desync100 (right). Bars are means over three seeds and error bars are ±1 SD; the
in-bar label is the number of seeds with stable GE = 0. SO = Source Only,
MMD = CDPA-MMD, Aug = augmentation only (λ_MMD = 0), A+M = augmentation + MMD.
On desync50, augmentation alone recovers most of the gap (10,000 → 3,233) and MMD
adds a further 1.7× (1,933). On desync100, neither component alone is sufficient
(9,967 and 9,233, only 1/3 stable seeds) and only the combination reaches 1,333 with
3/3 stable seeds.

**Fig. 3 — Augmentation magnitude sweep.**
Stable NTGE versus augmentation magnitude S ∈ {50, 100, 150, 200, 250} for desync50
(left) and desync100 (right), three seeds per point. Markers are means, whiskers span
the minimum–maximum, and the dashed line marks the true desynchronisation (50 and 100
samples). On desync100, S below the true shift (S = 50) is 11× worse than S ≥ 100,
i.e. the augmentation must cover the actual misalignment; over-covering (S = 250)
does not hurt.

**Fig. 4 — Paired comparison: fixed S = 100 vs. curriculum 0→250.**
Per-seed stable NTGE for five seeds (42–46); each grey line connects the same seed
under fixed augmentation and under the curriculum. The curriculum lowers the mean on
both shifts but does not reduce seed variance (one seed remains an outlier on each
shift).

**Fig. 5 — Target adaptation budget.**
Stable NTGE (left) and total trace cost N_total at first GE = 1 (right) versus the
number of unlabeled target adaptation traces (50, 500, 5k, 45k), for CDPA-MMD, DANN
and CDAN-SCA full. Adaptation traces are counted in N_total = NTGE + N_adapt. A few
hundred target traces already approach the full-budget NTGE, whereas 45k traces
increase the total cost by an order of magnitude.

**Fig. 6 — Position sensitivity of the three backbones.**
Top-1 accuracy (top) and cross-entropy (bottom) on 5,000 source-validation traces under
deterministic zero-padding shifts s ∈ {0, 5, 10, 25, 50, 75, 100, 150, 200, 250}
samples, averaged over three seeds and two shift directions; bands span the min–max.
The official CNN degrades sharply with shift (accuracy 0.59% → 0.42% at s = 10,
cross-entropy 7.9 → 46.9 nats at s = 100), whereas the MLP and ResNet1D are already at
chance (0.39%) at s = 0 and stay flat, so they cannot be used to test position locking.
The dotted line is ln 256 (uniform predictions).
