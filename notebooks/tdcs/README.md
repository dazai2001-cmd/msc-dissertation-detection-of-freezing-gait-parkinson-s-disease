# TDCS freezing-of-gait notebooks

The historical ensemble reached **0.598190 AP for Start Hesitation** and **0.419475 AP for Walking**. The fixed Turn reference scored **0.821297 AP**. The goal is 0.600 for each of the first two classes. These are exploratory development results, not competition or independent test scores.

Scores pool the original 6,959,762 rows from 815 recordings, including 411 without freezing. Each of the 61 subjects appears in exactly one of five held-out folds. The same folds were reused for many experiments. The stricter comparison, which also screens changes across folds, reached 0.597654 for Start Hesitation and 0.408621 for Walking.

## Which notebook should I open?

The table shows the component's own AP and the resulting **pooled ensemble** AP for the named class. Weights refer to predictions, not to averages of AP scores.

| Target | Component | Standalone AP | How it contributed | Ensemble AP |
|---|---|---:|---|---:|
| Start Hesitation | [v60 · AJ00](v60_smooth_precision_public.ipynb) | 0.437432 | 2.5% AJ00, 97.5% previous estimate | 0.598190 |
| Turn | [v46 · K01](v46_turn_hybrid_public.ipynb) | 0.817479 | Equal blend with prior Turn predictions | 0.821297 |
| Walking | [v60 · AJ00](v60_smooth_precision_public.ipynb) | 0.407651 | Starting point for the Walking sequence below | 0.407651 |
| Walking | [v61 · AK01](v61_walking_recent_anchors_public.ipynb) | 0.374926 | 25% recent-anchor model, 75% previous | 0.413188 |
| Walking | [v63 · AM01](v63_walking_transition_decoder_public.ipynb) | 0.412075 | 25% transition decoder, 75% previous | 0.414040 |
| Walking | [v64 · AN01](v64_walking_frozen_readout_public.ipynb) | 0.410313 | 25% frozen readout, 75% previous | 0.414740 |
| Walking | [v65 · AO02](v65_metadata_movement_clock_public.ipynb) | 0.139212 | Adjust previous odds using conditional subtype scores | 0.419475 |

AO02 is useful as a correction even though it is weak on its own. For each original row, add `0.25 × clip(logit(q), −3, 3)` to the prior Walking log odds, where `q` is the estimated probability of Walking given freezing. This improved three of five folds. The notebooks train components; running one alone does not recreate the historical ensemble.

## Later experiments

- **v67 (completed):** [metadata](v67_metadata_sweep_public.ipynb) and [sensor-only](v67_sensor_sweep_public.ipynb). Each evaluated 32 neural configurations and four fixed ensembles. The strongest Start Hesitation result was M19 (0.435459); the strongest Walking result was S14 (0.211498). Neither surpassed the existing blend. These scores are from different predictors.
- **v68 (completed):** [Start Hesitation specialist](v68_start_hesitation_specialist_public.ipynb) and [Walking specialist](v68_walking_specialist_public.ipynb). Each finished 16 five-fold fits and three averages with five scoring variants each. These are **190 scored variants, not 190 separately trained models**.

The Start Hesitation peak was **0.545552** (H05L, soft boundaries and a linear readout). Walking reached **0.420766** (W10B, higher dropout), but improved on the historical 0.419475 ensemble in only one fold. W02F, relative motion plus the forest, reached **0.417441** and beat its neural control W00B on all five folds. Turn reached **0.831487** (W09B, four-second occupancy). These are separate exploratory candidates, not one combined model. The historical predictors have not been replaced.

## Running the public copies

Use a private Kaggle session with authorized access to the [competition training data](https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction/data). The snapshots contain source and aggregate notes only. They do not distribute training data, per-record predictions, credentials, feature caches or model weights.

- **v46–v64:** Run All defaults to synthetic inputs. Full training requires GPU access, the historical feature-cache input and the original private gate JSON. Set `TDCS_RUN_FULL=1` and `TDCS_FROZEN_GATE_FILE` to the appropriate values before setup. The gate digest is checked before use. See the [earlier release notes](../../docs/tdcs-v31-public-release.md) for the private dependencies.
- **v65:** CPU; defaults to a synthetic check. Set `TDCS_RUN_FULL=1` before setup for competition data.
- **v67–v68:** Kaggle GPU only. **Run All starts full training** with an eight-hour training budget plus time for scoring and export. These do not need the historical gate.

Synthetic checks are not performance measurements. The historical experiments use offline context on both sides of a sample; they do not establish real-time detection performance.
