# Machine Learning for Astronomical Light Curves

This project started as part of the *Data Analysis in Astronomy* training offered by the University of Sydney. I have since modified and extended the original project, exploring different machine-learning approaches to the analysis of astronomical light curves.

The main focus is the classification of variable astronomical sources using a temporal Convolutional Neural Network (CNN) and a Transformer. I also implemented methods for detecting transient events, identifying periodic signals and finding objects that do not belong to the classes seen during training. In addition, I explored model uncertainty and calibration using Monte Carlo dropout.

All experiments can be run on a laptop CPU. The results below can be reproduced using `python run_pipeline.py`.

![Example light curves](results/figures/example_light_curves.png)

## Results

The test set contains 1,080 light curves from six known classes and 500 microlensing events, which are kept separate from the training classes. All light curves are simulated (see [Data](#data)).

| Task | Method | Result |
|---|---|---|
| Classification, 6 classes | Temporal CNN (143k parameters) | **98.5%** accuracy, macro-F1 0.985 |
| | Transformer (119k parameters) | **96.9%** accuracy, macro-F1 0.969 |
| | Random forest using global features (baseline) | 98.6% accuracy |
| Bayesian uncertainty | MC dropout, 30 samples (CNN) | Accuracy increases from 98.6% to **99.8%** when the 10% most uncertain objects are rejected |
| Calibration | Temperature scaling | Expected calibration error: CNN 1.7% → **0.9%**, Transformer 2.8% → **1.5%** |
| Anomaly detection (unseen microlensing class) | Isolation Forest on Transformer embeddings | **AUROC 0.84** (MC mutual information 0.60, max-softmax 0.58) |
| Periodic signals | Lomb–Scargle with false-alarm probability | Periodic vs non-periodic AUROC 0.91; RR Lyrae and Cepheid periods recovered **100%** within 1% |
| Transient events | Sliding-window significance detector | **AUROC 0.996**; 98% of supernovae and microlensing events flagged at a 5% false-positive rate; median peak-time error 1.8 days |

### Observations

A few results were particularly interesting:

- **Classification:** The random forest performs slightly better than the neural networks on this dataset. This is likely because the hand-crafted periodogram features already contain useful information for distinguishing the simulated classes. The neural networks also provide learned representations that can be used for further analysis.
- **Anomaly detection:** Softmax confidence and MC-dropout uncertainty are not particularly effective at identifying the unseen microlensing class (AUROC around 0.6). The classifiers often assign these events to the supernova class with high confidence. Using Isolation Forest on the learned Transformer embeddings gives a better result (AUROC 0.84).
- **Eclipsing binaries:** In 84% of cases, the strongest Lomb–Scargle peak corresponds to half the true period. This happens because the primary and secondary eclipses can look similar. A box-least-squares or multi-harmonic periodogram could help address this.
- **Transient detection:** The detector also flags 26% of AGN as transients. Large stochastic variations in AGN light curves can resemble individual transient events. The classifier helps distinguish between these cases.

| Confusion matrices | Anomaly detection |
|---|---|
| ![](results/figures/confusion_matrices.png) | ![](results/figures/anomaly_detection.png) |

| Reliability diagram | Selective prediction |
|---|---|
| ![](results/figures/reliability_diagram.png) | ![](results/figures/selective_accuracy.png) |

![Period recovery](results/figures/period_recovery.png)

![Transient detection](results/figures/transient_detection.png)

## Methods

### Data

The light curves are generated using [`lcml/simulate.py`](lcml/simulate.py). The simulation includes seven types of astronomical sources:

| Class | Model |
|---|---|
| Constant | Non-variable star |
| RR Lyrae | Asymmetric pulsation, P = 0.35–0.9 d |
| Cepheid | Asymmetric pulsation with a secondary bump, P = 3–50 d |
| Eclipsing binary | Primary and secondary eclipses plus ellipsoidal variation, P = 0.4–10 d |
| Supernova | Bazin et al. (2009) rise and decline on a host-galaxy baseline |
| AGN | Damped random walk (Ornstein–Uhlenbeck), τ = 50–500 d |
| Microlensing (held out) | Paczyński (1986) point-lens magnification with blending |

The simulated survey covers 1,000 days. Each light curve contains 80–200 observations, including nightly observing windows and seasonal gaps. Photometric uncertainties depend on the source magnitude (approximately 0.01 mag for bright sources and 0.05 mag at m = 19), with 0.5% of observations treated as outliers.

The data are divided into training, validation and test sets using a 70/15/15 split with independent random seeds.

### Input features

Each light curve is represented as a padded sequence of up to 200 observations. Six features are used for each observation: time, log time gap, magnitude offset, measurement uncertainty, and the sine and cosine of the phase calculated from the best Lomb–Scargle period.

In addition to the time-series input, nine global features are extracted: period, periodogram power, log false-alarm probability, amplitude, standard deviation, skewness, fraction of points beyond 1σ, number of observations and median measurement error.

### Classification models ([`lcml/models.py`](lcml/models.py))

I implemented two neural-network architectures:

- **Temporal CNN:** Five pre-normalised residual blocks with dilated 1D convolutions (dilations 1–16 and a receptive field of approximately 125 observations). Masked mean and max pooling are used before the final MLP classification head.
- **Transformer:** Three encoder layers with four attention heads and an embedding dimension of 64. Instead of using the observation index, the model uses a continuous-time sinusoidal encoding based on the actual observation times. This allows it to account for irregular sampling intervals.

Padding is masked throughout both architectures. A unit test checks that changing padded values does not affect the predictions.

Both models are trained using AdamW, a cosine learning-rate schedule, gradient clipping and early stopping based on validation loss.

### Uncertainty and calibration ([`lcml/uncertainty.py`](lcml/uncertainty.py))

I used Monte Carlo dropout to investigate how confident the CNN is in its predictions. The method uses 30 stochastic forward passes to estimate predictive uncertainty.

The predictive entropy is separated into aleatoric uncertainty (expected entropy) and epistemic uncertainty (mutual information), following Gal and Ghahramani (2016).

Model calibration is evaluated using expected calibration error (ECE) and reliability diagrams. I also implemented temperature scaling, following Guo et al. (2017), with the temperature fitted on the validation set.

### Anomaly detection ([`lcml/anomaly.py`](lcml/anomaly.py))

To test how the models respond to an object class not included in training, microlensing events are held out during model training.

Five approaches are compared:

- Maximum softmax probability
- MC predictive entropy
- MC mutual information
- Class-conditional Mahalanobis distance (Lee et al. 2018) using the penultimate-layer embeddings
- Isolation Forest applied to the same embeddings

The aim is to investigate whether the learned representations can help identify objects that do not belong to any of the known classes.

### Periodicity ([`lcml/periodicity.py`](lcml/periodicity.py))

Period finding is performed using a vectorised Lomb–Scargle periodogram. Trigonometric functions are calculated once and updated using complex multiplication on a uniform frequency grid.

This implementation is approximately 17 times faster than `scipy.signal.lombscargle` and agrees with it to 1e-12. A unit test checks the numerical agreement.

An analytic false-alarm probability is also calculated in log space to avoid numerical underflow for highly significant peaks.

### Transient detection ([`lcml/transients.py`](lcml/transients.py))

The transient detector searches for significant brightening events within 60-day sliding windows.

The significance is measured relative to a robust baseline calculated using the median and median absolute deviation (MAD). This helps suppress persistent variability while retaining isolated brightening events.

The detection threshold is selected using the validation set to give a 5% false-positive rate.

## Running the project

Install the required packages and run the pipeline:

```bash
pip install -r requirements.txt

# Full pipeline: simulation, training, evaluation and figures
python run_pipeline.py

# Smaller run for testing
python run_pipeline.py --quick

# Re-evaluate using previously trained models
python run_pipeline.py --resume

# Run unit tests
pytest -q
```

The full pipeline takes approximately 45 minutes on a laptop CPU.

Results are saved in the `results/` directory, including `metrics.json`, trained models and figures in `results/figures/`.

## Repository structure

```text
lcml/
  simulate.py      Light-curve simulation
  preprocess.py    Feature extraction, padding and masking
  periodicity.py   Lomb–Scargle period finding
  models.py        Temporal CNN and Transformer
  train.py         Training and inference
  uncertainty.py   MC dropout and calibration
  anomaly.py       Anomaly-detection methods
  transients.py    Transient detection
  plots.py         Visualisation

run_pipeline.py    Main experiment pipeline
tests/             Unit tests
results/           Metrics, trained models and figures
```

## Limitations and possible improvements

There are a few limitations to this project that I would like to address in future work:

- **Simulated data:** The current models are trained and evaluated on simulated light curves. Testing them on real survey data, such as PLAsTiCC, ELAsTiCC or ZTF observations, would be an important next step. This would also require extending the input representation to handle multi-band observations.
- **Uncertainty estimation:** MC dropout is a relatively simple approximation. Deep ensembles or SWAG could provide alternative estimates of epistemic uncertainty, particularly since mutual information was not very effective at identifying the unseen class in these experiments.
- **Period finding:** A multi-harmonic periodogram or box-least-squares method could help address the half-period aliasing observed for eclipsing binaries.

## License

MIT
