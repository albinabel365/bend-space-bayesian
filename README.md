# The Shower With Two Taps: how a Bayesian neural network bends space

Code for the Medium article *The Shower With Two Taps*. A tiny 2-3-1 ReLU network learns which hot/cold tap settings make a nice shower. We then compare one trained network (MAP), a deep ensemble, mean-field VI and exact HMC, and look at how each one "bends space" and where it doubts.

Everything is plain NumPy with hand-written gradients, and it runs on a laptop CPU.

## Run
```bash
cd experiment
pip install numpy scipy scikit-learn matplotlib
python part1.py        # Part 1-2 numbers (line, perceptron, three questions, Bayesian network)
python run_main.py     # main run: MAP x10, HMC 8 chains x 5 configs, mean-field VI (about 15 min, uses 11 processes)
python analyze.py      # pre-registered measures -> results/summary.json
python posthoc.py      # exploratory checks -> results/posthoc.json
python beam.py         # torch-beam measurement -> results/beam.json
python fig_part1.py && python fig_bnn.py && python scorecard.py   # all figures -> diagrams/
```

## Files
- `experiment/PROTOCOL.md`: the predictions, written before the main run (2 of 9 held; all are reported)
- `experiment/bnn_core.py`: data generator, network, MAP, HMC (dual averaging, diagonal mass), mean-field VI, metrics
- `experiment/results/`: raw posterior samples and summary JSON from the published run
- `diagrams/`: every figure in the article

## Data
- The shower data is synthetic: mixing temperature from 60 °C hot / 15 °C cold water, "nice" means 35-43 °C and at least 4 L/min, and each shower has random "mood" noise on the thresholds.
- Real-data check: Fisher's Iris (versicolor vs virginica, petal length and width), via scikit-learn.

MIT licence.
