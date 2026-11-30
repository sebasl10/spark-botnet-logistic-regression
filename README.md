# Parallel logistic regression on Spark: botnet classifier

Practical assignment of the Machine Learning course at Universidad Politécnica de Madrid. The task is to implement logistic regression with gradient descent on Apache Spark (PySpark RDDs) and evaluate how it parallelizes, using a labelled dataset of network traffic (botnet or normal).

The implementation uses only the Spark functions allowed by the assignment: `textFile`, `map`, `flatMap`, `reduce`, `reduceByKey` and `count`. Per-record arithmetic is vectorized with NumPy.

## Contents

| File | Content |
|---|---|
| `practical_assignment_part1_parallel.ipynb` | Part 1: parallel `readFile`, `normalize`, `train` and `accuracy` |
| `practical_assignment_part2_cross_validation.ipynb` | Part 2: 10-fold cross-validation (the file is read only once) |
| `practical_assignment_part3_experiments.ipynb` | Part 3: the five experiments of the report (hyperparameters, workers and partitions, caching) |
| `figures/` | Figures produced by the experiments notebook |
| `report.md` | Written report (draft) |

## Running the notebooks

1. Install Java 17 or 21, then the Python dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt ipykernel
   ```
2. Put the dataset `botnet_tot_syn_l.csv` (1,000,000 rows, 11 features + 1 label, 279 MB) in the repository folder. It is not versioned because it is larger than GitHub's 100 MB limit.
3. Open the notebooks with the `.venv` kernel and run them from top to bottom.

On an Apple M2 with 8 cores, 10 iterations of training take about 25 s and reach an accuracy of about 0.929.
