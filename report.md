# Parallel Implementation and Evaluation of a Supervised ML Algorithm
## Logistic regression botnet classifier on Apache Spark: written report

*Authors: …*  
*Universidad Politécnica de Madrid: Machine Learning*

---

## 0. Experimental setup

| | |
|---|---|
| Machine | Apple MacBook Air, Apple M2 chip |
| Number of cores (MaxCores) | **8**: 4 performance cores + 4 efficiency cores, no hyper-threading |
| Memory | 8 GB |
| Virtual machine / Docker | **Neither**: the experiments run natively on macOS 26.4 |
| Software | Apache Spark 4.2.1 (PySpark, `local[n]` mode), Python 3.14, NumPy, OpenJDK 21 |
| Dataset | `botnet_tot_syn_l.csv`: 1 000 000 rows, 11 features + 1 label, 280 MB |
| Gradient descent | 10 iterations in every experiment; learning rate 1.5 and λ = 0 for experiments 2 to 5 |

**Workers.** In local mode, `local[n]` gives the executor `n` task slots (threads). Each slot drives one Python worker process, which does the actual work (parsing and NumPy computations). So "*n* workers" means at most *n* tasks run at the same time.

**Partitions.** The number of partitions is passed to `sc.textFile(filename, n)` and checked with `getNumPartitions()` before each measurement. By default, Hadoop splits a local file into 32 MB blocks, so this 280 MB file always gave **at least 9 partitions**, whatever value was requested. Every configuration with fewer than 9 partitions would silently have run with 9. To fix this, the block size is set to 1 GB (`spark.hadoop.fs.local.block.size`). With that setting, the RDD has exactly the requested number of partitions, and every measurement confirmed it.

**Timing.** Every measurement starts a new `SparkContext`, so nothing stays cached between runs. It times the whole computation, `readFile → normalize → train (10 iterations) → accuracy`. Starting the `SparkContext` is not included in the time. A warm-up run first loads the file into the operating system's page cache, so the first measurement is not penalised by disk reads. All the measurements are stored in `experiments_results.json`.

**Limitations.**
- The M2 has two kinds of cores: the 4 efficiency cores are much slower than the 4 performance cores.
- The MacBook Air has no fan, so the processor slows down (thermal throttling) under long all-core loads.
- Each point of the curves was measured once, except the caching strategies, which were measured 3 times.

These three factors have to be kept in mind when reading the curves.

---

## 1. Implementation (summary)

Only `textFile`, `map`, `reduce` (and `filter`, `cache` for the cross-validation) are used. Each RDD record is a tuple `(X, y)` with `X` a NumPy array of 11 `float64` values, so all the per-record arithmetic is vectorised.

| Function | Spark operations | Passes over the data |
|---|---|---|
| `readFile` | `textFile` + `map(parse_line)` | 0 (lazy) |
| `normalize` | one `map` → `(X, X², 1)` + one `reduce` gives Σx, Σx² and *m* together. μ = Σx/m and σ = √(Σx²/m − μ²) are computed on the driver, then a lazy `map` applies `(X − μ)/σ`. | 1 |
| `train` | for each iteration, one `map` → `((ŷ−y)·x, ŷ−y, loss, 1)` + one `reduce`. A single pass gives the gradient, the cost and *m*, with no separate `count()`. | 1 per iteration |
| `accuracy` | one `map` → `(correct?, 1)` + one `reduce` | 1 |

The cost printed at each iteration is the cross-entropy with L2 regularisation of the statement. It is computed with the numerically stable form log(1+eᶻ) − y·z, which never evaluates log(0). The weights start at `w = 0, b = 0`, so the first cost is always ln 2 = 0.693.

On the full dataset (lr = 1.5, λ = 0, 10 iterations), the cost decreases from 0.693 to 0.219 and the training accuracy is **0.9294**.

**Cross-validation (10 folds).**
- `transform` gives every row a random block number (`map`) and caches the result. Caching is mandatory: without it, each action would draw new random blocks.
- `get_block_data` builds the training set and the test set with `filter` + `map`.
- The parsed data is also cached, so the file is read from disk only once.

The fold accuracies range from 0.9286 to 0.9312, and the **average accuracy is 0.9294**. This equals the training accuracy, so the model does not overfit. That is expected for a linear model with 11 parameters trained on 900 000 examples.

---

RESULTS_PLACEHOLDER
