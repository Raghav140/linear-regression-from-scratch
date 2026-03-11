## Linear Regression From Scratch (NumPy Implementation)

This repository contains a **from-scratch implementation of univariate linear regression** using only **NumPy** (no scikit-learn, TensorFlow, or PyTorch).  
It is organized like a small machine learning library to showcase:

- **clean architecture**
- **modular design**
- **reproducibility**
- **testing**
- **documentation**

The project is intentionally beginner-friendly while following professional engineering practices suitable for a GitHub portfolio.

---

## Quick Start

If you just want to see it run end-to-end:

```bash
pip install -r requirements.txt
python main.py --epochs 1000 --lr 0.01
```

---

## What is Linear Regression?

Linear Regression models the relationship between an input variable \( x \) and an output variable \( y \) using a straight line:

\[
y = w x + b
\]

- \( w \): slope (weight)
- \( b \): intercept (bias)

The goal is to find \( w \) and \( b \) that best fit the observed data.

---

## Mathematical Intuition

Given a dataset of \( N \) observations \( (x_i, y_i) \), we model predictions as:

\[
\\hat{y}_i = w x_i + b
\]

To measure how good our line is, we use **Mean Squared Error (MSE)**:

\[
\\text{MSE}(w, b) = \\frac{1}{N} \\sum_{i=1}^{N} (y_i - \\hat{y}_i)^2
\\]

We want to find \( w \) and \( b \) that **minimize** this loss.

---

## Gradient Descent Explanation

Instead of solving for \( w \) and \( b \) analytically, we use **gradient descent**, an iterative optimization algorithm:

1. Start with initial guesses for \( w \) and \( b \).
2. Compute the gradients (partial derivatives) of the loss with respect to \( w \) and \( b \):

   \[
   \\frac{\\partial \\text{MSE}}{\\partial w} = -\\frac{2}{N} \\sum_{i=1}^{N} x_i (y_i - \\hat{y}_i)
   \]
   \[
   \\frac{\\partial \\text{MSE}}{\\partial b} = -\\frac{2}{N} \\sum_{i=1}^{N} (y_i - \\hat{y}_i)
   \]

3. Update parameters in the opposite direction of the gradient:

   \[
   w \\leftarrow w - \\eta \\cdot \\frac{\\partial \\text{MSE}}{\\partial w}
   \]
   \[
   b \\leftarrow b - \\eta \\cdot \\frac{\\partial \\text{MSE}}{\\partial b}
   \]

   where \( \\eta \) is the **learning rate**.

4. Repeat for multiple **epochs** until the loss converges.

### Gradient Descent Diagram (Conceptual)

- **Step 1**: Initialize \( w, b \) randomly.
- **Step 2**: Compute loss \( \\text{MSE}(w, b) \).
- **Step 3**: Compute gradients \( (\\partial L/\\partial w, \\partial L/\\partial b) \).
- **Step 4**: Update parameters by taking a small step downhill on the loss surface.
- **Step 5**: Repeat until the loss stops decreasing significantly.

---

## Project Structure

```text
linear-regression-from-scratch/
├── data/
│   └── sample_dataset.csv
├── notebooks/
│   └── exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── config/
│   │   └── config.py
│   ├── data/
│   │   └── data_loader.py
│   ├── model/
│   │   └── linear_regression.py
│   ├── training/
│   │   └── trainer.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── utils/
│       ├── visualization.py
│       ├── logger.py
│       └── seed.py
├── tests/
│   └── test_model.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

**Key design idea**: everything lives under `src/`, and the `main.py` script orchestrates configuration, data loading, training, evaluation, and visualization.

---

## Components Overview

- **Model (`src/model/linear_regression.py`)**
  - Implements a `LinearRegression` class: `predict`, `compute_loss`, `compute_gradients`, `update_parameters`, `fit`, `save_model`, `load_model`.
- **Training (`src/training/trainer.py`)**
  - `Trainer` class that runs the gradient descent loop, logs progress, and tracks loss history.
- **Data (`src/data/data_loader.py`)**
  - Loads CSV data with columns `feature` and `target` into NumPy arrays.
  - Provides a simple, reproducible train/test split.
- **Evaluation (`src/evaluation/metrics.py`)**
  - Manual implementations of **MSE**, **MAE**, and **R² score**.
- **Utils (`src/utils/`)**
  - `seed.py`: set global seeds for reproducibility.
  - `logger.py`: configure console + file logging.
  - `visualization.py`: scatter plots, regression line, and loss curve.
- **Config (`src/config/config.py`)**
  - `ExperimentConfig` dataclass for hyperparameters, data paths, artefact locations, and L2 regularization strength.

---

## Installation

1. **Clone the repository**

```bash
git clone https://github.com/<your-username>/linear-regression-from-scratch.git
cd linear-regression-from-scratch
```

2. **Create and activate a virtual environment (recommended)**

```bash
python -m venv .venv
source .venv/bin/activate    # Linux/macOS
# or
.venv\Scripts\activate       # Windows
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

---

## How to Run the Project

### 1. Train and Evaluate the Model

Run with default settings:

```bash
python main.py
```

Specify custom hyperparameters:

```bash
python main.py --epochs 1000 --lr 0.01 --random-seed 123 --test-split 0.2
```

This will:

- load `data/sample_dataset.csv`
- split into train/test sets
- train the linear regression model with gradient descent
- save the trained model to `artifacts/linear_regression_model.npz`
- compute MSE, MAE, and R² on the test set
- save:
  - `artifacts/plots/loss_curve.png`
  - `artifacts/plots/regression_line.png`

Disable plot generation:

```bash
python main.py --no-plots
```

### 2. Prediction via CLI

Once a model is trained and saved, you can predict new values:

```bash
python main.py --model-path artifacts/linear_regression_model.npz --predict 1.0 2.0 3.5
```

This:

- loads the model from `--model-path`
- prints predicted targets for the provided feature values

---

## CLI Options (Summary)

The `main.py` script supports the following arguments:

- `--epochs` (int): number of training epochs (default: from `ExperimentConfig`).
- `--lr` (float): learning rate for gradient descent.
- `--random-seed` (int): seed for reproducibility.
- `--test-split` (float): fraction of data used for testing (0–1).
- `--data-path` (str): path to a CSV dataset.
- `--model-path` (str): path to save or load the `.npz` model file.
- `--config-path` (str): path to a JSON config file to override defaults.
- `--no-plots`: disable saving plots.
- `--predict` (floats): if provided, run prediction mode using a saved model.

Typical commands:

```bash
# Train with defaults
python main.py

# Train with custom hyperparameters and dataset
python main.py --data-path data/my_dataset.csv --epochs 1500 --lr 0.005 --test-split 0.25

# Prediction-only mode with a saved model
python main.py --model-path artifacts/linear_regression_model.npz --predict 1.0 2.0 3.5
```

---

## Using a Custom Dataset

To use your own data:

1. Create a CSV file with **two columns** named exactly:
   - `feature`
   - `target`
2. Save it anywhere in the project (e.g., `data/my_dataset.csv`).
3. Run:

```bash
python main.py --data-path data/my_dataset.csv --epochs 1000 --lr 0.01
```

The code will:

- load the CSV with pandas
- convert to NumPy arrays
- split into train/test sets
- train, evaluate, and (optionally) generate plots, exactly as with the sample dataset.

---

## Configuration File (JSON)

Instead of passing all hyperparameters via the CLI, you can keep them in a small JSON file and pass its path to `--config-path`.

Example `config/experiment.json`:

```json
{
  "learning_rate": 0.01,
  "epochs": 1500,
  "random_seed": 123,
  "test_split": 0.25,
  "data_path": "data/sample_dataset.csv",
  "model_path": "artifacts/linear_regression_model.npz",
  "plots_dir": "artifacts/plots",
  "l2_reg": 0.0
}
```

Run with:

```bash
python main.py --config-path config/experiment.json
```

You can still override any values via CLI flags (for example, `--epochs 2000`).

---

## Using the Model as a Library

You can also import and use the model directly in Python code or a notebook:

```python
import numpy as np

from src.model.linear_regression import LinearRegression, LinearRegressionConfig

x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = 2.0 * x + 1.0

config = LinearRegressionConfig(learning_rate=0.01, epochs=1000)
model = LinearRegression(config=config)
model.fit(x, y)

preds = model.predict(np.array([[6.0], [7.0]]))
print(preds)
```

You can also save and reload the trained model:

```python
model.save_model("artifacts/linear_regression_model.npz")
loaded = LinearRegression.load_model("artifacts/linear_regression_model.npz")
```

---

## Logging and Artifacts

During training, the project produces:

- **Logs**
  - Console logs with epoch and loss values.
  - A log file in `logs/training.log` (created automatically).
- **Model file**
  - `artifacts/linear_regression_model.npz` (configurable via `--model-path`).
- **Plots**
  - `artifacts/plots/loss_curve.png`
  - `artifacts/plots/regression_line.png`

These outputs make it easy to inspect training, reload models, and showcase results in your portfolio.

---

## Notebook Usage

An example notebook is provided at `notebooks/exploration.ipynb`.

To run it:

1. Install Jupyter:

   ```bash
   pip install notebook  # or jupyterlab
   ```

2. Launch Jupyter from the project root:

   ```bash
   jupyter notebook
   ```

3. Open `notebooks/exploration.ipynb` and run all cells.

The notebook:

- loads the default config and sample dataset
- trains the linear regression model
- visualizes the training loss curve
- visualizes the regression line on top of the data

---

## Example Output

After training on the sample dataset (which follows \( y = 2x + 1 \)), you should see logs similar to:

```text
=== Evaluation on test set ===
MSE: 0.000001
MAE: 0.000500
R2:  0.999999
```

The learned parameters \( w \) and \( b \) should be close to:

- \( w \\approx 2.0 \)
- \( b \\approx 1.0 \)

On a very small test set (for example, a single point after splitting), the variance of the targets can be zero; in that edge case, this project defines R² as 0.0 to indicate that the metric is not informative, even though the model may still fit the underlying line very well.

---

## Visualization Examples

- **Data + Regression Line**
  - Scatter plot of the original `feature` vs `target` points.
  - Red line showing the learned model \( y = w x + b \).
- **Training Loss Curve**
  - Line plot of MSE vs epoch.
  - Shows how gradient descent steadily reduces the loss.

Both plots are automatically saved into `artifacts/plots/` when you run `main.py` (unless `--no-plots` is set).

On GitHub, the actual images can be rendered directly in this README:

![Training Loss Curve](artifacts/plots/loss_curve.png)

![Regression Line](artifacts/plots/regression_line.png)

---

## Project Architecture (Diagram)

The high-level architecture is shown below:

```mermaid
flowchart TD
    A[CLI main.py] --> B[Config<br>ExperimentConfig]
    A --> C[Data Loader<br>data_loader.py]
    A --> D[Trainer<br>trainer.py]
    D --> E[Model<br>LinearRegression]
    D --> F[Loss History]
    A --> G[Metrics<br>MSE, MAE, R²]
    A --> H[Visualization<br>Plots]
    A --> I[Logger]

    C --> D
    E --> G
    F --> H
    C --> H
    D --> I
    A --> I
```

---

## Embedding Example Plots in the README

After you run training (for example with `python main.py --epochs 1000 --lr 0.01`), the following images are generated:

- `artifacts/plots/loss_curve.png`
- `artifacts/plots/regression_line.png`

To display them on GitHub (once they are committed to the repository), the README already supports adding image previews like:

```markdown
![Training Loss Curve](artifacts/plots/loss_curve.png)

![Regression Line](artifacts/plots/regression_line.png)
```

These links will render nicely once the PNGs exist in the repo (you can regenerate them any time by re-running `main.py`).

---

## Reproducibility

This project is designed to be **reproducible**:

- `ExperimentConfig` centralizes:
  - `learning_rate`
  - `epochs`
  - `random_seed`
  - `test_split`
  - `data_path`
  - `model_path`
  - `l2_reg`
- `set_global_seed` sets NumPy's random seed.
- Train/test splitting is deterministic given the same seed.
- Model parameters can be saved and reloaded from `.npz` files.

---

## Testing

Unit tests are implemented with **pytest**:

- **`tests/test_model.py`** covers:
  - prediction shape
  - training reduces loss
  - gradients update parameters

Run tests with:

```bash
pytest
```

---

## Future Improvements

Some ideas to extend this project:

- Support **multivariate** linear regression (multiple features).
- Implement different **optimizers** (e.g., SGD, momentum).
- Extend regularization with **L1** and elastic-net style penalties.
- Provide a small configuration file loader for additional formats (e.g. YAML).
- Package the library for installation with `pip`.
- Add more **rich visualizations** and interactive notebooks.

---

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.

