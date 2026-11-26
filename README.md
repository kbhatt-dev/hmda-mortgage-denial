# Predicting Mortgage Application Decisions in Michigan

**INFO-6146 Final Project · TensorFlow and Keras**

This project uses 2024 Home Mortgage Disclosure Act (HMDA) data to predict the recorded outcome of home-purchase mortgage applications in Michigan. I started with a full-batch neural network, tested eight training techniques, and selected the final model using validation results. I evaluated both models on the held-out test set after selecting the final configuration.

## Dataset and preprocessing

The filtered dataset contains **130,185 applications**. I coded originated loans and applications approved but declined by the applicant as **approved (1)**, and denied applications as **denied (0)**. There were 110,553 approvals and 19,632 denials (**15.08%**).

| Split | Records |
| --- | ---: |
| Training | 91,129 |
| Validation | 19,528 |
| Test | 19,528 |

I used a stratified 70/15/15 split with seed 42. The five inputs were loan amount, income, loan type, occupancy type, and construction method. I imputed numerical values with training medians and standardized them. I filled missing categorical values with the most frequent training category and applied one-hot encoding. Fitting preprocessing on the training split produced **11 input features**. Validation and test data used the same fitted transformations.

## Models and experiments

Both models use a 16-unit ReLU hidden layer, a sigmoid output, and binary cross-entropy. The baseline used Adam at 0.001 and trained for 100 epochs with one full batch per epoch. The final model has **209 trainable parameters** and stopped after **87 epochs**.

| Experiment | Configurations | Decision |
| --- | --- | --- |
| Batch size | Full batch, 16, 32, 64 | Keep 32 for its validation denial PR-AUC and fit time relative to size 16 |
| Dropout | Off, 0.1, 0.2, 0.3 | Keep off |
| Batch normalization | Off, On | Keep off |
| Early stopping | Off, patience 3, patience 5 | Keep patience 3, monitor validation loss, and restore the best weights |
| L1 | Off, 0.01, 0.05, 0.1 | Keep off |
| L2 | Off, 0.01, 0.05, 0.1 | Keep off |
| Learning rate | 0.001, 0.005, 0.01 | Keep 0.001 |
| Optimizer | Adam, SGD | Keep Adam |

## Held-out test results

| Model | Accuracy | Denial recall at 0.50 | Denial PR-AUC | Fit time |
| --- | ---: | ---: | ---: | ---: |
| Full-batch baseline | 84.91% | 0.14% | 0.2917 | 10.15 s |
| Final model | 87.24% | 29.00% | 0.5210 | 319.16 s |

Denial PR-AUC summarizes how precision and recall change as the denial cutoff changes. I prioritized it because denials were the minority class. The baseline achieved about 85% accuracy while catching almost none of the denials at the 0.50 cutoff. The final model improved denial PR-AUC and recall, with a longer fit time. Fit times are from the runs used for the final comparison and depend on the runtime.

## Run locally in VS Code

1. Save `requirements.txt` in the repository root. It pins TensorFlow to `2.21.0` and lists pandas, NumPy, scikit-learn, Matplotlib, and ipykernel. From the project root in Windows PowerShell, create a Python 3.12 virtual environment and install the dependencies:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Place the filtered dataset at `data/hmda_2024_michigan_home_purchase.csv`. Use the 2024 Michigan home-purchase records with HMDA action codes 1, 2, and 3. The public source is the [FFIEC HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/).
3. Open `HMDA_Mortgage_Denial.ipynb` in VS Code with the Jupyter extension and select the `.venv` Python kernel. The local dataset path works when the notebook runs from the project root or the `notebooks` folder.
4. Run the notebook from top to bottom. The notebook contains the experiment tables, convergence plots, validation selection, and final train, validation, and test comparison.

### Optional installation from the notebook

To install into the selected notebook kernel, run this in a notebook cell when the working directory is the project root:

```python
%pip install -r requirements.txt
```

If the working directory is the `notebooks` folder, use `%pip install -r ../requirements.txt`. Restart the kernel after installation if prompted.
