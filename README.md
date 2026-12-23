# Research Workbook: privacy-utility trade-off of differentially private synthetic tabular data

MSc research (University of Sri Jayewardenepura). Question: how much utility do CTGAN and TVAE synthetic data lose when trained with differential privacy (DP-SGD), and does the formal privacy guarantee show up in an empirical membership inference attack? Case study: credit-card fraud detection (ULB dataset, 0.17% fraud).

## Status
- Done: data preparation and leak-free splits, real-data baseline, evaluation harness (fidelity and TSTR), CPU debug runs of CTGAN and TVAE.
- Next: real GPU runs of the non-private CTGAN and TVAE, then DP-SGD versions, then the membership inference attack.
- See `decisions.md` for design choices and `experiment_log.md` for results.

## Layout
- `code/week1_data_split.py` removes duplicates, makes the stratified 50/30/20 split and a first baseline.
- `code/week2_nondp_baseline.py` trains a non-private CTGAN or TVAE and scores fidelity and TSTR. With `--real-baseline` it only trains on real data.
- Data and run outputs are not committed (see `.gitignore`).

## Reproduce
1. Python 3.13 and a virtual environment. Install: `pip install scikit-learn pandas numpy scipy xgboost sdv`. For a GPU, install a CUDA build of PyTorch first.
2. Download `creditcard.csv` from Kaggle (mlg-ulb/creditcardfraud) into `dataset/`.
3. `python code/week1_data_split.py --csv dataset/creditcard.csv --out code/splits`
4. `python code/week2_nondp_baseline.py --splits code/splits --real-baseline --out code/runs`
5. `python code/week2_nondp_baseline.py --splits code/splits --model ctgan --epochs 5 --out code/runs`

## Data
The dataset is not redistributed here. Download it from Kaggle and check its licence.
