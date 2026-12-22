Arabic ABSA — Session 5

Run Arabic_ABSA.ipynb in Jupyter or Kaggle with Python 3.
Dependencies: numpy, pandas, scipy, scikit-learn, joblib, matplotlib, IPython, arabic-reshaper, python-bidi.
Set FULL_NAME and DATA in the first code cell. Keep official CSVs in mlearn/data or set DATA to their directory.
Run all cells. The notebook writes the submission CSV, model bundle, version information and slides to its working directory.
For inference, run the helper definitions, load absa_model.joblib with joblib.load, then call predict_submission(test, bundle).
See Explanation.txt for the project walkthrough.
