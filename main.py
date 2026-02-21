import sys
import logging

# Check for required third-party packages before importing project modules
missing = []
try:
    import pandas as pd
except ModuleNotFoundError:
    missing.append('pandas')
try:
    import sklearn  # noqa: F401
except ModuleNotFoundError:
    missing.append('scikit-learn')

if missing:
    print("Missing required packages:", ", ".join(missing))
    print("Install them with: python -m pip install -r requirements.txt")
    sys.exit(1)


def load_data(path):
    print("Loading dataset...")
    return pd.read_csv(path)

import importlib

preprocess_mod = importlib.import_module('src.preprocess')
preprocess_data = getattr(preprocess_mod, 'preprocess_data', None)

eda_mod = importlib.import_module('src.eda')
perform_eda = getattr(eda_mod, 'perform_eda', None)

classification_mod = importlib.import_module('src.classification')
run_classification = getattr(classification_mod, 'run_classification', None)

forecasting_mod = importlib.import_module('src.forecasting')
run_forecasting = getattr(forecasting_mod, 'run_forecasting', None)

anomaly_mod = importlib.import_module('src.anomaly')
detect_anomalies = getattr(anomaly_mod, 'detect_anomalies', None)

DATA_PATH = r"D:\Major Project\data\Personal_Finance_Data.csv"

def main():
    try:
        logging.basicConfig(stream=sys.stdout, level=logging.INFO, format='%(message)s')
        logging.info("=" * 50)
        logging.info("Personal Finance Analysis Pipeline")
        logging.info("=" * 50)
        
        df = load_data(DATA_PATH)
        logging.info(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")
        
        df = preprocess_data(df)
        logging.info(f"Data preprocessed\n")
        perform_eda(df)

        if callable(run_classification):
            run_classification(df)
        else:
            logging.info('Skipping classification: function not available')

        if callable(run_forecasting):
            run_forecasting(df)
        else:
            logging.info('Skipping forecasting: function not available')

        if callable(detect_anomalies):
            detect_anomalies(df)
        else:
            logging.info('Skipping anomaly detection: function not available')
        
        logging.info("\n" + "=" * 50)
        logging.info("Analysis Complete!")
        logging.info("=" * 50)
        
    except Exception as e:
        logging.exception(f"Error occurred: {str(e)}")

if __name__ == "__main__":
    main()