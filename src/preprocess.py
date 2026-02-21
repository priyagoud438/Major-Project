import pandas as pd


def preprocess_data(df):
    print("Preprocessing data...")

    # Convert Date to datetime
    # Parse datetimes robustly: allow different formats and coerce unparseable values
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    # Fill missing datetimes by forward-fill then back-fill as a fallback
    df['Date'] = df['Date'].ffill().bfill()

    # Fill other missing values using forward-fill
    df = df.ffill()

    return df