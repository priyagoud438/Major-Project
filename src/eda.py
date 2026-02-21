def perform_eda(df):
    print("Performing EDA...")

    print("\nDataset Info:")
    df.info()

    print("\nSummary Statistics:")
    print(df.describe(include='all'))