
from data_preprocessing import preprocess_data
from eda import perform_eda
from model_training import train_all_models


def main():

    print("======================================")
    print(" SUPPORT TICKET CLASSIFICATION SYSTEM")
    print("======================================")

    # Step 1: Data preprocessing
    print("\nSTEP 1: DATA PREPROCESSING")
    preprocess_data()

    # Step 2: Exploratory Data Analysis
    print("\nSTEP 2: EXPLORATORY DATA ANALYSIS")
    perform_eda()

    # Step 3: Model training and evaluation
    print("\nSTEP 3: MODEL TRAINING")
    train_all_models()

    print("\n======================================")
    print(" PROJECT COMPLETED SUCCESSFULLY!")
    print("======================================")
    print("Check the outputs folder for results.")


if __name__ == "__main__":
    main()
