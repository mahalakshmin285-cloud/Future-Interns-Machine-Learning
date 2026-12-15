
import joblib

from config import (
    CATEGORY_MODEL_PATH,
    PRIORITY_MODEL_PATH
)


def predict_ticket():

    # Check whether trained models exist
    if not CATEGORY_MODEL_PATH.exists():
        print("Category model not found. Train the models first.")
        return

    if not PRIORITY_MODEL_PATH.exists():
        print("Priority model not found. Train the models first.")
        return

    # Load trained models
    category_model = joblib.load(CATEGORY_MODEL_PATH)
    priority_model = joblib.load(PRIORITY_MODEL_PATH)

    print("\n===================================")
    print(" SUPPORT TICKET CLASSIFICATION")
    print("===================================")

    ticket = input("\nEnter customer ticket description: ")

    if not ticket.strip():
        print("Please enter a valid ticket description.")
        return

    # Predict category and priority
    category = category_model.predict([ticket])[0]
    priority = priority_model.predict([ticket])[0]

    print("\n========== PREDICTION RESULT ==========")
    print("Ticket Category:", category)
    print("Ticket Priority:", priority)
    print("=======================================")


if __name__ == "__main__":
    predict_ticket()
