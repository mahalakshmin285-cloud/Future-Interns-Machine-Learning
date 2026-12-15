
from data_preprocessing import preprocess_data
from eda import perform_eda
from model_training import train_model
from future_forecasting import forecast_future_sales
from business_insights import generate_business_insights

print("====================================")
print("WALMART SALES FORECASTING PROJECT")
print("====================================")

# Step 1: Data preprocessing
preprocess_data()

# Step 2: Exploratory data analysis
perform_eda()

# Step 3: Model training and evaluation
train_model()

# Step 4: Future sales forecasting
forecast_future_sales()

# Step 5: Business insights
generate_business_insights()

print("\n====================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("Check the outputs folder.")
print("====================================")
