import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(funcName)s] - %(message)s')
logger = logging.getLogger(__name__)

def train_and_save_model():
    logger.info("--- Starting Offline Model Training ---")
    
    # 1. Load the historical data
    df = pd.read_csv("data/historical_claims_training.csv")
    features = ['Policy_Limit', 'Claim_Amount', 'Account_Age_Days', 'Amount_Limit_Ratio']
    X = df[features]
    y = df['Is_Fraud']
    
    # 2. Train the model
    logger.info("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # 3. Save (Serialize) the trained model to disk
    model_filename = "model/enterprise_fraud_model.pkl"
    joblib.dump(model, model_filename)
    logger.info(f"Model successfully trained and saved as {model_filename}")

if __name__ == "__main__":
    train_and_save_model()