import pandas as pd
import random
import os

def generate_training_data(num_rows=1000):
    print("Generating highly realistic historical training data...")
    data = []
    
    for i in range(num_rows):
        policy_limit = random.choice([1000, 2000, 5000, 10000])
        
        # Introduce Realism: 15% of historical data is marked as "Fraud"
        is_fraud = 1 if random.random() < 0.15 else 0
        
        if is_fraud:
            # Fraud Typology: Pushing the limit and new accounts
            claim_amount = int(policy_limit * random.uniform(0.85, 1.0)) # 85% to 100% of limit
            account_age_days = random.randint(1, 60) # Very new accounts
        else:
            # Normal Typology: Standard distribution
            claim_amount = int(policy_limit * random.uniform(0.1, 0.8)) # 10% to 80% of limit
            account_age_days = random.randint(180, 3650) # Established accounts
            
        # Add a little noise so the ML model has to work for it
        claim_amount = min(claim_amount + random.randint(-50, 50), policy_limit)
        amount_limit_ratio = round(claim_amount / policy_limit, 3)

        data.append({
            "Claim_ID": f"HIST-{10000+i}",
            "Policy_Limit": policy_limit,
            "Claim_Amount": claim_amount,
            "Account_Age_Days": account_age_days,
            "Amount_Limit_Ratio": amount_limit_ratio,
            "Is_Fraud": is_fraud
        })

    df = pd.DataFrame(data)
    df.to_csv("data/historical_claims_training.csv", index=False)
    print(f"Generated {num_rows} rows in 'data/historical_claims_training.csv'")
    print(f"   -> Fraudulent claims: {df['Is_Fraud'].sum()}")
    print(f"   -> Legitimate claims: {num_rows - df['Is_Fraud'].sum()}")

if __name__ == "__main__":
    generate_training_data()