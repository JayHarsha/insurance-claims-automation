"""
Enterprise Insurance Fraud Detection Pipeline
Architecture: Hybrid AI (RPA + Tabular ML/SHAP + Agentic LLM)
Description: Automates the ingestion, enrichment, mathematical scoring, 
and cognitive review of insurance claims.
"""

import os
import shutil
import re
import json
import logging
import random
import csv
from datetime import datetime
from typing import Dict, Any, Optional

import pandas as pd
import shap
import joblib
import google.generativeai as genai
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# ==========================================
# ENTERPRISE SETUP: LOGGING & CONFIGURATION
# ==========================================
# Establish dual-logging: to console for monitoring, to file for compliance auditing.
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - [%(funcName)s] - %(message)s',
    handlers=[
        logging.FileHandler("output/audit_logs.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Centralized configuration routing to specific sub-directories
CONFIG = {
    "directories": {
        "inbox": "data/Inbox", 
        "approved": "output/Processed_Approved", 
        "manual_review": "output/Processed_Manual_Review", 
        "investigate": "output/Processed_Investigate", 
        "exceptions": "output/Processed_Exceptions"
    },
    "ml_threshold": 0.40 # Threshold to trigger Agentic LLM review (40%)
}

# Secure initialization of Cognitive API
load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")
USE_API = False
if api_key and api_key.strip() != "your_actual_api_key_goes_here":
    try:
        genai.configure(api_key=api_key)
        USE_API = True
    except Exception as e:
        logger.error(f"Failed to initialize API: {e}")


# ==========================================
# SOLUTION 1: RPA LAYER (Deterministic Automation)
# ==========================================
class RPABot:
    """Handles deterministic automation, data ingestion, and business rule enforcement."""

    @staticmethod
    def _mock_crm_database_lookup(policy_id: str) -> Dict[str, Any]:
        """
        Simulates an API call to a core CRM system for data enrichment.
        
        Args:
            policy_id (str): The extracted policy ID to query.
            
        Returns:
            Dict[str, Any]: Customer background data to append to the claim payload.
        """
        logger.info(f"  [RPA] Querying core CRM system for Policy {policy_id}...")
        return {
            "account_status": random.choices(["Active", "Frozen"], weights=[0.95, 0.05])[0],
            "account_age_days": random.choice([15, 120, 300, 800]),
            "prior_claims_count": random.choice([0, 0, 1, 3])
        }

    @staticmethod
    def process_document(filepath: str) -> Dict[str, Any]:
        """
        Executes the Master RPA Sequence: Ingestion -> Extraction -> Enrichment -> Validation.
        
        Args:
            filepath (str): Path to the physical PDF document.
            
        Returns:
            Dict[str, Any]: Status of the RPA process and the structured data payload if successful.
        """
        try:
            # 1. INGESTION & EXTRACTION (OCR & Regex)
            logger.info(f"[RPA SEQUENCE START] Opening document: {filepath}")
            raw_text = "".join([page.extract_text() for page in PdfReader(filepath).pages])
            
            policy_id = re.search(r"Policy Number:\s*(POL-\d+)", raw_text).group(1)
            limit = int(re.search(r"Policy Limit:\s*EUR\s*(\d+)", raw_text).group(1))
            amount = int(re.search(r"Claim Amount \(Estimated\):\s*EUR\s*(\d+)", raw_text).group(1))
            desc = re.search(r"Description of Incident:\s*(.*?)(?=Claim Amount \(Estimated\):)", raw_text, re.DOTALL).group(1).strip().replace('\n', ' ')
            
            # 2. FORMAT VALIDATION
            if amount <= 0 or limit <= 0:
                logger.warning(f"  [RPA] Format Error: Invalid numerical values detected in {policy_id}.")
                return {"status": "FAILED", "reason": "Invalid numerical formats."}

            # 3. DATA ENRICHMENT
            crm_data = RPABot._mock_crm_database_lookup(policy_id)
            
            # 4. DETERMINISTIC BUSINESS RULES (Hard Stops)
            if crm_data["account_status"] == "Frozen":
                logger.warning(f"  [RPA] Business Rule: Account {policy_id} is frozen in CRM. Auto-Rejecting.")
                return {"status": "REJECTED", "reason": "CRM Account Frozen"}
                
            if amount > limit:
                logger.warning(f"  [RPA] Business Rule: Claim amount (€{amount}) exceeds Policy Limit (€{limit}).")
                return {"status": "MANUAL_REVIEW", "reason": "Amount Exceeds Limit"}

            logger.info(f"  [RPA] All deterministic checks passed. Structuring payload for AI.")
            
            # 5. PAYLOAD STRUCTURING
            return {
                "status": "PASS_TO_AI",
                "payload": {
                    "policy_id": policy_id, 
                    "limit": limit, 
                    "amount": amount, 
                    "description": desc, 
                    "account_age": crm_data["account_age_days"],
                    "prior_claims": crm_data["prior_claims_count"]
                }
            }
            
        except AttributeError as e:
            logger.error(f"  [RPA] Regex Extraction failed for {filepath}. Template mismatch. {e}")
            return {"status": "FAILED", "reason": "Template mismatch / OCR Failure"}
        except Exception as e:
            logger.error(f"  [RPA] System fault on {filepath}: {e}")
            return {"status": "FAILED", "reason": "System fault"}


# ==========================================
# SOLUTION 2A: MACHINE LEARNING & SHAP (Algorithmic XAI)
# ==========================================
class MachineLearningScorer:
    """Loads a pre-trained ML model to perform mathematical inference and SHAP explainability."""

    def __init__(self, model_path="model/enterprise_fraud_model.pkl"):
        self.features = ['Policy_Limit', 'Claim_Amount', 'Account_Age_Days', 'Amount_Limit_Ratio']
        try:
            logger.info(f"Loading pre-trained model from {model_path}...")
            # Separation of Concerns: Model is trained elsewhere and loaded here for rapid inference
            self.model = joblib.load(model_path)
            self.explainer = shap.TreeExplainer(self.model)
        except FileNotFoundError:
            logger.error(f"CRITICAL ERROR: Pre-trained model '{model_path}' not found.")
            logger.error("Please run 'train_model.py' first.")
            exit(1)

    def analyze_claim(self, limit: int, amount: int, account_age: int) -> Dict[str, Any]:
        """
        Scores the numerical payload and mathematically isolates the highest risk factor.
        
        Args:
            limit (int): Total policy limit.
            amount (int): Claimed amount.
            account_age (int): Days since account creation.
            
        Returns:
            Dict[str, Any]: Fraud probability and the translated SHAP algorithmic explanation.
        """
        ratio = round(amount / limit, 3)
        X_instance = pd.DataFrame([[limit, amount, account_age, ratio]], columns=self.features)
        
        # Calculate Fraud Probability
        fraud_prob = self.model.predict_proba(X_instance)[0][1] * 100 
        
        # Calculate SHAP Explainability (Algorithmic XAI)
        shap_values = self.explainer.shap_values(X_instance)
        
        # Flatten SHAP arrays to support cross-version library compatibility
        if isinstance(shap_values, list):
            shap_impacts = shap_values[1][0]
        else:
            if len(shap_values.shape) == 3:
                shap_impacts = shap_values[0, :, 1]
            else:
                shap_impacts = shap_values[0]
                
        # Force numpy values to standard floats to avoid array comparison ValueErrors
        shap_impacts = [float(val) for val in shap_impacts]
        
        # Identify the feature that contributed the highest mathematical risk
        feature_contributions = dict(zip(self.features, shap_impacts))
        top_risk_feature = max(feature_contributions, key=feature_contributions.get)
        
        return {
            "ml_fraud_probability": round(fraud_prob, 2),
            "top_risk_feature": top_risk_feature,
            "shap_explanation": f"SHAP determined '{top_risk_feature}' was the primary numerical driver."
        }


# ==========================================
# SOLUTION 2B: AGENTIC AI (Cognitive NLP Layer)
# ==========================================
class AgenticFraudAnalyzer:
    """Utilizes Large Language Models for unstructured contextual verification."""

    @staticmethod
    def analyze_text(description: str, ml_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Acts as a Senior Adjuster, verifying the ML's mathematical suspicion against the human text.
        
        Args:
            description (str): The raw incident description from the claimant.
            ml_data (Dict): The probability score and SHAP reasoning from the Random Forest.
            
        Returns:
            Dict[str, Any]: Agentic decision and contextual reasoning.
        """
        if not USE_API:
            # Graceful Degradation: Fails over safely if network drops or quota exceeded
            return {"decision": "Manual Review", "reasoning": "API Offline. Graceful fallback activated."}

        try:
            logger.info("Calling LLM to verify Machine Learning suspicion against text...")
            model = genai.GenerativeModel('gemini-2.5-flash')

            # Hybrid Prompt Injection: Feeding the ML state to the Cognitive layer
            prompt = f"""
            You are a Senior Fraud Investigator. A Machine Learning model flagged this claim.
            ML Probability of Fraud: {ml_data['ml_fraud_probability']}%
            ML SHAP Reason: {ml_data['shap_explanation']}
            
            Read the claimant's unstructured incident description: "{description}"
            
            Does the text context confirm the machine's numerical suspicion?
            Return ONLY a raw JSON object with no formatting:
            "decision": "Investigate" or "Auto-Approve",
            "reasoning": 1-sentence explaining your synthesis of the ML data and the text context.
            """
            response = model.generate_content(prompt)
            clean_json = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(clean_json)
        except Exception as e:
            logger.error(f"Agentic API Failed: {e}")
            return {"decision": "Manual Review", "reasoning": "Agentic Analysis Failed. Routed to human."}


# ==========================================
# ORCHESTRATOR (The Master Pipeline Loop)
# ==========================================
def run_enterprise_pipeline():
    """Manages state, invokes modules chronologically, and maintains the compliance audit trail."""
    
    # Verify environment
    for dir_name in CONFIG["directories"].values(): 
        os.makedirs(dir_name, exist_ok=True)
    
    # 1. Initialize ML System
    ml_system = MachineLearningScorer()
    audit_trail = []
    inbox_path = CONFIG["directories"]["inbox"]
    
    if not os.path.exists(inbox_path) or not os.listdir(inbox_path):
        logger.info("Inbox is empty. No claims to process.")
        return

    # Process each PDF in the Inbox
    for filename in os.listdir(inbox_path):
        if not filename.endswith('.pdf'): continue
        filepath = os.path.join(inbox_path, filename)
        logger.info(f"\n--- Processing: {filename} ---")
        
        # State variables for audit logging
        ml_results = None
        agent_result = None
        
        # 2. RPA EXTRACTION & VALIDATION PHASE
        rpa_result = RPABot.process_document(filepath)
        
        if rpa_result["status"] == "FAILED":
            final_decision = "FAILED"
            dest = CONFIG["directories"]["exceptions"]
        elif rpa_result["status"] in ["REJECTED", "MANUAL_REVIEW"]:
            final_decision = rpa_result["status"]
            dest = CONFIG["directories"]["manual_review"]
        else:
            # If it passed RPA deterministic checks, proceed to AI Layers
            data = rpa_result["payload"]
            
            # 3. AI PHASE 1: Tabular ML + SHAP
            ml_results = ml_system.analyze_claim(data['limit'], data['amount'], data['account_age'])
            logger.info(f"ML Score: {ml_results['ml_fraud_probability']}% | SHAP Driver: {ml_results['top_risk_feature']}")
            
            # 4. AI PHASE 2: Agentic Hand-off
            if ml_results['ml_fraud_probability'] > (CONFIG['ml_threshold'] * 100):
                agent_result = AgenticFraudAnalyzer.analyze_text(data['description'], ml_results)
                final_decision = agent_result.get('decision', 'Manual Review')
            else:
                final_decision = "Auto-Approve"
                
            # Define destination based on AI logic
            dest = CONFIG["directories"]["investigate"] if final_decision == "Investigate" else CONFIG["directories"]["approved"]
            if final_decision == "Manual Review": dest = CONFIG["directories"]["manual_review"]

        # 5. RPA ROUTING PHASE (State Management)
        # Physically move the file out of the inbox to prevent double-processing
        shutil.move(filepath, os.path.join(dest, filename))
        logger.info(f"Final Decision: {final_decision} -> Moved to {dest}")
        
        # 6. COMPLIANCE AUDIT (Lineage Tracking)
        # Split explanations into specific columns to explicitly demonstrate the Hybrid architecture
        audit_trail.append({
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Filename": filename, 
            "Policy_ID": "UNKNOWN" if rpa_result["status"] == "FAILED" else rpa_result.get("payload", {}).get("policy_id", "N/A"),
            "Final_Decision": final_decision, 
            "ML_Risk_Score": f"{ml_results['ml_fraud_probability']}%" if ml_results else "N/A", 
            "SHAP_Algorithmic_Explanation": ml_results['shap_explanation'] if ml_results else "N/A",
            "Agentic_NLP_Explanation": agent_result.get('reasoning', 'No reasoning provided.') if agent_result else "N/A (Bypassed or Blocked)"
        })

    # Save to CSV log
    if audit_trail:
        csv_filename = "output/audit_report.csv"
        file_exists = os.path.isfile(csv_filename)
        with open(csv_filename, mode='a' if file_exists else 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=audit_trail[0].keys())
            if not file_exists:
                writer.writeheader()
            writer.writerows(audit_trail)
        logger.info(f"\nTransaction log updated: {csv_filename}")

    logger.info("=== PIPELINE EXECUTION COMPLETE ===")

if __name__ == "__main__":
    run_enterprise_pipeline()