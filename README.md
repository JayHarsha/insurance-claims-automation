# Insurance Claims Triage: Hybrid Automation Pipeline

## Project Overview

This project demonstrates a Hybrid Artificial Intelligence architecture designed to automate the Insurance Claims Intake process. It satisfies the requirement of implementing two distinct automation solutions:

1. **Robotic Process Automation (RPA):** Utilized for deterministic tasks, specifically extracting structured data from unstructured PDFs using Regular Expressions and enforcing hard business rules via simulated CRM database validation.
2. **Agentic / Cognitive Automation:** Utilized for subjective, complex decision-making. This layer combines a Tabular Machine Learning model (Random Forest) for mathematical risk scoring with an Agentic Large Language Model (Google Gemini 2.5 Flash) for contextual fraud verification.

## Prerequisites & Setup

Ensure you have Python 3.8+ installed.

1. **Install Dependencies:**
   Navigate to the project directory and install the required packages:
   `pip install -r requirements.txt`

2. **API Configuration:**
   This project uses the Google Gemini API for the Agentic NLP layer. Open the existing `.env` file located in the root directory and replace the placeholder text with your actual API key:
   `GEMINI_API_KEY="your_api_key_here"`

## Execution Instructions

### Step 1: Train the Machine Learning Model

Before running the main pipeline, the Random Forest model must be trained and serialized so the system can perform algorithmic risk scoring.

1. Execute the training script:
   `python train_model.py`
2. Ensure the script successfully outputs `enterprise_fraud_model.pkl` into the `/model` directory.

### Step 2: Launch the Operational Dashboard

The pipeline is orchestrated via a Streamlit UI for observability and control.

1. Launch the dashboard using the Streamlit command:
   `streamlit run dashboard.py`
2. The UI will open in your default web browser (typically at http://localhost:8501).

### Step 3: Run the Hybrid Pipeline

Once the dashboard is running, follow the left-hand sidebar controls:

1. **Click "1. Generate Synthetic Claims":** This will populate the `/data/Inbox` folder with synthetic, unstructured PDF claims containing a mix of valid, fraudulent, and rule-breaking payloads.
2. **Click "3. Run Hybrid AI Pipeline":** This initiates the orchestration engine.

## Architectural Flow

When the pipeline executes, the system automatically routes the synthetic inputs through the following layers:

- **The RPA Layer:** Parses the PDF, checks the mocked CRM, and enforces limits. Exceptions are instantly routed to `/Processed_Manual_Review`.
- **The ML Layer:** Calculates a mathematical fraud probability score and generates a SHAP explainability metric.
- **The Agentic Layer:** If the ML score crosses the risk threshold, the LLM reads the contextual text to confirm or deny the numerical suspicion.

The pipeline will dynamically update the dashboard pie charts in real-time and write a permanent enterprise audit trail to `output/audit_report.csv`. If the Agentic API exceeds its rate limit, the system demonstrates fault tolerance by safely degrading and routing the affected claims to a human adjuster.
