import streamlit as st
import pandas as pd
import plotly.express as px
import subprocess
import os

# Directly import your pipeline logic so it stays in RAM (Fixes the 50-second cold start delay)
from main_pipeline import run_enterprise_pipeline 

# Ensure directories exist so the app doesn't crash on first boot
os.makedirs("data/Inbox", exist_ok=True)
os.makedirs("output", exist_ok=True)

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Claims Intelligence Hub", page_icon="🛡️", layout="wide")
st.title("🛡️ Enterprise Claims Intelligence Hub")
st.markdown("Human-in-the-Loop Interface for the Hybrid AI Automation Pipeline.")

# ==========================================
# SIDEBAR: ACTIVE PIPELINE CONTROLS
# ==========================================
st.sidebar.header("⚙️ Pipeline Controls")

# 1. Button to Generate Synthetic PDFs
if st.sidebar.button("1. Generate Synthetic Claims"):
    with st.spinner("Generating test PDFs in background..."):
        # This triggers your existing generate_pdfs.py file via command line
        subprocess.run(["python", "generate_pdfs.py"])
    st.sidebar.success("✅ PDFs added to data/Inbox!")

# 2. File Uploader for Custom PDFs
st.sidebar.markdown("---")
st.sidebar.markdown("**2. Upload Custom Claim (PDF)**")
uploaded_file = st.sidebar.file_uploader("Upload a manual PDF into the queue", type="pdf", label_visibility="collapsed")
if uploaded_file is not None:
    file_path = os.path.join("data/Inbox", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success(f"✅ Uploaded '{uploaded_file.name}' to Inbox!")

# 3. Button to Run the Hybrid AI Pipeline
st.sidebar.markdown("---")
if st.sidebar.button("▶️ 3. Run Hybrid AI Pipeline", type="primary"):
    with st.spinner("Executing RPA & AI Models. Please wait..."):
        # Calls the function directly in RAM instead of booting a new CLI process!
        run_enterprise_pipeline()
    st.sidebar.success("✅ Pipeline Execution Complete!")
    # Forces the dashboard to reload so the new data appears in the table
    st.rerun()

# ==========================================
# MAIN DASHBOARD: OBSERVABILITY & TRIAGE
# ==========================================
# Cache the data loading, but allow it to refresh quickly
@st.cache_data(ttl=2) 
def load_data():
    try:
        df = pd.read_csv("output/audit_report.csv")
        # Normalizes the capitalization bug so we only get one "Manual Review" category
        df['Final_Decision'] = df['Final_Decision'].replace('MANUAL_REVIEW', 'Manual Review')
        return df
    except FileNotFoundError:
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.info("👋 Welcome! The audit log is currently empty. Use the sidebar controls to generate claims and run the pipeline.")
else:
    # --- FILTERING ---
    st.subheader("Filter Processed Claims")
    
    # Extract unique categories dynamically from the CSV
    decisions = df["Final_Decision"].unique().tolist()
    
    # The dropdown/multiselect viewing tool
    selected_decisions = st.multiselect(
        "Select Routing Category to view:", 
        options=decisions, 
        default=decisions
    )
    
    # Apply the filter
    filtered_df = df[df["Final_Decision"].isin(selected_decisions)]
    
    # --- KPIs ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Claims Shown", len(filtered_df))
    c2.metric("Auto-Approved", len(filtered_df[filtered_df['Final_Decision'] == 'Auto-Approve']))
    c3.metric("Investigated (Fraud Flag)", len(filtered_df[filtered_df['Final_Decision'] == 'Investigate']))
    c4.metric("Manual Review (RPA Block)", len(filtered_df[filtered_df['Final_Decision'] == 'Manual Review']))

    st.divider()

    # --- MIDDLE ROW: ANALYTICS (Restored!) ---
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Automation Routing Breakdown")
        if not filtered_df.empty:
            fig_pie = px.pie(
                filtered_df, 
                names="Final_Decision", 
                hole=0.4,
                color="Final_Decision",
                color_discrete_map={
                    "Auto-Approve": "#28a745", 
                    "Investigate": "#dc3545", 
                    "Manual Review": "#ffc107"
                }
            )
            # Applied width="stretch" to fix terminal warning
            st.plotly_chart(fig_pie, width="stretch")

    with chart_col2:
        st.markdown("#### Top Mathematical Risk Drivers (SHAP)")
        # Filter out the N/A values so the chart only shows actual ML drivers
        if "SHAP_Algorithmic_Explanation" in filtered_df.columns:
            shap_df = filtered_df[filtered_df["SHAP_Algorithmic_Explanation"] != "N/A"]
            
            if not shap_df.empty:
                driver_counts = shap_df["SHAP_Algorithmic_Explanation"].value_counts().reset_index()
                driver_counts.columns = ['SHAP Explanation', 'Frequency']
                
                fig_bar = px.bar(
                    driver_counts, 
                    x='Frequency', 
                    y='SHAP Explanation', 
                    orientation='h',
                    color_discrete_sequence=['#007bff']
                )
                fig_bar.update_layout(yaxis={'categoryorder':'total ascending'})
                # Applied width="stretch" to fix terminal warning
                st.plotly_chart(fig_bar, width="stretch")
            else:
                st.info("No Algorithmic Risk Data available for current filter.")

    st.divider()
    
    # --- AUDIT TABLE ---
    st.markdown("#### Audit Log Viewer")
    st.markdown("Full transparency into Algorithmic (Math) and Agentic (Cognitive) AI decisioning.")
    
    # Applied width="stretch" to fix terminal warning
    st.dataframe(
        filtered_df[['Timestamp', 'Filename', 'Final_Decision', 'ML_Risk_Score', 'SHAP_Algorithmic_Explanation', 'Agentic_NLP_Explanation']],
        width="stretch",
        hide_index=True
    )