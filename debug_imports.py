
import streamlit as st

st.set_page_config(page_title="Import Diagnostics")
st.title("Career Project Advisor - Diagnostics")

modules = [
    "dotenv",
    "pypdf",
    "ibm_watsonx_ai",
    "scoring",
    "web_research",
]

for module in modules:
    try:
        __import__(module)
        st.success(f"{module} - Imported successfully")
    except Exception as e:
        st.error(f"{module} - FAILED: {e}")
