"""BERT Sentiment Analyzer.  Run: streamlit run app.py"""
import streamlit as st

import ui

st.set_page_config(page_title="BERT Sentiment Analyzer", page_icon="🧠", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

navigation = st.navigation([
    st.Page("pages/1_🏠_Home.py", title="Home", icon="🏠", default=True),
    st.Page("pages/2_🧠_Sentiment_Analyzer.py", title="Sentiment Analyzer", icon="🧠"),
    st.Page("pages/3_📂_Batch_Analysis.py", title="Batch Analysis", icon="📂"),
    st.Page("pages/4_📊_Dataset_Explorer.py", title="Dataset Explorer", icon="📊"),
    st.Page("pages/5_🎯_Model_Performance.py", title="Model Performance", icon="🎯"),
    st.Page("pages/6_🔍_Misclassification.py", title="Misclassification", icon="🔍"),
    st.Page("pages/7_📚_About_BERT.py", title="About BERT", icon="📚"),
])
navigation.run()
