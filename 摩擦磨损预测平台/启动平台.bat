@echo off
cd /d "%~dp0"
python -m pip install streamlit pandas numpy scikit-learn openpyxl joblib
python -m streamlit run app.py
pause

