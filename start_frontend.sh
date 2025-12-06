#!/bin/bash
# Script to start the Streamlit frontend

cd "$(dirname "$0")/frontend"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Start Streamlit
streamlit run streamlit_app.py

