#!/bin/bash
# Script to start the FastAPI backend server

cd "$(dirname "$0")/backend"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Start the server
python -m app.main

