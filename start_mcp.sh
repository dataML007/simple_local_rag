#!/bin/bash
# Script to start the MCP server

cd "$(dirname "$0")/mcp"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Start the MCP server
python server.py

