# Environment Setup Guide

This guide helps you set up the `.env` file for the Simple Local RAG system.

## Steps

1. Copy the example environment file (if `.env.example` exists) or create a new `.env` file in the root directory.

2. Add your OpenAI API key:
   ```env
   OPENAI_API_KEY=sk-your-actual-api-key-here
   ```

3. Optionally customize other settings:
   ```env
   # Backend API Configuration
   API_HOST=0.0.0.0
   API_PORT=8000

   # Frontend Configuration  
   STREAMLIT_SERVER_PORT=8501

   # MCP Server Configuration
   MCP_SERVER_PORT=8001
   ```

## Getting Your OpenAI API Key

1. Go to [OpenAI Platform](https://platform.openai.com/)
2. Sign up or log in
3. Navigate to API Keys section
4. Create a new API key
5. Copy and paste it into your `.env` file

## Important Notes

- Never commit the `.env` file to version control
- The `.gitignore` file is configured to exclude `.env`
- Keep your API key secure and don't share it publicly

