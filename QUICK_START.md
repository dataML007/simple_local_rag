# Quick Start Guide

Get the Simple Local RAG system up and running in minutes!

## Prerequisites Check

- [ ] Python 3.9+ installed
- [ ] UV package manager installed
- [ ] OpenAI API key obtained

## Setup Steps

### 1. Install Dependencies

**Backend:**
```bash
cd backend
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e .
cd ..
```

**Frontend:**
```bash
cd frontend
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
cd ..
```

**MCP Server (optional):**
```bash
cd mcp
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e .
cd ..
```

### 2. Configure Environment

Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_api_key_here
API_HOST=0.0.0.0
API_PORT=8000
STREAMLIT_SERVER_PORT=8501
MCP_SERVER_PORT=8001
```

### 3. Start Services

**Terminal 1 - Backend:**
```bash
./start_backend.sh
# Or manually:
cd backend
source .venv/bin/activate
python -m app.main
```

**Terminal 2 - Frontend:**
```bash
./start_frontend.sh
# Or manually:
cd frontend
source .venv/bin/activate
streamlit run streamlit_app.py
```

**Terminal 3 - MCP Server (optional):**
```bash
./start_mcp.sh
# Or manually:
cd mcp
source .venv/bin/activate
python server.py
```

### 4. Access the Application

- **Frontend UI**: Open http://localhost:8501 in your browser
- **Backend API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **MCP Server**: http://localhost:8001

## First Steps

1. Open the Streamlit UI (http://localhost:8501)
2. Upload a PDF document using the sidebar
3. Wait for indexing to complete
4. Start asking questions in the chat interface!

## Troubleshooting

**Port already in use:**
- Change ports in `.env` file or stop conflicting services

**OpenAI API errors:**
- Verify your API key in `.env`
- Check your OpenAI account has credits

**Import errors:**
- Make sure virtual environments are activated
- Verify all dependencies are installed with `uv pip list`

**FAISS errors:**
- Ensure numpy is installed correctly
- Try reinstalling: `uv pip install --force-reinstall faiss-cpu`

