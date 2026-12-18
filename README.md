# How to Run

1. Install dependencies: `.\setup.ps1`
2. Backend: `.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload` — API docs: http://127.0.0.1:8000/docs
3. Frontend: `npm --prefix frontend run dev` — http://localhost:5173