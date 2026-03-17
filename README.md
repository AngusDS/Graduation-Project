# CNN Stock Project

This repository contains:

- A FastAPI backend in `浩宇UI/app`
- A React frontend in `浩宇UI/frontend/my-react-stock-app`
- CNN training, inference, and backtesting scripts

## Run

Backend:

```powershell
cd "浩宇UI"
..\CNN\Scripts\python.exe -m uvicorn app.main:app --reload
```

Frontend:

```powershell
cd "浩宇UI\\frontend\\my-react-stock-app"
npm run dev
```

Main app URL:

- `http://127.0.0.1:8000/`

API health check:

- `http://127.0.0.1:8000/api/health`
