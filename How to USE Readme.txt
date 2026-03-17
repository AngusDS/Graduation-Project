使用指南（前後端）

後端（FastAPI）
1) 安裝 Python 3.10 以上。
2) 可選：在專案根目錄建立虛擬環境並啟用：
   Windows: python -m venv .venv && .\.venv\Scripts\activate
   macOS/Linux: python -m venv .venv && source .venv/bin/activate
3) 安裝依賴：pip install -r requirements.txt
4) 啟動服務（在浩宇UI/app）：uvicorn main:app --host 0.0.0.0 --port 8000
   如果 main.py 已內建啟動邏輯，也可用：python main.py

前端（React）
1) 進入前端：cd 浩宇UI/frontend/my-react-stock-app
2) 安裝套件（首次或變更依賴時）：npm install
3) 開發模式：npm run dev
4) 重新打包正式版：npm run build（輸出在 dist/）
5) 發佈靜態檔：將 dist/ 內檔案用任意靜態伺服器提供，例如在 dist 目錄內：
   python -m http.server 4173

檢查 API 連線
- 前端呼叫的 API 網址需指向後端埠口（預設 http://localhost:8000，或依部署調整）。
- 部署後可用瀏覽器或 curl 確認健康檢查/推論端點回應正常。
