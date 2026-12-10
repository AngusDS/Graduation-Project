# 智投對話家 · Conversational Stock Analysis for Taiwan Equities

*Graduation project, Soochow University*

Enter a Taiwan stock code such as `2330` to explore two questions in one conversation: **What does the recent price chart suggest, and how does that signal fit the broader picture?** The project pairs a convolutional neural network (CNN) that reads stock charts with a conversational workflow that brings together technical indicators, institutional trading activity, company fundamentals, and news. The React interface displays the chart, the model’s directional prediction, and the written analysis together so the user can ask a follow-up question.

## Example prediction

<img src="docs/images/2344-prediction.webp" alt="Stock 2344 prediction card showing a bullish classification, 54.24% confidence, and the seven-day input chart" width="460">

For Taiwan stock `2344`, the CNN classified the five-day outlook as bullish with 54.24% confidence. The chart shows the seven trading days used as input.

The `2344 MACD` query also displays two technical analysis charts. The upper chart shows price movements as candlesticks with 5-, 10-, and 20-day moving averages. The lower chart shows the MACD line, signal line, and histogram for inspecting price momentum.

<img src="docs/images/2344-candlestick-macd.webp" alt="Stock 2344 candlestick chart with moving averages above the MACD line, signal line, and histogram" width="600">

## From ticker to analysis

![System architecture showing the CNN prediction and n8n analysis paths returning to the React chat interface](docs/images/stock-analysis-architecture.png)

| Component | Role in the project | Where to look |
| --- | --- | --- |
| React interface | Accepts stock codes and follow-up questions. Combines the CNN result and the workflow response in the chat. | [Chat interface](浩宇UI/frontend/my-react-stock-app/src/App.tsx) |
| FastAPI and PyTorch | Fetch price and volume data, render the latest seven trading days as a chart, and classify the trend over the following five trading days as up or down. The API returns the direction, the model’s confidence in that class, and optionally the chart image. | [API and chart generation](浩宇UI/app/main.py) · [CNN architecture](浩宇UI/app/model_def.py) · [Model weights and normalization parameters](浩宇UI/models/) |
| n8n workflow | In the full project, n8n coordinates financial data and news, Gemini generates the written analysis, and Supabase stores context for follow-up questions. | This repository includes the FastAPI proxy. The workflow and its node configurations are maintained separately. |

## Explore the CNN

The same image-based approach appears at three stages: [training the classifier](CNN_current_use_for_color.py), [running inference for one stock](predict_stock%20預測單股.py), and [evaluating predictions](回測roc%20混淆.py). The saved [confusion matrix](回測結果圖表_前100檔/confusion_matrix.png) and [ROC curve](回測結果圖表_前100檔/roc_curve.png) show the evaluation results. The confidence shown for an individual prediction is the model’s score for its selected class, not a historical accuracy figure.

## Run locally on Windows

From the repository root, install the dependencies and build the React interface. FastAPI serves the generated `dist/` directory at startup.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Push-Location "浩宇UI/frontend/my-react-stock-app"
npm ci
npm run build
Pop-Location

.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir "浩宇UI" --reload
```

Open the [web interface](http://127.0.0.1:8000/) or check [API health](http://127.0.0.1:8000/api/health). To try the CNN independently of n8n, request a [seven-day chart prediction for 2330](http://127.0.0.1:8000/api/generate?ticker=2330&window=7&return_chart=false). This example fetches market data and omits the encoded PNG from the response for readability.

For the full chat experience, run the external n8n workflow and set `N8N_WEBHOOK_URL` in [the FastAPI backend](浩宇UI/app/main.py) to its active webhook address. For frontend development, run `npm run dev` from `浩宇UI/frontend/my-react-stock-app` with the API running on port 8000.
