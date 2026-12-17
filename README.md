# 履歷健檢與多輪模擬面試系統

7498 生成式 AI：文字與圖像生成的原理與實務（TAICA 聯盟課程）期末專案
11214009 資管系 柯宇哲

## 專案簡介
貼上個人履歷與目標職缺說明，系統透過 LLM 進行語意比對，並以 Pydantic 強制輸出結構化 JSON：

- 綜合適配度評分（0 到 100）
- 核心優勢、關鍵落差與具體修改建議（附改寫範例）
- 能力維度評估（Markdown 表格 + Mermaid 語法）
- 3 到 5 題客製化面試題庫（專業技術、專案深挖、情境）
- 多輪模擬面試：即時評分、修改建議、每題最多 2 輪追問

## 功能流程
1. 在「履歷健檢報告」貼上履歷與職缺說明，按「開始分析」
2. 檢視報告與題庫
3. 切到「模擬面試」，選題、作答，面試官評分並追問
4. 對話與分析結果以 `gr.State` 保存，每個瀏覽器分頁各自獨立

## 專案結構
```
resume-interview-coach/
├── app.py               # 核心程式（Schema、LLM 邏輯、Gradio 介面）
├── requirements.txt
├── demo_colab.ipynb     # Colab 一鍵展示
├── .env.example
├── .gitignore
└── docs/screenshots/    # 展示截圖
```

## 本機執行
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # 填入 GEMINI_API_KEY 或 GROQ_API_KEY
python app.py
```

## Google Colab 執行
1. 開啟 `demo_colab.ipynb`
2. 左側欄「密鑰」新增 `GEMINI_API_KEY`（或 `GROQ_API_KEY`），並開啟「筆記本存取權」
3. 依序執行所有儲存格，使用輸出的 `gradio.live` 連結（期限以 Gradio 輸出的文字為準，目前標示約 1 週）

## 展示截圖
（放置於 `docs/screenshots/`）
