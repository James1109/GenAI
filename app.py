"""
履歷健檢與多輪模擬面試系統
7498 生成式 AI：文字與圖像生成的原理與實務 期末專案
11214009 資管系 柯宇哲

結構：
  第二步  Pydantic 資料模型
  第三步  核心後端邏輯（金鑰讀取、LLM 呼叫、履歷分析、模擬面試）
  第四步  Gradio 介面

本機執行：  python app.py
Colab 執行：from app import build_demo; build_demo().queue().launch(share=True)
"""
import html
import os
import json
from typing import Literal

import gradio as gr
from pydantic import BaseModel, Field, ValidationError

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# =====================================================================
# 第二步：Pydantic 資料模型
# =====================================================================
class StrengthItem(BaseModel):
    title: str = Field(description="優勢標題，12 字以內")
    evidence: str = Field(description="履歷中支持此優勢的具體內容")
    jd_match: str = Field(description="對應到職缺說明中的哪一項要求")


class GapItem(BaseModel):
    missing: str = Field(description="缺少的技能、經驗或關鍵字")
    reason: str = Field(description="為什麼這對目標職缺重要")
    suggestion: str = Field(description="具體的補強或修改建議")
    rewrite_example: str = Field(description="可直接放進履歷的優化寫法範例")


class DimensionScore(BaseModel):
    name: str = Field(description="能力維度名稱，例如：技術深度、專案經驗")
    score: int = Field(ge=0, le=100, description="該維度的適配分數")
    comment: str = Field(description="一句話說明評分依據")


class InterviewQuestion(BaseModel):
    category: Literal["專業技術題", "過往專案深挖題", "情境題"]
    question: str = Field(description="完整的面試題目")
    intent: str = Field(description="面試官想從這題觀察什麼")


class ResumeReport(BaseModel):
    """履歷健檢結果 + 面試題庫（同一份結構化輸出）"""

    overall_score: int = Field(ge=0, le=100, description="綜合適配度 0 到 100")
    verdict: str = Field(description="一到兩句的整體評語")
    strengths: list[StrengthItem] = Field(min_length=2, max_length=6)
    gaps: list[GapItem] = Field(min_length=2, max_length=6)
    dimensions: list[DimensionScore] = Field(min_length=4, max_length=6)
    questions: list[InterviewQuestion] = Field(min_length=3, max_length=5)


class InterviewFeedback(BaseModel):
    """模擬面試中，面試官對單次回答的回饋"""

    score: int = Field(ge=0, le=10, description="本次回答的分數 0 到 10")
    feedback: str = Field(description="評語：指出回答的優點與不足")
    suggestion: str = Field(description="具體的修改建議，可附改寫示範")
    follow_up: str = Field(description="追問題目；若不需要追問則填空字串")


# =====================================================================
# 第三步：核心後端邏輯
# =====================================================================
PROVIDERS = {"Google Gemini": "gemini", "Groq": "groq"}
DEFAULT_MODELS = {
    "gemini": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
    "groq": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
}
MAX_RETRIES = 2  # 輸出不符合 Schema 時的重試次數
MAX_FOLLOWUPS = 2  # 每題最多追問輪數


class MissingKeyError(RuntimeError):
    pass


def get_secret(*names):
    """依序從 Colab Secrets、環境變數（含 .env）讀取金鑰。"""
    for name in names:
        try:
            from google.colab import userdata  # 只有在 Colab 才存在

            value = userdata.get(name)
            if value:
                return value
        except Exception:
            pass
        value = os.environ.get(name)
        if value:
            return value
    return None


def _call_gemini(system, messages, schema, temperature):
    from google import genai
    from google.genai import types

    key = get_secret("GEMINI_API_KEY", "GOOGLE_API_KEY")
    if not key:
        raise MissingKeyError(
            "找不到 GEMINI_API_KEY。Colab 請在左側「密鑰」新增；本機請設定 .env 或環境變數。"
        )
    client = genai.Client(api_key=key)
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"] or "（空）")],
        )
        for m in messages
    ]
    resp = client.models.generate_content(
        model=DEFAULT_MODELS["gemini"],
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    return resp.text


def _call_groq(system, messages, schema, temperature):
    from groq import Groq

    key = get_secret("GROQ_API_KEY")
    if not key:
        raise MissingKeyError(
            "找不到 GROQ_API_KEY。Colab 請在左側「密鑰」新增；本機請設定 .env 或環境變數。"
        )
    client = Groq(api_key=key)
    schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    full_system = (
        system
        + "\n\n你必須只輸出一個符合下列 JSON Schema 的 JSON 物件，不得包含任何額外文字：\n"
        + schema_text
    )
    resp = client.chat.completions.create(
        model=DEFAULT_MODELS["groq"],
        messages=[{"role": "system", "content": full_system}, *messages],
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content


def generate_structured(provider, system, messages, schema, temperature=0.4):
    """呼叫 LLM 並以 Pydantic 驗證輸出；驗證失敗時把錯誤回饋給模型重試。"""
    caller = _call_gemini if provider == "gemini" else _call_groq
    msgs = list(messages)
    last_error = None
    for _ in range(MAX_RETRIES + 1):
        raw = caller(system, msgs, schema, temperature)
        try:
            return schema.model_validate_json(raw or "")
        except ValidationError as e:
            last_error = e
            msgs = msgs + [
                {"role": "assistant", "content": raw or "（空）"},
                {
                    "role": "user",
                    "content": "上一個輸出不符合 JSON Schema，錯誤如下，請修正後重新輸出完整 JSON：\n"
                    + str(e),
                },
            ]
    raise RuntimeError(f"模型輸出多次未通過 Schema 驗證：{last_error}")


ANALYSIS_SYSTEM = """你是資深的人資顧問與技術面試官，使用繁體中文（台灣用語）回答。
任務：比對使用者的履歷與目標職缺說明，產出結構化的履歷健檢報告與客製化面試題庫。
規則：
1. 所有評論必須根據履歷與職缺說明中實際出現的內容，不可捏造履歷中沒有的經歷。
2. 綜合適配度分數要與優勢、落差的內容一致，不要灌水。
3. 落差建議要具體，rewrite_example 必須是可直接放進履歷的句子，優先使用量化描述。
4. dimensions 請涵蓋 4 到 6 個能力維度（例如：技術能力、專案經驗、軟實力、產業相關性）。
5. questions 產生 3 到 5 題，且三種類型（專業技術題、過往專案深挖題、情境題）都至少各有一題；
   題目要明確連結到這份履歷或這份職缺。
6. 文字中不要使用破折號，改用逗號或句號。"""


def analyze_resume(provider, resume, jd):
    user_msg = f"【履歷 / 經歷摘要】\n{resume}\n\n【目標職缺說明】\n{jd}"
    return generate_structured(
        provider,
        ANALYSIS_SYSTEM,
        [{"role": "user", "content": user_msg}],
        ResumeReport,
        temperature=0.4,
    )


def build_interviewer_system(state, question, followups_used):
    remaining = MAX_FOLLOWUPS - followups_used
    if remaining > 0:
        follow_rule = (
            f"本題還可以追問 {remaining} 次。若回答仍有值得深挖之處（缺乏細節、沒有數據、"
            "邏輯跳躍、未說明個人貢獻），請在 follow_up 給出一個具體的追問；"
            "若回答已經完整，follow_up 填空字串。"
        )
    else:
        follow_rule = "本題追問次數已用完，follow_up 必須填空字串。"
    return f"""你是一位專業、友善但要求精確的面試官，使用繁體中文（台灣用語）。
你正在面試一位應徵者，以下是背景資料。

【應徵者履歷】
{state['resume']}

【目標職缺說明】
{state['jd']}

【目前這一題】
類型：{question['category']}
題目：{question['question']}
考察重點：{question['intent']}

規則：
1. 針對應徵者「最新一次」的回答評分（0 到 10），並指出優點與不足。
2. suggestion 要具體，必要時附上改寫後的回答示範。
3. {follow_rule}
4. 每次只問一個追問，不要同時丟出多個問題，也不要自行跳到其他題目。
5. 語氣像真實面試，不要過度客套。
6. 文字中不要使用破折號，改用逗號或句號。"""


def start_interview_question(state, idx):
    q = state["report"]["questions"][idx]
    opening = f"**第 {idx + 1} 題（{q['category']}）**\n\n{q['question']}"
    state["current"] = {
        "index": idx,
        "followups_used": 0,
        "closed": False,
        "dialog": [{"role": "assistant", "content": q["question"]}],
    }
    state["chat"].append({"role": "assistant", "content": opening})


def interview_turn(provider, state, answer):
    cur = state["current"]
    q = state["report"]["questions"][cur["index"]]
    system = build_interviewer_system(state, q, cur["followups_used"])
    messages = (
        [{"role": "user", "content": "面試開始。"}]
        + cur["dialog"]
        + [{"role": "user", "content": answer}]
    )
    fb = generate_structured(provider, system, messages, InterviewFeedback, temperature=0.5)

    cur["dialog"].append({"role": "user", "content": answer})
    state["scores"][cur["index"]] = fb.score

    follow = fb.follow_up.strip()
    parts = [f"**評分：{fb.score} / 10**", fb.feedback, f"**修改建議**\n\n{fb.suggestion}"]
    if follow and cur["followups_used"] < MAX_FOLLOWUPS:
        cur["followups_used"] += 1
        cur["dialog"].append({"role": "assistant", "content": follow})
        parts.append(f"**追問（{cur['followups_used']} / {MAX_FOLLOWUPS}）**\n\n{follow}")
    else:
        cur["closed"] = True
        parts.append("本題結束。請在上方選擇下一題。")
    return "\n\n".join(parts)


# =====================================================================
# 第四步：Gradio 介面
# =====================================================================
def new_state():
    return {"report": None, "resume": "", "jd": "", "chat": [], "current": None, "scores": {}}


def esc(text):
    return html.escape(str(text), quote=True)


EMPTY_REPORT = (
    '<div class="empty">'
    '<p class="empty-title">尚無分析結果</p>'
    "<p>貼上履歷與職缺說明，按「開始分析」。報告與面試題庫會顯示在這裡。</p>"
    "</div>"
)

SKELETON = (
    '<div class="skeleton" aria-busy="true">'
    '<i class="sk sk-num"></i><i class="sk sk-line"></i><i class="sk sk-line short"></i>'
    "</div>"
)


def render_score(r):
    return (
        '<div class="score">'
        '<p class="score-label">綜合適配度</p>'
        f'<div class="score-num">{int(r["overall_score"])}<span class="score-of">/ 100</span></div>'
        f'<p class="score-verdict">{esc(r["verdict"])}</p>'
        "</div>"
    )


def render_strengths(r):
    lines = ["### 核心優勢", ""]
    for i, s in enumerate(r["strengths"], 1):
        lines += [
            f"**{i}. {s['title']}**",
            f"- 履歷依據：{s['evidence']}",
            f"- 對應職缺：{s['jd_match']}",
            "",
        ]
    return "\n".join(lines)


def render_gaps(r):
    lines = ["### 關鍵落差與修改建議", ""]
    for i, g in enumerate(r["gaps"], 1):
        lines += [
            f"**{i}. {g['missing']}**",
            f"- 重要性：{g['reason']}",
            f"- 建議：{g['suggestion']}",
            f"- 改寫範例：{g['rewrite_example']}",
            "",
        ]
    return "\n".join(lines)


def render_chart(r):
    """能力維度：數字加無底軌的細長條，避免儀表板式的填滿進度條。"""
    rows = []
    for d in r["dimensions"]:
        s = max(0, min(100, int(d["score"])))
        rows.append(
            '<div class="dim">'
            f'<span class="dim-name">{esc(d["name"])}</span>'
            f'<span class="dim-bar"><i style="width:{s}%"></i></span>'
            f'<span class="dim-score">{s}</span>'
            f'<p class="dim-comment">{esc(d["comment"])}</p>'
            "</div>"
        )
    return '<div class="dims"><h3>能力維度評估</h3>' + "".join(rows) + "</div>"


def render_mermaid(r):
    names = ", ".join('"' + d["name"].replace('"', "") + '"' for d in r["dimensions"])
    scores = ", ".join(str(d["score"]) for d in r["dimensions"])
    return (
        "xychart-beta\n"
        '    title "能力維度評估"\n'
        f"    x-axis [{names}]\n"
        '    y-axis "分數" 0 --> 100\n'
        f"    bar [{scores}]\n"
    )


def render_questions(r):
    lines = ["### 客製化面試題庫", ""]
    for i, q in enumerate(r["questions"], 1):
        lines += [f"**第 {i} 題（{q['category']}）**", "", q["question"], "", f"考察重點：{q['intent']}", ""]
    return "\n".join(lines)


def render_progress(state):
    r = state.get("report")
    if not r:
        return "尚未產生題庫。"
    rows = ["| 題號 | 類型 | 最近一次評分 |", "|---|---|---|"]
    for i, q in enumerate(r["questions"]):
        s = state["scores"].get(i)
        shown = "-" if s is None else f"{s} / 10"
        rows.append(f"| {i + 1} | {q['category']} | {shown} |")
    if state["scores"]:
        avg = sum(state["scores"].values()) / len(state["scores"])
        rows += ["", f"已作答 {len(state['scores'])} 題，平均 {avg:.1f} / 10"]
    return "\n".join(rows)


SAMPLE_RESUME = """柯同學，資訊管理系大三。
- 專案一：以 Python Flask 與 MySQL 開發校內二手書交易網站，負責後端 API 與資料庫設計，共 12 支 API，30 位同學試用。
- 專案二：以 Flutter 與 Firebase 製作行動版點餐 App，負責登入、訂單與推播功能。
- 技能：Python、SQL、HTML/CSS/JavaScript、Git。
- 社團：擔任資訊社活動組組長，籌辦 3 場校內工作坊。"""

SAMPLE_JD = """職缺：後端工程師（實習）
- 使用 Python 開發與維護後端服務與 RESTful API
- 熟悉關聯式資料庫設計與查詢最佳化
- 具備 Docker、CI/CD 或雲端部署經驗者優先
- 能撰寫單元測試，重視程式碼品質與 Code Review
- 良好溝通能力，能與前端及產品團隊協作"""


# ---------------------------------------------------------------------
# 視覺設計：暖色紙感中性色、單一強調色（苔綠）、單一圓角 10px、標題用宋體、淺色與深色雙模式。
# 這是以 Gradio 主題加 CSS 變數實作的扁平風格，不套用任何官方設計系統。
# ---------------------------------------------------------------------
CSS = """
:root, body, .gradio-container {
  --bg: #f3eee4;
  --surface: #faf6ee;
  --ink: #2f2a24;
  --ink-2: #6b6258;
  --line: #d9cfbf;
  --accent: #4a6a4f;
  --accent-hover: #3d5a42;
  --on-accent: #f7f3ea;
  --r: 10px;
  --serif: "Noto Serif TC", "Source Han Serif TC", "Songti TC", "Hiragino Mincho ProN", "PMingLiU", serif;
}
.dark, body.dark, .dark .gradio-container {
  --bg: #1f1c18;
  --surface: #292520;
  --ink: #e9e1d3;
  --ink-2: #b3a899;
  --line: #4a4339;
  --accent: #9bb89c;
  --accent-hover: #b0c8b1;
  --on-accent: #1c2a1e;
}

/* 把 Gradio 內建變數接到上面的語意色 */
:root, body, .gradio-container, .dark, body.dark, .dark .gradio-container {
  --body-background-fill: var(--bg);
  --background-fill-primary: var(--surface);
  --background-fill-secondary: var(--bg);
  --body-text-color: var(--ink);
  --color-accent: var(--accent);
  --border-color-accent: var(--accent);
  --border-color-accent-subdued: var(--accent);
  --color-accent-soft: var(--surface);
  --checkbox-background-color-selected: var(--accent);
  --checkbox-border-color-selected: var(--accent);
  --checkbox-label-background-fill: var(--surface);
  --checkbox-label-background-fill-hover: var(--surface);
  --checkbox-label-border-color: var(--line);
  --checkbox-label-border-width: 1px;
  --checkbox-label-background-fill-selected: var(--surface);
  --checkbox-label-text-color-selected: var(--ink);
  --checkbox-label-border-color-selected: var(--accent);
  --body-text-color-subdued: var(--ink-2);
  --border-color-primary: var(--line);
  --block-background-fill: transparent;
  --block-border-width: 0px;
  --block-shadow: none;
  --block-label-background-fill: transparent;
  --block-label-border-width: 0px;
  --block-label-text-color: var(--ink-2);
  --block-title-text-color: var(--ink-2);
  --block-title-text-weight: 500;
  --input-background-fill: var(--surface);
  --input-background-fill-focus: var(--surface);
  --input-border-color: var(--line);
  --input-border-color-focus: var(--accent);
  --input-border-width: 1px;
  --input-shadow: none;
  --input-shadow-focus: 0 0 0 2px color-mix(in srgb, var(--accent) 35%, transparent);
  --input-placeholder-color: var(--ink-2);
  --button-primary-background-fill: var(--accent);
  --button-primary-background-fill-hover: var(--accent-hover);
  --button-primary-border-color: var(--accent);
  --button-primary-border-color-hover: var(--accent-hover);
  --button-primary-text-color: var(--on-accent);
  --button-primary-text-color-hover: var(--on-accent);
  --button-secondary-background-fill: transparent;
  --button-secondary-background-fill-hover: var(--surface);
  --button-secondary-border-color: var(--line);
  --button-secondary-border-color-hover: var(--ink-2);
  --button-secondary-text-color: var(--ink);
  --button-secondary-text-color-hover: var(--ink);
  --button-shadow: none;
  --button-shadow-hover: none;
  --button-shadow-active: none;
  --radius-xs: var(--r);
  --radius-sm: var(--r);
  --radius-md: var(--r);
  --radius-lg: var(--r);
  --radius-xl: var(--r);
  --radius-xxl: var(--r);
  --layout-gap: 24px;
  --text-md: 15px;
  --text-lg: 16px;
}

body, .gradio-container { background: var(--bg) !important; }
gradio-app, .gradio-container.gradio-container { background: var(--bg) !important; }
html:has(body.dark) { background: #1f1c18 !important; }
html:not(:has(body.dark)) { background: #f3eee4 !important; }
.gradio-container button.secondary { border: 1px solid var(--line) !important; background: transparent !important; color: var(--ink) !important; }
.gradio-container { width: 100%; max-width: 1040px !important; margin: 0 auto; padding-top: 2.5rem; }
footer { display: none !important; }

.app-title { font-family: var(--serif); font-size: 1.85rem; font-weight: 600; letter-spacing: .04em; margin: 0 0 .5rem; color: var(--ink); }
.app-sub { margin: 0 0 1.75rem; color: var(--ink-2); line-height: 1.9; letter-spacing: .02em; }
.app-foot { color: var(--ink-2); font-size: .875rem; padding-top: 1rem; }

/* 表單容器改為透明，避免灰色底板 */
.gradio-container .form { background: transparent !important; border: 0 !important; box-shadow: none !important; gap: 1rem; }
.gradio-container fieldset { background: transparent; border: 0; }

/* 分頁 */
.gradio-container button[role="tab"] { background: transparent; color: var(--ink-2); font-weight: 500; border-radius: 0; letter-spacing: .06em; }
.gradio-container button[role="tab"][aria-selected="true"] { color: var(--ink); border-bottom: 2px solid var(--accent); }

/* 內文 */
.report { padding: .5rem 0 1.5rem; }
.report h3, .dims h3 { font-family: var(--serif); font-size: 1.1rem; font-weight: 600; letter-spacing: .04em; margin: 0 0 1rem; color: var(--ink); }
.report p, .report li { line-height: 1.95; letter-spacing: .02em; color: var(--ink); max-width: 68ch; }
.report ul { padding-left: 1.1rem; margin: .25rem 0 1.4rem; }
.report strong { font-weight: 600; }

/* 表格與對話 */
.report table, .report thead, .report tbody, .report tr, .report .table-wrap { border: 0 !important; box-shadow: none !important; }
.report table { border-collapse: collapse; width: auto; margin: .5rem 0 1rem; }
.report th, .report td { border: 0 !important; border-bottom: 1px solid var(--line) !important; padding: .55rem 1.5rem .55rem 0 !important; text-align: left; background: transparent !important; }
.report th { font-weight: 600; color: var(--ink); }
.gradio-container .message, .gradio-container .message * { color: var(--ink); }

/* 綜合分數 */
.score { padding: .5rem 0 1.5rem; }
.score-label { margin: 0; color: var(--ink-2); font-size: .875rem; }
.score-num { font-family: var(--serif); font-size: 3.75rem; font-weight: 600; line-height: 1.15; font-variant-numeric: tabular-nums; color: var(--ink); }
.score-of { font-size: 1rem; font-weight: 400; color: var(--ink-2); margin-left: .5rem; letter-spacing: 0; }
.score-verdict { margin: .6rem 0 0; max-width: 68ch; line-height: 1.95; letter-spacing: .02em; color: var(--ink); }

/* 能力維度：數字加細長條，無底軌 */
.dims { padding: .5rem 0 1.5rem; }
.dim { display: grid; grid-template-columns: 9rem 1fr 2.5rem; column-gap: 1rem; align-items: center; padding: .6rem 0; }
.dim-name { color: var(--ink); font-weight: 500; }
.dim-bar { display: block; }
.dim-bar i { display: block; height: 4px; border-radius: 2px; background: var(--accent); }
.dim-score { text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); }
.dim-comment { grid-column: 1 / -1; margin: .15rem 0 0; color: var(--ink-2); line-height: 1.7; font-size: .9rem; max-width: 68ch; }

/* 空狀態與載入骨架 */
.empty { padding: 2rem 0; color: var(--ink-2); line-height: 1.95; letter-spacing: .02em; }
.empty p { margin: 0; }
.empty .empty-title { font-family: var(--serif); font-size: 1.1rem; color: var(--ink); font-weight: 600; letter-spacing: .04em; margin-bottom: .35rem; }
.skeleton { padding: .5rem 0 1.5rem; }
.sk { display: block; background: var(--line); border-radius: var(--r); }
.sk-num { width: 7rem; height: 3.25rem; }
.sk-line { height: .9rem; width: 70%; margin-top: .9rem; }
.sk-line.short { width: 45%; }

.gradio-container .split { display: grid !important; grid-template-columns: 1fr 1fr; gap: 24px; }

/* 按下回饋 */
@media (prefers-reduced-motion: no-preference) {
  button { transition: transform .15s cubic-bezier(0.16, 1, 0.3, 1), background-color .15s, border-color .15s; }
  button:active { transform: translateY(1px); }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}

/* 行動版 */
@media (max-width: 768px) {
  .split { grid-template-columns: 1fr; }
  .dim { grid-template-columns: 1fr 2.5rem; }
  .dim-name { grid-column: 1 / -1; }
  .dim-bar { grid-column: 1; }
  .score-num { font-size: 2.75rem; }
}
"""


SERIF_FONT_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Noto+Serif+TC:wght@500;600&display=swap" rel="stylesheet">'
)


def _skip(n):
    return tuple(gr.skip() for _ in range(n))


def build_demo():
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.green,
        neutral_hue=gr.themes.colors.stone,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_md,
        font=[
            gr.themes.GoogleFont("Noto Sans TC"),
            "PingFang TC",
            "Microsoft JhengHei",
            "system-ui",
            "sans-serif",
        ],
    )

    def run_analysis(resume, jd, provider_label, state):
        resume, jd = (resume or "").strip(), (jd or "").strip()
        if len(resume) < 30 or len(jd) < 30:
            raise gr.Error("請貼上較完整的履歷與職缺說明（各至少 30 字）。")

        # 先顯示與最終版面同形狀的骨架，再換成結果
        yield (SKELETON, "", "", "", "", "") + _skip(4)
        try:
            report = analyze_resume(PROVIDERS[provider_label], resume, jd)
        except MissingKeyError as e:
            yield (EMPTY_REPORT, "", "", "", "", "") + _skip(4)
            raise gr.Error(str(e))
        except Exception as e:
            yield (EMPTY_REPORT, "", "", "", "", "") + _skip(4)
            raise gr.Error(f"分析失敗：{e}")

        state = new_state()
        state["report"] = report.model_dump()
        state["resume"], state["jd"] = resume, jd
        r = state["report"]
        choices = [(f"第 {i + 1} 題｜{q['category']}", i) for i, q in enumerate(r["questions"])]
        yield (
            render_score(r),
            render_strengths(r),
            render_gaps(r),
            render_chart(r),
            render_mermaid(r),
            render_questions(r),
            gr.Dropdown(choices=choices, value=choices[0][1]),
            [],
            render_progress(state),
            state,
        )

    def pick_question(choice, state):
        if not state.get("report"):
            raise gr.Error("請先到「履歷健檢報告」分頁完成分析。")
        if choice is None:
            raise gr.Error("請先選擇題目。")
        start_interview_question(state, int(choice))
        return state["chat"], state

    def submit_answer(text, provider_label, state):
        text = (text or "").strip()
        cur = state.get("current")
        if not state.get("report") or cur is None:
            raise gr.Error("請先完成履歷分析，並在上方選擇題目後按「開始此題」。")
        if cur["closed"]:
            gr.Warning("本題已結束，請選擇下一題。")
            return state["chat"], state, text, render_progress(state)
        if not text:
            raise gr.Error("請先輸入回答。")
        try:
            reply = interview_turn(PROVIDERS[provider_label], state, text)
        except MissingKeyError as e:
            raise gr.Error(str(e))
        except Exception as e:
            raise gr.Error(f"面試官回應失敗：{e}")
        state["chat"].append({"role": "user", "content": text})
        state["chat"].append({"role": "assistant", "content": reply})
        return state["chat"], state, "", render_progress(state)

    def reset_interview(state):
        state["chat"], state["current"], state["scores"] = [], None, {}
        return [], state, render_progress(state)

    def load_sample():
        return SAMPLE_RESUME, SAMPLE_JD

    with gr.Blocks(title="履歷健檢與模擬面試", theme=theme, css=CSS, head=SERIF_FONT_LINK) as demo:
        state = gr.State(new_state())

        gr.HTML(
            '<h1 class="app-title">履歷健檢與模擬面試系統</h1>'
            '<p class="app-sub">把履歷與職缺放在一起讀，找出落差，再慢慢練習每一個回答。</p>'
        )
        provider = gr.Radio(
            choices=list(PROVIDERS), value="Google Gemini", label="模型來源", interactive=True
        )

        with gr.Tabs():
            with gr.Tab("履歷健檢報告"):
                with gr.Row():
                    resume_box = gr.Textbox(label="履歷 / 經歷摘要", lines=12, placeholder="貼上你的履歷內容")
                    jd_box = gr.Textbox(label="目標職缺說明", lines=12, placeholder="貼上職缺說明")
                with gr.Row():
                    analyze_btn = gr.Button("開始分析", variant="primary")
                    sample_btn = gr.Button("載入範例資料")
                score_html = gr.HTML(EMPTY_REPORT)
                with gr.Row(elem_classes=["split"]):
                    strengths_md = gr.Markdown(elem_classes=["report"])
                    gaps_md = gr.Markdown(elem_classes=["report"])
                chart_html = gr.HTML()
                with gr.Accordion("Mermaid 語法（可貼到 mermaid.live 檢視長條圖）", open=False):
                    mermaid_code = gr.Code(language=None, label="Mermaid")
                questions_md = gr.Markdown(elem_classes=["report"])

            with gr.Tab("模擬面試"):
                with gr.Row():
                    q_dropdown = gr.Dropdown(choices=[], label="選擇題目", scale=3)
                    start_btn = gr.Button("開始此題", variant="primary", scale=1)
                    reset_btn = gr.Button("重置面試", scale=1)
                chatbot = gr.Chatbot(
                    type="messages",
                    height=480,
                    label="面試對話",
                    show_label=False,
                    placeholder="完成履歷分析後，選擇題目並按「開始此題」，面試官會先提問。",
                )
                answer_box = gr.Textbox(label="你的回答", lines=4, placeholder="輸入回答後按「送出回答」")
                send_btn = gr.Button("送出回答", variant="primary")
                progress_md = gr.Markdown("尚未產生題庫。", elem_classes=["report"])

        gr.HTML('<p class="app-foot">11214009 資管系 柯宇哲 ｜ 7498 生成式 AI 期末專案</p>')

        sample_btn.click(load_sample, None, [resume_box, jd_box])
        analyze_btn.click(
            run_analysis,
            [resume_box, jd_box, provider, state],
            [
                score_html,
                strengths_md,
                gaps_md,
                chart_html,
                mermaid_code,
                questions_md,
                q_dropdown,
                chatbot,
                progress_md,
                state,
            ],
            show_progress="minimal",
        )
        start_btn.click(pick_question, [q_dropdown, state], [chatbot, state])
        send_btn.click(
            submit_answer,
            [answer_box, provider, state],
            [chatbot, state, answer_box, progress_md],
        )
        reset_btn.click(reset_interview, [state], [chatbot, state, progress_md])

    return demo


if __name__ == "__main__":
    build_demo().queue().launch()
