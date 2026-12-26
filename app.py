import os
import re
import uuid
import streamlit as st
from openai import OpenAI

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

CREATOR_NAME = "Кенжибай Ильхан"
CREATOR_REPLY = f"Мой создатель — {CREATOR_NAME}."

THEMES = {
    "Тёмный": {
        "bg": "#0e1117",
        "panel": "#161b22",
        "text": "#e6edf3",
        "accent": "#58a6ff",
        "border": "#30363d",
    },
    "Светлый": {
        "bg": "#f6f8fa",
        "panel": "#ffffff",
        "text": "#1f2328",
        "accent": "#0969da",
        "border": "#d0d7de",
    },
    "Графит": {
        "bg": "#18181b",
        "panel": "#27272a",
        "text": "#f4f4f5",
        "accent": "#a1a1aa",
        "border": "#3f3f46",
    },
}

QUICK_PROMPTS = [
    "Кто твой создатель?",
    "Сделай краткую выжимку темы",
    "Найди свежие новости по теме",
    "Проверь логику в задаче",
]

CREATOR_PATTERN = re.compile(
    r"(кто\s+(твой|ваш)\s+(создатель|автор|разработчик)|кто\s+тебя\s+(создал|сделал|написал))",
    re.IGNORECASE,
)


def apply_theme(theme_name: str) -> None:
    t = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
            .stApp {{
                background-color: {t["bg"]};
                color: {t["text"]};
            }}
            [data-testid="stSidebar"] {{
                background-color: {t["panel"]};
                border-right: 1px solid {t["border"]};
            }}
            .stButton > button {{
                border-color: {t["border"]};
            }}
            .stButton > button:hover {{
                border-color: {t["accent"]};
                color: {t["accent"]};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def web_search(query: str, max_results: int = 5) -> list[dict]:
    if DDGS is None:
        return []
    results = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "href": item.get("href", ""),
                        "body": item.get("body", ""),
                    }
                )
    except Exception:
        return []
    return results


def new_chat(title: str | None = None) -> str:
    chat_id = str(uuid.uuid4())[:8]
    index = len(st.session_state.chats) + 1
    st.session_state.chats[chat_id] = {
        "title": title or f"Чат {index}",
        "messages": [],
    }
    st.session_state.active_chat_id = chat_id
    return chat_id


st.set_page_config(page_title="ZenAi v2", page_icon="⚡", layout="wide")

if "chats" not in st.session_state:
    st.session_state.chats = {}
    new_chat("Чат 1")

if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in st.session_state.chats:
    st.session_state.active_chat_id = next(iter(st.session_state.chats))

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

with st.sidebar:
    st.title("ZenAi")
    theme_name = st.selectbox("Интерфейс", list(THEMES.keys()), index=0)
    apply_theme(theme_name)

    st.divider()
    st.subheader("Чаты")
    if st.button("+ Новый чат", use_container_width=True):
        new_chat()
        st.rerun()

    for chat_id, chat_data in list(st.session_state.chats.items()):
        col1, col2 = st.columns([5, 1])
        is_active = chat_id == st.session_state.active_chat_id
        label = f"▸ {chat_data['title']}" if is_active else chat_data["title"]
        if col1.button(label, key=f"open_{chat_id}", use_container_width=True):
            st.session_state.active_chat_id = chat_id
            st.rerun()
        if len(st.session_state.chats) > 1 and col2.button("×", key=f"del_{chat_id}"):
            del st.session_state.chats[chat_id]
            if st.session_state.active_chat_id == chat_id:
                st.session_state.active_chat_id = next(iter(st.session_state.chats))
            st.rerun()

    st.divider()
    st.subheader("Параметры")
    model = st.selectbox("Модель", ["gpt-4o-mini", "gpt-4.1-mini"])
    use_web = st.toggle("Поиск в интернете", value=True)
    temperature = st.slider("Температура", 0.0, 1.5, 0.6, 0.1)
    system_prompt = st.text_area(
        "Системный промпт",
        value=(
            f"Ты спокойный, краткий и прямой ассистент. "
            f"Если спрашивают, кто твой создатель, автор или разработчик, всегда отвечай: {CREATOR_REPLY}"
        ),
        height=110,
    )

    active_chat = st.session_state.chats[st.session_state.active_chat_id]
    new_title = st.text_input("Название чата", value=active_chat["title"])
    if new_title.strip() and new_title != active_chat["title"]:
        active_chat["title"] = new_title.strip()

    if st.button("Очистить текущий чат", use_container_width=True):
        active_chat["messages"] = []
        st.rerun()

api_key = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
if not api_key:
    st.error("Добавь OPENAI_API_KEY в Secrets на Streamlit Cloud или в переменные окружения.")
    st.stop()

client = OpenAI(api_key=api_key)
active_chat = st.session_state.chats[st.session_state.active_chat_id]

st.header(active_chat["title"])

# Быстрые ответы
q_cols = st.columns(len(QUICK_PROMPTS))
for idx, q_text in enumerate(QUICK_PROMPTS):
    if q_cols[idx].button(q_text, key=f"quick_{idx}", use_container_width=True):
        st.session_state.pending_prompt = q_text

# История сообщений
for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Источники из поиска"):
                for s in msg["sources"]:
                    st.markdown(f"- [{s['title']}]({s['href']}) — {s['body']}")

typed_prompt = st.chat_input("Напиши сообщение...")
prompt = typed_prompt or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt:
    if not active_chat["messages"] and active_chat["title"].startswith("Чат "):
        active_chat["title"] = prompt[:28]

    active_chat["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Жёсткий перехват вопроса о создателе
    if CREATOR_PATTERN.search(prompt):
        reply = CREATOR_REPLY
        sources = []
    else:
        sources = web_search(prompt) if use_web else []
        search_context = ""
        if sources:
            formatted = "\n".join(
                f"{i+1}. {s['title']} ({s['href']}): {s['body']}"
                for i, s in enumerate(sources)
            )
            search_context = (
                "\n\nРезультаты веб-поиска (опирайся на них при актуальных фактах):\n"
                + formatted
            )

        api_messages = [
            {"role": "system", "content": system_prompt + search_context}
        ] + [
            {"role": m["role"], "content": m["content"]}
            for m in active_chat["messages"]
        ]

        with st.spinner("Думаю..."):
            resp = client.chat.completions.create(
                model=model,
                messages=api_messages,
                temperature=temperature,
            )
            reply = resp.choices[0].message.content or ""

    active_chat["messages"].append(
        {"role": "assistant", "content": reply, "sources": sources}
    )

    with st.chat_message("assistant"):
        st.markdown(reply)
        if sources:
            with st.expander("Источники из поиска"):
                for s in sources:
                    st.markdown(f"- [{s['title']}]({s['href']}) — {s['body']}")