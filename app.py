import base64
import io
import os
import re
import urllib.parse
import urllib.request

from openai import OpenAI
from PIL import Image, ImageEnhance, ImageFilter
import streamlit as st

try:
    from ddgs import DDGS
except Exception:
    DDGS = None

st.set_page_config(page_title="ZenAi", page_icon="⚡", layout="wide")

CREATOR_NAME = "Кенжибай Ильхан"
CREATOR_RE = re.compile(
    r"(кто\s+(твой|ваш)\s+(создатель|автор|разработчик)|кто\s+тебя\s+(создал|сделал|написал))",
    re.IGNORECASE,
)
GEN_PREFIX_RE = re.compile(r"^/(?:img|draw|gen|edit)\s+", re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

THEMES = {
    "Светлый": {
        "bg": "#f3f4f6",
        "sidebar": "#e5e7eb",
        "card": "#e5e7eb",
        "border": "#cbd5e1",
        "text": "#1f2937",
        "input_bg": "#ffffff",
        "accent": "#2563eb",
    },
    "Космос": {
        "bg": "#0f172a",
        "sidebar": "#1e1b4b",
        "card": "#312e81",
        "border": "#6366f1",
        "text": "#ffffff",
        "input_bg": "#1e293b",
        "accent": "#818cf8",
    },
    "Красный": {
        "bg": "#fff5f5",
        "sidebar": "#ffe4e6",
        "card": "#fecdd3",
        "border": "#fda4af",
        "text": "#9d174d",
        "input_bg": "#ffffff",
        "accent": "#db2777",
    },
}

MODELS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
]

IMAGE_MODELS = [
    "openrouter/free",
    "google/gemini-2.5-flash-image",
    "black-forest-labs/flux.2-klein-4b",
]


def get_secret_or_env(name: str) -> str:
    if name in st.secrets:
        return str(st.secrets[name]).strip()
    return os.getenv(name, "").strip()


def apply_theme(theme_name: str) -> None:
    t = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
            background-color: {t["sidebar"]} !important;
            color: {t["text"]} !important;
        }}
        .stMarkdown, .stText, p, span, label, h1, h2, h3, div {{
            color: {t["text"]};
        }}
        [data-testid="stChatMessage"] {{
            background-color: {t["card"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stChatInput"], [data-testid="stChatInput"] textarea {{
            background-color: {t["input_bg"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        [data-baseweb="select"] > div, [data-testid="stFileUploader"] section {{
            background-color: {t["card"]} !important;
            color: {t["text"]} !important;
            border-color: {t["border"]} !important;
        }}
        .stButton > button {{
            background-color: {t["card"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        .stButton > button:hover {{
            border-color: {t["accent"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def split_thinking_and_answer(raw_text: str) -> tuple[str, str]:
    thinks = [m.strip() for m in THINK_BLOCK_RE.findall(raw_text) if m.strip()]
    clean = THINK_BLOCK_RE.sub("", raw_text).strip()
    return "\n\n".join(thinks), clean


def extract_delta_parts(delta) -> tuple[str, str]:
    if not delta:
        return "", ""
    content = getattr(delta, "content", None) or ""
    reasoning = (
        getattr(delta, "reasoning", None)
        or getattr(delta, "reasoning_content", None)
        or ""
    )
    if not isinstance(content, str):
        content = ""
    if not isinstance(reasoning, str):
        reasoning = ""
    return reasoning, content


def web_search(query: str, max_results: int = 4) -> str:
    if DDGS is None:
        return ""
    try:
        items = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                items.append(f"- {r.get('title','')}: {r.get('body','')} ({r.get('href','')})")
        return "\n".join(items)
    except Exception:
        return ""


def image_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=82)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def data_url_to_image(url: str) -> Image.Image | None:
    if not url or not url.startswith("data:image/"):
        return None
    try:
        _, b64_data = url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
    except Exception:
        return None


def extract_images_from_response(resp) -> tuple[str, list[Image.Image]]:
    texts, images = [], []
    choices = getattr(resp, "choices", None) or []
    if not choices:
        return "", images
    msg = getattr(choices[0], "message", None)
    if not msg:
        return "", images

    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        texts.append(content.strip())
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and part.get("text"):
                    texts.append(part["text"])
                elif part.get("type") == "image_url":
                    im = data_url_to_image((part.get("image_url") or {}).get("url", ""))
                    if im is not None:
                        images.append(im)

    for item in getattr(msg, "images", None) or []:
        if isinstance(item, dict):
            u = (item.get("image_url") or {}).get("url") or item.get("url") or ""
            im = data_url_to_image(u)
            if im is not None:
                images.append(im)

    return "\n".join(texts).strip(), images


def generate_pollinations(prompt: str, base_img: Image.Image | None) -> tuple[list[Image.Image], str | None]:
    encoded = urllib.parse.quote(prompt.strip())
    urls = [f"https://image.pollinations.ai/prompt/{encoded}?nologo=true"]
    if base_img is not None:
        urls.append(
            f"https://image.pollinations.ai/prompt/{urllib.parse.quote('edit photo: ' + prompt.strip())}?nologo=true"
        )

    last_err = None
    for u in urls:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "ZenAi/1.0"})
            with urllib.request.urlopen(req, timeout=35) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            return [im], None
        except Exception as e:
            last_err = e
    return [], last_err


def generate_or_edit_image(
    client: OpenAI,
    prompt: str,
    base_img: Image.Image | None,
    preferred_model: str,
    backend: str,
) -> tuple[list[Image.Image], str, str]:
    errors = []

    if backend in ("Авто (OpenRouter -> Pollinations)", "OpenRouter"):
        if base_img is not None:
            user_content = [
                {"type": "text", "text": f"Отредактируй это изображение по запросу: {prompt}"},
                {"type": "image_url", "image_url": {"url": image_to_data_url(base_img)}},
            ]
        else:
            user_content = prompt

        for m_name in [preferred_model] + [m for m in IMAGE_MODELS if m != preferred_model]:
            try:
                resp = client.chat.completions.create(
                    model=m_name,
                    messages=[{"role": "user", "content": user_content}],
                    extra_body={"modalities": ["image", "text"]},
                )
                txt, imgs = extract_images_from_response(resp)
                if imgs:
                    return imgs, txt, f"OpenRouter ({m_name})"
            except Exception as e:
                errors.append(f"OpenRouter/{m_name}: {e}")

    if backend in ("Авто (OpenRouter -> Pollinations)", "Pollinations (бесплатно)"):
        imgs, err = generate_pollinations(prompt, base_img)
        if imgs:
            note = " (создано по описанию без передачи исходника)" if base_img is not None else ""
            return imgs, note, "Pollinations"
        if err:
            errors.append(f"Pollinations: {err}")

    return [], "Не удалось создать/изменить фото: " + " | ".join(errors[-2:]), "none"


def edit_photo_pillow(
    img: Image.Image,
    brightness: float,
    contrast: float,
    sharpness: float,
    rotate_deg: int,
    grayscale: bool,
    blur: bool,
) -> Image.Image:
    out = img.convert("RGB")
    if rotate_deg:
        out = out.rotate(-rotate_deg, expand=True)
    if grayscale:
        out = out.convert("L").convert("RGB")
    if brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if sharpness != 1.0:
        out = ImageEnhance.Sharpness(out).enhance(sharpness)
    if blur:
        out = out.filter(ImageFilter.GaussianBlur(radius=1.5))
    return out


def build_messages(base_messages, prompt: str, img: Image.Image | None, include_image: bool):
    msgs = list(base_messages)
    if img is not None and include_image:
        content_parts = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(img)}},
        ]
        msgs.append({"role": "user", "content": content_parts})
    else:
        note = "\n[Прикреплено фото, но текущая модель не принимает картинки.]" if img is not None else ""
        msgs.append({"role": "user", "content": prompt + note})
    return msgs


def render_assistant_message(m: dict) -> None:
    thinking = (m.get("thinking") or "").strip()
    if thinking:
        with st.expander("Размышления", expanded=False):
            st.markdown(thinking)
    if m.get("content"):
        st.markdown(m["content"])
    for img_bytes in m.get("images", []):
        st.image(img_bytes, use_container_width=True)


if "chats" not in st.session_state:
    st.session_state.chats = {"Чат 1": []}
if "active_chat" not in st.session_state:
    st.session_state.active_chat = "Чат 1"
if "edited_photo" not in st.session_state:
    st.session_state.edited_photo = None

with st.sidebar:
    st.title("ZenAi")
    theme_name = st.selectbox("Интерфейс", list(THEMES.keys()), index=0)
    apply_theme(theme_name)

    st.subheader("Чаты")
    if st.button("+ Новый чат", use_container_width=True):
        name = f"Чат {len(st.session_state.chats) + 1}"
        st.session_state.chats[name] = []
        st.session_state.active_chat = name
        st.rerun()

    for chat_name in list(st.session_state.chats.keys()):
        if st.button(f"• {chat_name}", key=f"chat_{chat_name}", use_container_width=True):
            st.session_state.active_chat = chat_name
            st.rerun()

    st.subheader("Параметры")
    model = st.selectbox("Модель (текст)", MODELS, index=0)
    show_thinking = st.checkbox("Показывать размышления", value=True)
    detail_level = st.select_slider(
        "Глубина ответа",
        options=["Коротко", "Средне", "Подробно (как ассистент)"],
        value="Подробно (как ассистент)",
    )
    img_backend = st.selectbox(
        "Генератор фото",
        ["Авто (OpenRouter -> Pollinations)", "Pollinations (бесплатно)", "OpenRouter"],
        index=0,
    )
    img_model = st.selectbox("Модель фото (OpenRouter)", IMAGE_MODELS, index=0)
    media_mode = st.radio(
        "Режим запроса",
        ["Авто (чат / /img)", "Создать фото", "Изменить текущее фото"],
        index=0,
    )
    use_search = st.checkbox("Веб-поиск (DDGS)", value=False)
    temperature = st.slider("Температура", 0.0, 1.2, 0.5, 0.1)

    st.subheader("Фото (просмотр и правка)")
    uploaded = st.file_uploader("Загрузи фото", type=["png", "jpg", "jpeg", "webp"])
    if uploaded is not None:
        base_img = Image.open(uploaded)
        rot = st.selectbox("Поворот", [0, 90, 180, 270], index=0)
        bright = st.slider("Яркость", 0.5, 1.6, 1.0, 0.1)
        contr = st.slider("Контраст", 0.5, 1.6, 1.0, 0.1)
        sharp = st.slider("Резкость", 0.5, 2.0, 1.0, 0.1)
        gray = st.checkbox("Ч/Б")
        blur = st.checkbox("Лёгкое размытие")
        active_img = edit_photo_pillow(base_img, bright, contr, sharp, rot, gray, blur)
        st.session_state.edited_photo = active_img
        st.image(active_img, caption="Текущее фото", use_container_width=True)
    else:
        st.session_state.edited_photo = None

api_key = get_secret_or_env("OPENROUTER_API_KEY")
if not api_key:
    st.error("Добавь OPENROUTER_API_KEY в Secrets на Streamlit Cloud.")
    st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    default_headers={"HTTP-Referer": "https://streamlit.app", "X-Title": "ZenAi"},
)

st.header(st.session_state.active_chat)

q1, q2, q3, q4 = st.columns(4)
preset_prompt = None
if q1.button("Кто твой создатель?"):
    preset_prompt = "Кто твой создатель?"
if q2.button("Сделай краткую выжимку"):
    preset_prompt = "Сделай краткую выжимку последних сообщений."
if q3.button("Найди свежие новости"):
    preset_prompt = "Найди свежие новости технологий."
if q4.button("Проверь логику"):
    preset_prompt = "Дай короткую задачу на логику и проверь ответ."

messages = st.session_state.chats[st.session_state.active_chat]
for m in messages:
    with st.chat_message(m["role"]):
        render_assistant_message(m)

prompt = st.chat_input("Напиши сообщение или /img описание...") or preset_prompt
if prompt:
    messages.append({"role": "user", "content": prompt, "images": [], "thinking": ""})
    with st.chat_message("user"):
        st.markdown(prompt)

    if CREATOR_RE.search(prompt):
        reply = f"Мой создатель — {CREATOR_NAME}."
        messages.append({"role": "assistant", "content": reply, "images": [], "thinking": ""})
        with st.chat_message("assistant"):
            st.markdown(reply)
        st.stop()

    is_slash_img = bool(GEN_PREFIX_RE.match(prompt.strip()))
    clean_img_prompt = GEN_PREFIX_RE.sub("", prompt.strip())

    want_create_img = media_mode == "Создать фото" or (is_slash_img and st.session_state.edited_photo is None)
    want_edit_img = media_mode == "Изменить текущее фото" or (is_slash_img and st.session_state.edited_photo is not None)

    if want_create_img or want_edit_img:
        src_img = st.session_state.edited_photo if want_edit_img else None
        with st.chat_message("assistant"):
            with st.spinner("Генерирую / меняю фото..."):
                imgs, status_txt, used_src = generate_or_edit_image(
                    client=client,
                    prompt=clean_img_prompt or prompt,
                    base_img=src_img,
                    preferred_model=img_model,
                    backend=img_backend,
                )
            img_bytes_list = []
            for idx, im in enumerate(imgs):
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                data = buf.getvalue()
                img_bytes_list.append(data)
                st.session_state.edited_photo = im
                st.image(data, caption=f"{used_src}", use_container_width=True)
                st.download_button(
                    f"Скачать PNG #{idx + 1}",
                    data=data,
                    file_name=f"zenai_{idx + 1}.png",
                    mime="image/png",
                    key=f"dl_{len(messages)}_{idx}",
                )
            reply_text = (f"Готово ({used_src})." + status_txt) if imgs else status_txt
            if not imgs:
                st.warning(reply_text)
            elif status_txt.strip():
                st.caption(status_txt.strip())
        messages.append({"role": "assistant", "content": reply_text, "images": img_bytes_list, "thinking": ""})
        st.stop()

    depth_rule = {
        "Коротко": "Отвечай кратко, 2-4 предложения.",
        "Средне": "Давай структурированный ответ со списками и примерами.",
        "Подробно (как ассистент)": (
            "Отвечай глубоко, развёрнуто и структурированно — как сильный AI-ассистент. "
            "Разбирай суть вопроса, приводи конкретные шаги, нюансы, альтернативы и риски, "
            "используй заголовки и списки там, где это помогает читать."
        ),
    }[detail_level]

    thinking_rule = (
        "Перед финальным ответом вложи краткий ход рассуждений в теги <think>...</think> "
        "(что понял из вопроса, какие варианты сравнил, на чём остановился), затем напиши сам ответ."
        if show_thinking
        else "Не выводи теги <think>, пиши сразу финальный ответ."
    )

    system_prompt = (
        f"Ты ZenAi — умный и дружелюбный ИИ-ассистент. Твой создатель — {CREATOR_NAME}. "
        f"{depth_rule} {thinking_rule}"
    )

    search_context = web_search(prompt) if use_search else ""
    base_api_messages = [{"role": "system", "content": system_prompt}]
    if search_context:
        base_api_messages.append({"role": "system", "content": f"Результаты поиска:\n{search_context}"})
    for m in messages[:-1][-8:]:
        base_api_messages.append({"role": m["role"], "content": m["content"]})

    img_for_api = st.session_state.edited_photo
    fallback_models = [model] + [m for m in MODELS if m != model]
    full_text, full_thinking, last_err = "", "", None
    vision_unsupported = False

    with st.chat_message("assistant"):
        think_box = st.expander("Размышления", expanded=show_thinking) if show_thinking else None
        think_placeholder = think_box.empty() if think_box else None
        answer_placeholder = st.empty()

        for m_name in fallback_models:
            try_vision = img_for_api is not None and not vision_unsupported
            api_messages = build_messages(base_api_messages, prompt, img_for_api, try_vision)
            try:
                stream = client.chat.completions.create(
                    model=m_name,
                    messages=api_messages,
                    temperature=temperature,
                    max_tokens=2200,
                    stream=True,
                )
                reasoning_chunks, content_chunks = [], []
                for chunk in stream:
                    choice = chunk.choices[0] if chunk.choices else None
                    delta = getattr(choice, "delta", None)
                    r_part, c_part = extract_delta_parts(delta)
                    if r_part:
                        reasoning_chunks.append(r_part)
                    if c_part:
                        content_chunks.append(c_part)

                    raw_combined = "".join(content_chunks)
                    parsed_think, parsed_ans = split_thinking_and_answer(raw_combined)
                    merged_think = ("\n\n".join(reasoning_chunks) + "\n\n" + parsed_think).strip()
                    if think_placeholder and merged_think:
                        think_placeholder.markdown(merged_think + "▌")
                    if parsed_ans:
                        answer_placeholder.markdown(parsed_ans + "▌")

                raw_final = "".join(content_chunks).strip()
                parsed_think, full_text = split_thinking_and_answer(raw_final)
                full_thinking = ("\n\n".join(reasoning_chunks) + "\n\n" + parsed_think).strip()

                if not full_text:
                    resp = client.chat.completions.create(
                        model=m_name,
                        messages=api_messages,
                        temperature=temperature,
                        max_tokens=2200,
                        stream=False,
                    )
                    msg = resp.choices[0].message if resp.choices else None
                    raw_final = (getattr(msg, "content", None) or "").strip()
                    parsed_think, full_text = split_thinking_and_answer(raw_final)
                    r_msg = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
                    full_thinking = (str(r_msg).strip() + "\n\n" + parsed_think).strip()

                if full_text:
                    if img_for_api is not None and not try_vision:
                        full_text = "*(Фото не принято моделями, ответ по тексту.)*\n\n" + full_text
                    if show_thinking and not full_thinking:
                        full_thinking = (
                            f"Модель `{m_name}` не прислала скрытый chain-of-thought, "
                            f"поэтому разбор сведён к задаче: «{prompt[:120]}» с учётом выбранной глубины ({detail_level})."
                        )
                    if think_placeholder and full_thinking:
                        think_placeholder.markdown(full_thinking)
                    answer_placeholder.markdown(full_text)
                    break
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if img_for_api is not None and (
                    "image" in err_str or "vision" in err_str or "400" in err_str or "404" in err_str
                ):
                    vision_unsupported = True

        if not full_text:
            full_text = f"Ошибка OpenRouter: {last_err}" if last_err else "Пустой ответ от моделей."
            answer_placeholder.warning(full_text)

        messages.append(
            {
                "role": "assistant",
                "content": full_text,
                "images": [],
                "thinking": full_thinking if show_thinking else "",
            }
        )
