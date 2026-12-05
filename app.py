"""
app.py
AccessAble Studio — Dark-themed, customizable accessibility assistant built
with Streamlit. Combines a sidebar accessibility toolbar, three smart-routed
input tabs (Camera, Upload, Voice), and a streaming Qwen2.5-1.5B-Instruct
chat interface grounded strictly in the extracted content.
"""

import streamlit as st

from src.chat import build_quick_reply_prompt, stream_chat_answer
from src.input_router import route_input
from src.simplify import SIMPLIFY_LEVELS, get_readability_metrics
from src.tts import SUPPORTED_LANGUAGES, resolve_language_code, text_to_speech

# 1. Page Configuration (must be the first Streamlit call)
st.set_page_config(
    page_title="AccessAble Studio",
    page_icon="♿",
    layout="wide",
)

# 2. Initialize Session State (preserves chat history and extracted content)
WELCOME_MESSAGE = {
    "role": "assistant",
    "content": (
        "Welcome to **AccessAble Studio**! Use **Camera**, **Upload**, or **Voice** "
        "above to extract content. Then click a quick-reply button or ask any "
        "question below—I will answer strictly from your content."
    ),
}
if "messages" not in st.session_state:
    st.session_state["messages"] = [WELCOME_MESSAGE]
if "extracted_context" not in st.session_state:
    st.session_state["extracted_context"] = ""
if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None
if "pending_source_text" not in st.session_state:
    st.session_state["pending_source_text"] = None


def apply_accessibility_css(
    dyslexia_font: bool,
    high_contrast: bool,
    text_size: int,
    letter_spacing: float,
):
    """
    Apply custom dark rounded-card styling and live accessibility controls
    (dyslexia-friendly font, high contrast mode, text size, letter spacing).
    """
    font_import = ""
    font_family = "'Inter', system-ui, -apple-system, sans-serif"
    if dyslexia_font:
        font_import = "@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');"
        font_family = "'Atkinson Hyperlegible', 'Comic Sans MS', 'Verdana', sans-serif"

    if high_contrast:
        bg_color = "#000000"
        card_bg = "#0A0A0A"
        hero_bg = "#0A0A0A"
        text_color = "#FFFFFF"
        muted_color = "#E5E7EB"
        accent_color = "#FFD60A"
        border_style = "2px solid #FFD60A"
        button_bg = "#FFD60A"
        button_text = "#000000"
    else:
        bg_color = "#0B1120"
        card_bg = "#111827"
        hero_bg = "linear-gradient(135deg, #0F172A 0%, #1E293B 100%)"
        text_color = "#F8FAFC"
        muted_color = "#94A3B8"
        accent_color = "#38BDF8"
        border_style = "1px solid rgba(148, 163, 184, 0.22)"
        button_bg = "#1E293B"
        button_text = "#F8FAFC"

    st.markdown(
        f"""
        <style>
        {font_import}

        .stApp, [data-testid="stSidebar"] {{
            background-color: {bg_color} !important;
            color: {text_color} !important;
            font-family: {font_family} !important;
        }}

        .stApp p, .stApp li, .stApp label, .stApp span,
        .stApp textarea, .stApp input, [data-testid="stChatMessage"] {{
            font-family: {font_family} !important;
            font-size: {text_size}px !important;
            letter-spacing: {letter_spacing}px !important;
            line-height: 1.65 !important;
            color: {text_color} !important;
        }}

        .hero-card {{
            background: {hero_bg};
            border: {border_style};
            border-radius: 20px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.16);
            color: {accent_color};
            border: 1px solid {accent_color};
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            margin-bottom: 0.6rem;
        }}
        .hero-title {{
            font-size: {max(text_size + 14, 30)}px !important;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            color: {text_color};
        }}
        .hero-subtitle {{
            color: {muted_color} !important;
            margin: 0 0 0.9rem 0;
        }}
        .hero-pills {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .hero-pill {{
            background: {card_bg};
            border: {border_style};
            border-radius: 999px;
            padding: 0.25rem 0.8rem;
            font-size: 0.85rem;
            color: {text_color};
        }}

        [data-testid="stTabs"] {{
            background-color: {card_bg};
            border: {border_style};
            border-radius: 18px;
            padding: 1rem 1.25rem 1.25rem 1.25rem;
            margin-bottom: 1.25rem;
        }}
        [data-testid="stChatMessage"] {{
            background-color: {card_bg} !important;
            border: {border_style} !important;
            border-radius: 16px !important;
            padding: 1rem 1.2rem !important;
            margin-bottom: 0.75rem !important;
        }}
        [data-testid="stFileUploader"] section,
        [data-testid="stCameraInput"] > div,
        [data-testid="stAudioInput"] > div {{
            background-color: {bg_color} !important;
            border: {border_style} !important;
            border-radius: 14px !important;
        }}
        .stButton > button, .stDownloadButton > button {{
            background-color: {button_bg} !important;
            color: {button_text} !important;
            border: {border_style} !important;
            border-radius: 12px !important;
            padding: 0.45rem 1rem !important;
            font-weight: 600 !important;
        }}
        .stButton > button p, .stDownloadButton > button p {{
            color: {button_text} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


ROUTE_TITLES = {
    "ocr": "Extracted Document Text (EasyOCR)",
    "blip_caption": "Photo Description (BLIP)",
    "whisper_transcript": "Voice Transcript (Whisper)",
}


def handle_routed_input(
    user_label: str,
    language_code: str,
    camera_input=None,
    file_uploader=None,
    audio_input=None,
    extra_user_audio: bytes = b"",
):
    """
    Route camera, uploaded file, or voice input via src/input_router.py, save
    extracted text to session_state, and append quick-reply buttons to chat.
    """
    user_msg = {"role": "user", "content": user_label}
    if extra_user_audio:
        user_msg["audio_bytes"] = extra_user_audio
        user_msg["audio_format"] = "audio/wav"
    st.session_state["messages"].append(user_msg)

    with st.spinner("Analyzing your input..."):
        try:
            routed = route_input(
                camera_input=camera_input,
                file_uploader=file_uploader,
                audio_input=audio_input,
                languages=[language_code],
            )
        except ValueError as exc:
            st.session_state["messages"].append(
                {"role": "assistant", "content": f"Could not process input: {exc}"}
            )
            return
        except Exception as exc:
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": f"Something went wrong while analyzing your input: {exc}",
                }
            )
            return

    st.session_state["extracted_context"] = routed["text"]
    route_heading = ROUTE_TITLES.get(routed["route"], "Detected Content")
    assistant_content = (
        f"**{routed['assistant_message']}**\n\n"
        f"*{route_heading}:*\n\n{routed['text']}"
    )
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": assistant_content,
            "extracted_text": routed["text"],
            "source_text": routed["text"],
            "quick_replies": routed["quick_replies"],
        }
    )


# 3. Sidebar Accessibility Toolbar
with st.sidebar:
    st.header("Accessibility Toolbar")

    dyslexia_font = st.toggle(
        "Dyslexia-friendly font",
        value=False,
        help="Switches to Atkinson Hyperlegible for clearer letter shapes.",
    )
    high_contrast = st.toggle(
        "High contrast",
        value=False,
        help="Uses pure black and high-visibility yellow borders.",
    )
    text_size = st.slider(
        "Text size (px)",
        min_value=14,
        max_value=28,
        value=17,
        step=1,
    )
    letter_spacing = st.slider(
        "Letter spacing (px)",
        min_value=0.0,
        max_value=3.0,
        value=0.2,
        step=0.2,
        help="Adds breathing room between letters to reduce visual crowding.",
    )

    st.divider()
    st.subheader("Assistant Settings")

    simplify_level = st.select_slider(
        "Simplify level",
        options=list(SIMPLIFY_LEVELS.keys()),
        value="Medium",
    )
    selected_language = st.selectbox(
        "Language",
        options=list(SUPPORTED_LANGUAGES.keys()),
        index=0,
    )
    language_code = resolve_language_code(selected_language)
    slow_speech = st.checkbox("Slower speech speed", value=False)

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = [WELCOME_MESSAGE]
        st.session_state["extracted_context"] = ""
        st.session_state["pending_prompt"] = None
        st.session_state["pending_source_text"] = None
        st.rerun()

apply_accessibility_css(
    dyslexia_font=dyslexia_font,
    high_contrast=high_contrast,
    text_size=text_size,
    letter_spacing=letter_spacing,
)

# 4. Hero Header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">ACCESSABLE STUDIO</div>
        <h1 class="hero-title">AccessAble Studio</h1>
        <p class="hero-subtitle">
            Read documents, describe photos, transcribe voice notes, and ask
            questions powered by Qwen2.5-1.5B-Instruct with exact fact preservation.
        </p>
        <div class="hero-pills">
            <span class="hero-pill">EasyOCR Documents &amp; PDFs</span>
            <span class="hero-pill">BLIP Photo Captions</span>
            <span class="hero-pill">Whisper Voice Notes</span>
            <span class="hero-pill">Streaming Grounded Q&amp;A</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 5. Three Input Tabs Above the Chat: Camera, Upload, Voice
tab_camera, tab_upload, tab_voice = st.tabs(["Camera", "Upload", "Voice"])

with tab_camera:
    st.caption("Take a photo of a letter, sign, or object. I'll read text or describe the scene.")
    camera_photo = st.camera_input("Capture document photo", label_visibility="collapsed")
    if st.button("Analyze camera photo", key="btn_cam_route"):
        if camera_photo is None:
            st.warning("Take a photo first using the camera above.")
        else:
            handle_routed_input(
                user_label="📷 Captured a camera photo.",
                language_code=language_code,
                camera_input=camera_photo,
            )
            st.rerun()

with tab_upload:
    st.caption("Upload an image (PNG/JPG), PDF document, or audio file (WAV/MP3).")
    uploaded_file = st.file_uploader(
        "Upload PNG, JPG, PDF, or audio",
        type=["png", "jpg", "jpeg", "pdf", "wav", "mp3", "m4a", "ogg"],
        label_visibility="collapsed",
    )
    if st.button("Analyze uploaded file", key="btn_up_route"):
        if uploaded_file is None:
            st.warning("Please choose a file first.")
        else:
            handle_routed_input(
                user_label=f"📄 Uploaded `{uploaded_file.name}`.",
                language_code=language_code,
                file_uploader=uploaded_file,
            )
            st.rerun()

with tab_voice:
    st.caption("Record a voice note—I'll transcribe it with Whisper so you can ask questions about it.")
    voice_clip = st.audio_input("Record your voice", label_visibility="collapsed")
    if st.button("Transcribe voice note", key="btn_voice_route"):
        if voice_clip is None:
            st.warning("Record a voice clip first using the microphone button above.")
        else:
            handle_routed_input(
                user_label="🎙️ Recorded a voice note.",
                language_code=language_code,
                audio_input=voice_clip,
                extra_user_audio=voice_clip.getvalue(),
            )
            st.rerun()

# 6. Main Chat History Display
for idx, msg in enumerate(st.session_state["messages"]):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # 4 quick-reply buttons trigger prompts into the streaming chat
        if msg.get("quick_replies") and msg.get("source_text"):
            btn_cols = st.columns(len(msg["quick_replies"]))
            for col_idx, action_label in enumerate(msg["quick_replies"]):
                with btn_cols[col_idx]:
                    if st.button(action_label, key=f"qr_{idx}_{col_idx}", use_container_width=True):
                        st.session_state["pending_prompt"] = build_quick_reply_prompt(
                            action=action_label,
                            simplify_level=simplify_level,
                            target_language=selected_language,
                        )
                        st.session_state["pending_source_text"] = msg["source_text"]
                        st.session_state["extracted_context"] = msg["source_text"]
                        st.rerun()

        if msg.get("grade_before") is not None and msg.get("grade_after") is not None:
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Original Grade Level", msg["grade_before"])
            with m2:
                st.metric("Simplified Grade Level", msg["grade_after"])

        dl_cols = st.columns(2)
        if msg.get("extracted_text"):
            with dl_cols[0]:
                st.download_button(
                    label="Download text (.txt)",
                    data=msg["extracted_text"],
                    file_name="extracted_text.txt",
                    mime="text/plain",
                    key=f"dl_ext_{idx}",
                )
        if msg.get("simplified_text"):
            with dl_cols[1]:
                st.download_button(
                    label="Download result (.txt)",
                    data=msg["simplified_text"],
                    file_name="simplified_text.txt",
                    mime="text/plain",
                    key=f"dl_simp_{idx}",
                )

        if msg.get("audio_bytes"):
            audio_fmt = msg.get("audio_format", "audio/mp3")
            st.audio(msg["audio_bytes"], format=audio_fmt)
            if audio_fmt == "audio/mp3":
                st.download_button(
                    label="Download audio (.mp3)",
                    data=msg["audio_bytes"],
                    file_name="accessable_studio_audio.mp3",
                    mime="audio/mp3",
                    key=f"dl_mp3_{idx}",
                )

        speech_source = msg.get("simplified_text") or msg.get("extracted_text") or ""
        if msg["role"] == "assistant" and speech_source and not msg.get("audio_bytes"):
            if st.button("🔊 Read aloud", key=f"read_aloud_{idx}"):
                with st.spinner(f"Generating {selected_language} audio..."):
                    try:
                        msg["audio_bytes"] = text_to_speech(
                            speech_source,
                            language=selected_language,
                            slow=slow_speech,
                        )
                        msg["audio_format"] = "audio/mp3"
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not generate audio: {exc}")

# 7. Streaming Chat Input & Quick-Reply Prompt Execution
typed_prompt = st.chat_input("Ask a question about the extracted content...")
queued_prompt = st.session_state["pending_prompt"]
active_prompt = typed_prompt or queued_prompt

if active_prompt:
    # Clear queued quick-reply prompt now that we are handling it
    st.session_state["pending_prompt"] = None
    context_text = (
        st.session_state.pop("pending_source_text", None)
        or st.session_state["extracted_context"]
    )

    with st.chat_message("user"):
        st.markdown(active_prompt)
    st.session_state["messages"].append({"role": "user", "content": active_prompt})

    with st.chat_message("assistant"):
        if not context_text.strip():
            no_content_msg = (
                "No content has been extracted yet. Please use the **Camera**, "
                "**Upload**, or **Voice** tabs above first, then ask me anything about it."
            )
            st.markdown(no_content_msg)
            st.session_state["messages"].append(
                {"role": "assistant", "content": no_content_msg}
            )
        else:
            try:
                # Stream Qwen2.5-1.5B-Instruct tokens live into the chat bubble
                prior_history = st.session_state["messages"][1:-1]
                answer = st.write_stream(
                    stream_chat_answer(
                        question=active_prompt,
                        extracted_content=context_text,
                        chat_history=prior_history,
                    )
                )
                before_scores = get_readability_metrics(context_text)
                after_scores = get_readability_metrics(answer)
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "simplified_text": answer,
                        "grade_before": before_scores["flesch_kincaid_grade"],
                        "grade_after": after_scores["flesch_kincaid_grade"],
                    }
                )
                st.rerun()
            except Exception as exc:
                err_msg = f"Could not generate an answer right now: {exc}"
                st.error(err_msg)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": err_msg}
                )
