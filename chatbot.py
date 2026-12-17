"""Floating medical-information chatbot.

Works without a key (built-in answers). With GROQ_API_KEY in Streamlit secrets
it answers general medical questions using an AI model.
"""
import json
import re
import urllib.request

import streamlit as st

MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are the DermaBot health information assistant in a student project.
Reply in the user's language and script (English, Urdu or Roman Urdu). Keep answers short and simple.
Return a greeting such as salam politely.
Give general health information only. Never diagnose, never prescribe, never give medicine doses.
Say when to see a doctor. For emergencies (chest pain, breathing trouble, stroke signs, heavy bleeding,
unconsciousness, poisoning, thoughts of self-harm) first tell the user to call 1122 or go to the nearest hospital.
Politely decline topics that are not about health."""

GREETING = re.compile(r"\b(a?s+ala+m\w*|aoa|hello|hi|hey)\b|السلام|سلام", re.I)

URGENT = re.compile(
    r"chest pain|can'?t breathe|breathing|saans|seene? (mein|me) dard|stroke|unconscious|behosh|"
    r"heavy bleeding|poison|zeher|suicid|khudkushi|kill myself", re.I)

ANSWERS = [
    (r"melanoma|\bmel\b", "Melanoma is a serious skin cancer of pigment cells. Early treatment matters a lot, "
     "so a new or changing mole should be seen by a dermatologist soon."),
    (r"basal|\bbcc\b", "Basal cell carcinoma is a common, usually slow-growing skin cancer. It still needs "
     "treatment by a doctor."),
    (r"actinic|akiec", "Actinic keratosis is a rough patch from sun damage that can turn into cancer. "
     "A doctor can treat it."),
    (r"mole|nevus|\bnv\b|\btil\b", "Most moles are harmless. See a doctor if one changes in size, shape or colour, "
     "bleeds or itches."),
    (r"abcde|warning|alamat|symptom", "Mole warning signs (ABCDE): Asymmetry, uneven Border, more than one Colour, "
     "Diameter over 6 mm, Evolving (changing)."),
    (r"sun|dhoop|spf|protect|bachao", "Protect your skin: use SPF 30+ sunscreen, cover up, wear a hat, "
     "and avoid strong midday sun."),
    (r"cancer|kainsar", "Skin cancer is often treatable when found early. Watch for spots that are new, "
     "changing, bleeding or not healing, and show them to a dermatologist."),
]

FALLBACK = ("I can answer about moles, melanoma, other skin spots, warning signs and sun protection. "
            "For other health questions, please ask a doctor.")


def offline_reply(text):
    for pattern, answer in ANSWERS:
        if re.search(pattern, text, re.I):
            return answer
    return None


def get_key():
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets file
        return None


def ai_reply(history, key):
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + history[-8:],
        "max_completion_tokens": 900,
        "reasoning_effort": "low",
    }
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "DermaVision/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def reply(history):
    text = history[-1]["content"]
    hello = "Wa alaikum assalam! " if GREETING.search(text) else ""
    if URGENT.search(text):
        return hello + "This may be an emergency. Call 1122 now or go to the nearest hospital, and tell someone near you."
    key = get_key()
    if key:
        try:
            return ai_reply(history, key)
        except Exception:
            pass  # fall back to the built-in answers
    answer = offline_reply(text)
    if answer:
        return hello + answer
    return hello + ("How can I help you?" if hello else FALLBACK)


@st.fragment
def chat_panel():
    history = st.session_state.setdefault("chat", [])
    st.markdown("**DermaBot**")
    st.caption("General information, not a diagnosis. Do not share personal details.")
    box = st.container(height=300)
    question = st.chat_input("Salam likhein ya sawal poochein", max_chars=500)
    if question:
        history.append({"role": "user", "content": question})
        with st.spinner("..."):
            history.append({"role": "assistant", "content": reply(history)})
    with box:
        st.chat_message("assistant").write("Assalam o alaikum! Skin health ke baare mein kuch bhi poochein.")
        for message in history:
            st.chat_message(message["role"]).write(message["content"])


def chatbot():
    with st.popover("💬"):
        chat_panel()
