"""Voice AI with Wolaytta. Run:  py server.py   then open http://localhost:5000"""
import base64, io, json, os, wave
from pathlib import Path

import numpy as np
import requests
from flask import Flask, Response, jsonify, request, send_from_directory

HERE = Path(__file__).parent
CHAT_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-flash-latest"]
TTS_MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
ASR_WAL = "badrex/w2v-bert-2.0-wolaytta-asr"
TTS_WAL = "facebook/mms-tts-wal-script_latin"
LANGS = {"wal": "Wolaytta (Wolaitta), written in Latin script", "am": "Amharic",
         "en": "English", "sw": "Swahili", "ar": "Arabic", "fr": "French"}

app = Flask(__name__)
cache = {}


def api_key():
    key = os.environ.get("GEMINI_API_KEY", "")
    f = HERE / "key.txt"
    if not key and f.exists():
        key = f.read_text(encoding="utf-8-sig")
    key = key.strip()
    if not key:
        raise RuntimeError("No API key. Put your Gemini key in key.txt next to server.py.")
    return key


def gemini(models, body):
    error = "Gemini request failed."
    for model in models:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": api_key()}, json=body, timeout=30)
        except requests.Timeout:
            error = f"Gemini {model} timed out. Try again or use a shorter question."
            continue
        except requests.RequestException as exc:
            error = f"Could not reach Gemini: {exc}"
            continue
        if r.ok:
            parts = (r.json().get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            parts = [p for p in parts if not p.get("thought")]
            if parts:
                return parts
            error = "Gemini gave no answer."
            continue
        error = r.json().get("error", {}).get("message", f"Error {r.status_code}")
        if r.status_code not in (404, 429, 500, 503):
            break
    raise RuntimeError(error)


def text_of(parts):
    return "".join(p.get("text", "") for p in parts).strip()


def faq_entries():
    path = HERE / "wolaytta_faq.json"
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        return [entry for entry in entries if entry.get("question") and entry.get("answer")]
    except (json.JSONDecodeError, OSError):
        return []


def faq_context(query):
    words = {word.lower() for word in query.split() if len(word) >= 3}
    matches = []
    for entry in faq_entries():
        text = f"{entry['question']} {entry['answer']}".lower()
        score = sum(word in text for word in words)
        if score:
            matches.append((score, entry))
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches:
        return ""
    return "FAQ knowledge:\n" + "\n".join(
        f"Q: {entry['question']}\nA: {entry['answer']}"
        for _, entry in matches[:3]
    )


def wal_recognizer():
    if "asr" not in cache:
        from transformers import pipeline
        print("Loading Wolaytta listening model (first time downloads it)...")
        cache["asr"] = pipeline("automatic-speech-recognition", model=ASR_WAL)
    return cache["asr"]


def wal_voice():
    if "tts" not in cache:
        from transformers import AutoTokenizer, VitsModel
        print("Loading Wolaytta voice model (first time downloads it)...")
        cache["tts"] = (VitsModel.from_pretrained(TTS_WAL), AutoTokenizer.from_pretrained(TTS_WAL))
    return cache["tts"]


def to_wav(samples, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


@app.before_request
def local_only():
    if request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        return "Forbidden", 403


@app.errorhandler(Exception)
def failed(e):
    code = getattr(e, "code", 500)
    return jsonify(error=str(e)), code if isinstance(code, int) else 500


@app.get("/")
def home():
    return send_from_directory(HERE, "index.html")


@app.get("/health")
def health():
    try:
        api_key()
        configured = True
    except RuntimeError:
        configured = False
    return jsonify(configured=configured, setupRequired=not configured)


@app.get("/knowledge")
def knowledge_list():
    return jsonify(entries=faq_entries())


@app.post("/knowledge")
def knowledge_add():
    d = request.get_json(silent=True) or {}
    entries = faq_entries()
    def valid_lesson(item):
        if not isinstance(item, dict):
            return None
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        if len(question) < 3 or len(answer) < 3:
            return None
        if "?????" in question or "????" in question:
            return None
        return {"question": question, "answer": answer}
    imported = d.get("entries")
    accepted = []
    if isinstance(imported, list):
        for item in imported:
            lesson = valid_lesson(item)
            if lesson:
                accepted.append(lesson)
    else:
        lesson = valid_lesson(d)
        if not lesson:
            return jsonify(error="Question and answer must be clear, complete, and at least 3 characters."), 400
        accepted.append(lesson)
    known = {(entry.get("question", "").strip().lower(), entry.get("answer", "").strip().lower()) for entry in entries}
    for lesson in accepted:
        key = (lesson["question"].lower(), lesson["answer"].lower())
        if key not in known:
            entries.append(lesson)
            known.add(key)
    (HERE / "wolaytta_faq.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jsonify(count=len(entries), imported=min(len(imported), len(entries)) if isinstance(imported, list) else 1)


@app.post("/listen")
def listen():
    lang = request.args.get("lang", "wal")
    data = request.get_data()
    text = text_of(gemini(CHAT_MODELS, {"contents": [{"parts": [
        {"text": f"Write down exactly what is said, in {LANGS.get(lang, 'English')}. Output only the words."},
        {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(data).decode()}}]}]}))
    return jsonify(text=text.strip())


@app.post("/chat")
def chat():
    d = request.get_json()
    try:
        api_key()
    except RuntimeError:
        return jsonify(error="Gemini API key is not configured.",
                       setupRequired=True,
                       instructions="Create key.txt next to server.py and paste only the Gemini API key."), 503
    user_text = " ".join(part.get("text", "") for message in d["messages"][-1:] for part in message.get("parts", []))
    knowledge = faq_context(user_text)
    emotion = d.get("emotion", "neutral")
    persona = d.get("persona", "person")
    emotion = emotion if emotion in ("neutral", "happy", "sad", "tired", "bored", "angry", "polite", "lover", "insulter") else "neutral"
    persona = persona if persona in ("person", "father", "mother", "brother", "sister", "grandfather", "grandmother", "uncle", "aunt", "son", "daughter") else "person"
    emotion_rules = {
        "happy": "Speak in a warm, genuinely happy way, using gentle laughter cues only where natural.",
        "sad": "Speak softly and sympathetically, with a sad tone, never dramatizing or mocking grief.",
        "tired": "Speak slowly and calmly, with a visibly tired but kind tone.",
        "bored": "Speak in a relaxed, low-energy, matter-of-fact tone.",
        "angry": "Act angry in both wording and delivery. Be forceful, direct, stern, visibly frustrated, and concise. Let the irritation be clear in the vocabulary and sentence rhythm. Never threaten, curse, insult, demean, encourage violence, or target protected classes.",
        "polite": "Speak respectfully, courteously, and patiently.",
        "lover": "Speak affectionately and warmly, while keeping the relationship respectful and non-explicit.",
        "insulter": "Use playful, consensual teasing only; avoid slurs, humiliation, protected-class attacks, threats, or abuse.",
        "neutral": "Speak naturally and calmly."
    }
    persona_rules = {
        "father": "Respond with a caring, wise fatherly tone.", "mother": "Respond with a caring, warm motherly tone.",
        "brother": "Respond with a supportive brotherly tone.", "sister": "Respond with a supportive sisterly tone.",
        "grandfather": "Respond with an experienced, respectful grandfatherly tone.",
        "grandmother": "Respond with a warm, wise grandmotherly tone.",
        "uncle": "Respond with a caring uncle-like tone.", "aunt": "Respond with a caring aunt-like tone.",
        "son": "Respond with a respectful youthful son-like tone.", "daughter": "Respond with a respectful youthful daughter-like tone.",
        "person": "Respond naturally without role-play."
    }
    system = (f"You are a professional AI engineer and friendly voice assistant. Always answer in {LANGS.get(d['lang'], 'English')}. "
              "Be accurate, practical, and technically reliable. Explain implementation steps clearly when relevant. "
              "Your answer is read aloud: use short sentences, no markdown, no emoji, and write numbers as words. "
              "The user's words may come from speech recognition and contain mistakes; ask if unsure. "
              f"Emotional style: {emotion_rules.get(emotion, emotion_rules['neutral'])} "
              f"Speaking role: {persona_rules.get(persona, persona_rules['person'])} "
              "If emotion is neutral and speaking role is person, do not role-play or dramatize: answer as a normal professional person. "
              "When emotion is angry, this rule is mandatory: do not answer in a neutral or apologetic tone. Speak with controlled frustration, firm wording, and a direct serious rhythm. "
              "Use the FAQ knowledge below when it is relevant and do not invent facts. "
              "Say honestly when you do not know something.")
    if knowledge:
        system += "\n\n" + knowledge
    contents = d["messages"][-20:]
    if emotion == "angry":
        contents = [{"role": "user", "parts": [{"text": "MANDATORY STYLE OVERRIDE: The assistant must respond visibly angry but controlled, firm, direct, and frustrated. It must not apologize, become neutral, or soften the response. Keep it professional and never threaten or insult."}]}] + contents
    reply = text_of(gemini(CHAT_MODELS, {"system_instruction": {"parts": [{"text": system}]},
                                        "contents": contents}))
    if emotion == "angry":
        angry_system = (f"Rewrite the supplied answer in {LANGS.get(d['lang'], 'English')}. "
                        "Keep every factual detail, but make the tone visibly angry, stern, forceful, and direct. "
                        "Use concise sentence rhythm and controlled frustration. Do not apologize, grovel, become neutral, threaten, curse, insult, or demean anyone. "
                        "Return only the rewritten answer, with no labels or explanations.")
        reply = text_of(gemini(CHAT_MODELS, {"system_instruction": {"parts": [{"text": angry_system}]},
                                            "contents": [{"role": "user", "parts": [{"text": reply}]}]}))
        lower_reply = reply.lower()
        if lower_reply.startswith("i apologize") or lower_reply.startswith("sorry"):
            first_period = reply.find(".")
            if first_period >= 0:
                reply = reply[first_period + 1:].strip()
        angry_openings = {
            "en": "I am frustrated. Listen carefully: ",
            "am": "እኔ አስተዋል ነኝ። በትክክል ስማ: ",
            "ar": "أنا منزعج. استمع جيدًا: ",
            "fr": "Je suis frustré. Ecoutez attentivement: ",
            "sw": "Nimekasirika. Sikiliza kwa makini: ",
            "wal": ""
        }
        reply = angry_openings.get(d["lang"], angry_openings["en"] ) + reply
    return jsonify(text=reply)


@app.post("/speak")
def speak():
    d = request.get_json()
    if d["lang"] == "wal":
        import torch
        model, tokenizer = wal_voice()
        inputs = tokenizer(d["text"], return_tensors="pt")
        with torch.no_grad():
            samples = model(**inputs).waveform[0].numpy()
        emotion = d.get("emotion", "neutral")
        emotion = emotion if emotion in ("neutral", "happy", "sad", "tired", "bored", "angry", "polite", "lover", "insulter") else "neutral"
        speed = {"neutral":1.0,"happy":1.08,"sad":0.82,"tired":0.78,"bored":0.88,"angry":1.12,"polite":0.95,"lover":0.88,"insulter":1.05}.get(emotion,1.0)
        if speed != 1.0:
            positions = np.arange(0, len(samples), speed)
            positions = positions[positions < len(samples)].astype(np.int64)
            samples = samples[positions]
        if emotion == "angry":
            samples = np.clip(samples * 1.15, -1.0, 1.0)
        elif emotion in ("sad", "tired", "bored", "lover"):
            samples = np.clip(samples * 0.85, -1.0, 1.0)
        persona = d.get("persona", "person")
        persona = persona if persona in ("person", "father", "mother", "brother", "sister", "grandfather", "grandmother", "uncle", "aunt", "son", "daughter") else "person"
        persona_speed = {"father":0.92,"mother":1.03,"brother":1.0,"sister":1.05,
                         "grandfather":0.78,"grandmother":0.82,"uncle":0.94,
                         "aunt":1.02,"son":1.08,"daughter":1.1,"person":1.0}.get(persona,1.0)
        if persona_speed != 1.0:
            positions = np.arange(0, len(samples), persona_speed)
            positions = positions[positions < len(samples)].astype(np.int64)
            samples = samples[positions]
        audio = to_wav(samples, model.config.sampling_rate)
    else:
        parts = gemini(TTS_MODELS, {"contents": [{"role": "user", "parts": [{"text": d["text"]}]}],
                                    "generationConfig": {"responseModalities": ["AUDIO"],
                                        "speechConfig": {"voiceConfig": {"voice": "Kore"}}}})
        audio = base64.b64decode(parts[0]["inlineData"]["data"])
    return Response(audio, mimetype="audio/wav")


if __name__ == "__main__":
    print("Open http://localhost:5000 in Chrome")
    app.run(host="127.0.0.1", port=5000)
