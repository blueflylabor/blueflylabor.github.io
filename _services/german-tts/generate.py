"""Generate static lesson audio using Azure Speech. Requires environment secrets."""
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parents[2] / "assets" / "german-audio"
key = os.environ["AZURE_SPEECH_KEY"]
region = os.environ["AZURE_SPEECH_REGION"]
if not re.fullmatch(r"[a-z0-9]+", region):
    raise ValueError("Invalid Azure region")
voice = "de-DE-ConradNeural"
lessons = json.loads((root / "lessons.json").read_text(encoding="utf-8"))
manifest = {}
for lesson in lessons:
    text = lesson["text"].strip()
    style = lesson.get("style", "")
    if style not in ("", "cheerful", "sad"):
        raise ValueError("Unsupported speaking style")
    digest = hashlib.sha256(json.dumps([voice, style, text], ensure_ascii=False).encode()).hexdigest()[:20]
    name = digest + ".mp3"
    target = root / name
    if not target.exists():
        content = escape(text)
        if style:
            content = f'<mstts:express-as style="{style}">{content}</mstts:express-as>'
        ssml = (f'<speak version="1.0" xml:lang="de-DE" '
                f'xmlns:mstts="https://www.w3.org/2001/mstts">'
                f'<voice name="{voice}">{content}</voice></speak>')
        request = urllib.request.Request(
            f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1",
            data=ssml.encode("utf-8"),
            headers={"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/ssml+xml",
                     "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
                     "User-Agent": "GermanLearningWebsite"},
            method="POST")
        with urllib.request.urlopen(request, timeout=60) as response:
            audio = response.read()
        if not audio:
            raise RuntimeError("Empty audio response")
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(audio)
        temporary.replace(target)
    manifest[text] = name
temporary = root / "manifest.tmp"
temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
temporary.replace(root / "manifest.json")
print(f"Prepared {len(manifest)} lesson recordings.")
