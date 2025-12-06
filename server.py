import os
import copy
import tempfile
from typing import Dict, List

from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import torch
from pydub import AudioSegment

from vibevoice.modular.modeling_vibevoice_streaming_inference import (
    VibeVoiceStreamingForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_streaming_processor import (
    VibeVoiceStreamingProcessor,
)


MODEL_PATH = os.environ.get("MODEL_PATH", "microsoft/VibeVoice-Realtime-0.5B")
MODEL_DEVICE_ENV = os.environ.get("MODEL_DEVICE", "cuda").lower()
VOICE_DIR = os.environ.get("VOICE_DIR", "/app/voices/streaming_model")
DEFAULT_SPEAKER = os.environ.get("DEFAULT_SPEAKER", "en-Frank_man")
DEFAULT_CFG_SCALE = float(os.environ.get("CFG_SCALE", "1.5"))

app = Flask(__name__)
CORS(app)


class VoiceMapper:
    """Scan voice prompt .pt files and expose them as 'voices' / styles."""

    def __init__(self, voices_dir: str):
        self.voices_dir = voices_dir
        self.voice_presets: Dict[str, str] = {}
        self.available_voices: Dict[str, str] = {}
        self.setup_voice_presets()

    def setup_voice_presets(self):
        if not os.path.isdir(self.voices_dir):
            print(f"[VoiceMapper] Voices directory not found at {self.voices_dir}")
            self.voice_presets = {}
            self.available_voices = {}
            self.display_voices = []
            return

        pt_files = [
            f
            for f in os.listdir(self.voices_dir)
            if f.lower().endswith(".pt")
            and os.path.isfile(os.path.join(self.voices_dir, f))
        ]

        presets = {}
        display_names = []
        for pt in sorted(pt_files):
            name = os.path.splitext(pt)[0]
            full_path = os.path.join(self.voices_dir, pt)
            presets[name] = full_path
            
            # Extract clean display name (remove prefix, keep the name_gender format)
            if "-" in name:
                display_name = name.split("-", 1)[-1]
            else:
                display_name = name
            
            # Only add to display list if not already there
            if display_name not in display_names:
                display_names.append(display_name)
            
            # Add aliases for matching but keep internal mapping
            alias = display_name
            if "_" in alias:
                short_alias = alias.split("_")[0]
                presets.setdefault(short_alias, full_path)
            if "-" in name:
                presets.setdefault(name, full_path)

        self.voice_presets = presets
        self.available_voices = {
            n: p for n, p in self.voice_presets.items() if os.path.exists(p)
        }
        self.display_voices = display_names

        print(
            f"[VoiceMapper] Found {len(pt_files)} voice files in {self.voices_dir}"
        )
        print(
            "[VoiceMapper] Display voices: "
            + ", ".join(self.display_voices)
        )

    def list_voices(self) -> List[str]:
        return self.display_voices

    def get_voice_path(self, speaker_name: str) -> str:
        if not self.available_voices:
            raise RuntimeError("No voice presets found in VOICE_DIR")

        if speaker_name in self.available_voices:
            return self.available_voices[speaker_name]

        speaker_lower = speaker_name.lower()
        for preset_name, path in self.available_voices.items():
            if preset_name.lower() in speaker_lower or speaker_lower in preset_name.lower():
                return path

        # fallback: first voice
        first = list(self.available_voices.values())[0]
        print(
            f"[VoiceMapper] No voice preset match for '{speaker_name}', using default {first}"
        )
        return first


def select_device() -> str:
    dev = MODEL_DEVICE_ENV
    if dev == "cuda" and torch.cuda.is_available():
        return "cuda"
    if dev in ("mps", "mpx") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


print(f"[Startup] MODEL_PATH={MODEL_PATH}")
device = select_device()
print(f"[Startup] Using device: {device}")

if device == "cuda":
    load_dtype = torch.bfloat16
    attn_impl = "flash_attention_2"
    device_map = "cuda"
elif device == "mps":
    load_dtype = torch.float32
    attn_impl = "sdpa"
    device_map = None
else:
    load_dtype = torch.float32
    attn_impl = "sdpa"
    device_map = "cpu"

print(f"[Startup] torch_dtype={load_dtype}, attn_impl={attn_impl}, device_map={device_map}")

print("[Startup] Loading processor & model...")
processor = VibeVoiceStreamingProcessor.from_pretrained(MODEL_PATH)

try:
    model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
        MODEL_PATH,
        torch_dtype=load_dtype,
        device_map=device_map,
        attn_implementation=attn_impl,
    )
except Exception as e:
    if attn_impl == "flash_attention_2":
        print("[Startup] flash_attention_2 failed; retrying with SDPA. Error: ", e)
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            MODEL_PATH,
            torch_dtype=load_dtype,
            device_map=device_map,
            attn_implementation="sdpa",
        )
    else:
        raise

if device == "mps":
    model.to("mps")

model.eval()
# fewer DDPM steps for speed
model.set_ddpm_inference_steps(num_steps=5)

voice_mapper = VoiceMapper(VOICE_DIR)

# Simple in-memory 'prompt memory' keyed by session_id
SESSION_HISTORY: Dict[str, List[str]] = {}


def build_full_script(text: str, session_id: str | None, use_memory: bool) -> str:
    text = (text or "").strip()
    if not session_id or not use_memory:
        # no memory, just this text
        return text

    # Store in history for tracking, but only return the current text
    # The model should only speak the new text, not repeat previous text
    history = SESSION_HISTORY.setdefault(session_id, [])
    history.append(text)

    # keep last N turns to avoid unbounded growth
    MAX_TURNS = 20
    if len(history) > MAX_TURNS:
        history[:] = history[-MAX_TURNS:]

    # Return only the current text, not the concatenated history
    return text


@app.route("/")
def index():
    return send_file("static/index.html")


@app.route("/voices", methods=["GET"])
def voices():
    try:
        voices = voice_mapper.list_voices()
        return jsonify({"voices": voices, "default": DEFAULT_SPEAKER})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/tts", methods=["POST"])
def tts():
    payload = request.get_json(force=True, silent=True) or {}
    text = payload.get("text", "")
    speaker_name = payload.get("speaker_name") or DEFAULT_SPEAKER
    session_id = payload.get("session_id")
    use_memory = bool(payload.get("use_memory", True))

    if not text.strip():
        return jsonify({"error": "No text provided"}), 400

    full_script = build_full_script(text, session_id, use_memory)
    if not full_script.strip():
        return jsonify({"error": "Empty script after processing"}), 400

    try:
        voice_path = voice_mapper.get_voice_path(speaker_name)
    except Exception as e:
        return jsonify({"error": f"Voice error: {e}"}), 500

    try:
        target_device = device
        all_prefilled_outputs = torch.load(
            voice_path, map_location=target_device, weights_only=False
        )

        inputs = processor.process_input_with_cached_prompt(
            text=full_script,
            cached_prompt=all_prefilled_outputs,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )

        for k, v in inputs.items():
            if torch.is_tensor(v):
                inputs[k] = v.to(target_device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=DEFAULT_CFG_SCALE,
            tokenizer=processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            all_prefilled_outputs=copy.deepcopy(all_prefilled_outputs)
            if all_prefilled_outputs is not None
            else None,
        )

        if not outputs.speech_outputs or outputs.speech_outputs[0] is None:
            return jsonify({"error": "No audio generated"}), 500

        speech_tensor = outputs.speech_outputs[0]

        # Save to temp WAV using processor helper
        wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(wav_fd)
        processor.save_audio(speech_tensor, output_path=wav_path)

        # Convert WAV -> MP3
        mp3_path = wav_path.replace(".wav", ".mp3")
        audio = AudioSegment.from_wav(wav_path)
        audio.export(mp3_path, format="mp3")

        # Note: we leave cleanup of temp files to an external housekeeping process
        # to avoid deleting before send_file finishes.
        return send_file(
            mp3_path,
            mimetype="audio/mpeg",
            as_attachment=False,
            download_name="speech.mp3",
        )
    except Exception as e:
        return jsonify({"error": f"Generation error: {e}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
