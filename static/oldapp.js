let sessionId = window.localStorage.getItem("vibevoice_session_id");
if (!sessionId) {
    sessionId = Math.random().toString(36).slice(2) + Date.now().toString(36);
    window.localStorage.setItem("vibevoice_session_id", sessionId);
}

const voiceSelect = document.getElementById("voiceSelect");
const useMemory = document.getElementById("useMemory");
const textArea = document.getElementById("text");
const statusEl = document.getElementById("status");
const player = document.getElementById("player");
const downloadLink = document.getElementById("downloadLink");
const generateBtn = document.getElementById("generateBtn");

async function loadVoices() {
    try {
        const res = await fetch("/voices");
        if (!res.ok) throw new Error("Failed to fetch voices");
        const data = await res.json();
        voiceSelect.innerHTML = "";
        if (Array.isArray(data.voices)) {
            data.voices.forEach(v => {
                const opt = document.createElement("option");
                opt.value = v;
                opt.textContent = v;
                voiceSelect.appendChild(opt);
            });
        }
        if (data.default && data.voices && data.voices.includes(data.default)) {
            voiceSelect.value = data.default;
        }
    } catch (err) {
        console.error(err);
        statusEl.textContent = "Error loading voices";
    }
}

async function generate() {
    const text = textArea.value || "";
    if (!text.trim()) {
        alert("Please enter some text.");
        return;
    }

    statusEl.textContent = "Generating...";
    generateBtn.disabled = true;
    player.src = "";
    downloadLink.style.display = "none";

    try {
        const res = await fetch("/tts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                text,
                speaker_name: voiceSelect.value,
                session_id: sessionId,
                use_memory: useMemory.checked
            })
        });

        if (!res.ok) {
            const errText = await res.text();
            console.error("TTS error:", errText);
            statusEl.textContent = "Error from server";
            return;
        }

        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        player.src = url;
        player.play().catch(() => {});

        downloadLink.href = url;
        downloadLink.style.display = "inline-block";
        statusEl.textContent = "Done.";
    } catch (err) {
        console.error(err);
        statusEl.textContent = "Error generating speech";
    } finally {
        generateBtn.disabled = false;
    }
}

generateBtn.addEventListener("click", generate);
window.addEventListener("load", loadVoices);
