"use strict";

// ── Konfiguration ─────────────────────────────────────────────────────────────
// Leere Basis-URL → relative Pfade → nginx proxied /offer zu pipecat-bot
const BOT_HTTP_URL = "";

// ── DOM ───────────────────────────────────────────────────────────────────────
const btnConnect    = document.getElementById("btn-connect");
const btnDisconnect = document.getElementById("btn-disconnect");
const statusBadge   = document.getElementById("status-badge");
const transcript    = document.getElementById("transcript");
const canvas        = document.getElementById("visualizer");
const ctx           = canvas.getContext("2d");

// ── State ─────────────────────────────────────────────────────────────────────
let pc        = null;   // RTCPeerConnection
let localStream = null; // Mikrofon
let audioCtx  = null;
let analyser  = null;
let animFrame = null;

// ── UI Helpers ────────────────────────────────────────────────────────────────
function setStatus(label, cls) {
  statusBadge.textContent = label;
  statusBadge.className   = "badge" + (cls ? " " + cls : "");
}

function addMessage(role, text) {
  // Hint-Absatz entfernen
  transcript.querySelector(".hint")?.remove();

  const wrap  = document.createElement("div");
  wrap.className = "msg " + role;
  const lbl   = document.createElement("div");
  lbl.className = "label";
  lbl.textContent = role === "user" ? "You" : "Bot";
  const body  = document.createElement("div");
  body.textContent = text;
  wrap.append(lbl, body);
  transcript.appendChild(wrap);
  transcript.scrollTop = transcript.scrollHeight;
}

// ── Audio-Visualizer ──────────────────────────────────────────────────────────
function startVisualizer(stream) {
  audioCtx = new AudioContext();
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 512;
  audioCtx.createMediaStreamSource(stream).connect(analyser);
  drawVisualizer();
}

function stopVisualizer() {
  if (animFrame) { cancelAnimationFrame(animFrame); animFrame = null; }
  if (audioCtx)  { audioCtx.close(); audioCtx = null; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function drawVisualizer() {
  animFrame = requestAnimationFrame(drawVisualizer);
  const buf = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteTimeDomainData(buf);

  ctx.fillStyle = "#0a0c14";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth   = 2;
  ctx.strokeStyle = "#6c63ff";
  ctx.beginPath();

  const sliceW = canvas.width / buf.length;
  let x = 0;
  for (let i = 0; i < buf.length; i++) {
    const y = (buf[i] / 128.0) * (canvas.height / 2);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    x += sliceW;
  }
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
}

// ── WebRTC ────────────────────────────────────────────────────────────────────
async function connect() {
  btnConnect.disabled = true;
  setStatus("Connecting…");

  try {
    localStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
  } catch (e) {
    alert("Microphone access denied: " + e.message);
    btnConnect.disabled = false;
    setStatus("Disconnected");
    return;
  }

  startVisualizer(localStream);

  pc = new RTCPeerConnection({ iceServers: [] });

  // Ausgehende Bot-Audio-Spur → Speaker
  const remoteAudio = new Audio();
  remoteAudio.autoplay = true;
  pc.ontrack = (evt) => {
    if (evt.streams[0]) {
      remoteAudio.srcObject = evt.streams[0];
      setStatus("Verbunden", "connected");
    }
  };

  pc.oniceconnectionstatechange = () => {
    if (["disconnected", "failed", "closed"].includes(pc.iceConnectionState)) {
      disconnect();
    }
  };

  // Pipecat erwartet Opus-Mikrofonspur
  localStream.getAudioTracks().forEach(t => pc.addTrack(t, localStream));

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);

  // ICE-Kandidaten abwarten (trickle-ICE ggf. überspringen für LAN)
  await waitForICEGathering(pc);

  let answer;
  try {
    const resp = await fetch(`${BOT_HTTP_URL}/offer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp:  pc.localDescription.sdp,
        type: pc.localDescription.type,
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    answer = await resp.json();
  } catch (e) {
    console.error("Offer error:", e);
    alert("Failed to connect to bot: " + e.message);
    disconnect();
    return;
  }

  await pc.setRemoteDescription(new RTCSessionDescription(answer));

  btnDisconnect.disabled = false;
  setStatus("Connected", "connected");
  addMessage("bot", "Hello! How can I help you?");
}

function waitForICEGathering(pc) {
  return new Promise(resolve => {
    if (pc.iceGatheringState === "complete") { resolve(); return; }
    const check = () => {
      if (pc.iceGatheringState === "complete") {
        pc.removeEventListener("icegatheringstatechange", check);
        resolve();
      }
    };
    pc.addEventListener("icegatheringstatechange", check);
    // Timeout: nach 3s weitermachen auch ohne complete
    setTimeout(resolve, 3000);
  });
}

function disconnect() {
  if (localStream) { localStream.getTracks().forEach(t => t.stop()); localStream = null; }
  if (pc)          { pc.close(); pc = null; }
  stopVisualizer();

  btnConnect.disabled    = false;
  btnDisconnect.disabled = true;
  setStatus("Disconnected");
}

// ── Button Events ─────────────────────────────────────────────────────────────
btnConnect.addEventListener("click", connect);
btnDisconnect.addEventListener("click", disconnect);
