const firText = document.getElementById("firText");
const micBtn = document.getElementById("micBtn");
const micBtnLabel = document.getElementById("micBtnLabel");
const voiceStatus = document.getElementById("voiceStatus");
const crimeImage = document.getElementById("crimeImage");
const dropZone = document.getElementById("dropZone");
const selectedFile = document.getElementById("selectedFile");

const analyzeFirBtn = document.getElementById("analyzeFirBtn");
const aiAnalysisBtn = document.getElementById("aiAnalysisBtn");
const analyzeImageBtn = document.getElementById("analyzeImageBtn");

const firResult = document.getElementById("firResult");
const imageResult = document.getElementById("imageResult");
const aiResult = document.getElementById("aiResult");
const rawResult = document.getElementById("rawResult");
const dashboard = document.querySelector(".dashboard");
const annotatedPreviewWrap = document.getElementById("annotatedPreviewWrap");
const annotatedPreview = document.getElementById("annotatedPreview");
const riskPopup = document.getElementById("riskPopup");
const riskPopupMessage = document.getElementById("riskPopupMessage");
const dismissRiskPopup = document.getElementById("dismissRiskPopup");

const firCard = document.getElementById("firCard");
const aiCard = document.getElementById("aiCard");
const firRiskBadge = document.getElementById("firRiskBadge");
const aiRiskBadge = document.getElementById("aiRiskBadge");
const riskAlert = document.getElementById("riskAlert");
const highRiskBadge = document.getElementById("highRiskBadge");

const backendStatus = document.getElementById("backendStatus");
const aiStatus = document.getElementById("aiStatus");
const responseStatus = document.getElementById("responseStatus");

const firConfidenceLabel = document.getElementById("firConfidenceLabel");
const firConfidenceBar = document.getElementById("firConfidenceBar");
const aiConfidenceLabel = document.getElementById("aiConfidenceLabel");
const aiConfidenceBar = document.getElementById("aiConfidenceBar");
const mapStatus = document.getElementById("mapStatus");
const clearMapBtn = document.getElementById("clearMapBtn");
const historySearch = document.getElementById("historySearch");
const historyCrimeFilter = document.getElementById("historyCrimeFilter");
const historyRiskFilter = document.getElementById("historyRiskFilter");
const historyRefreshBtn = document.getElementById("historyRefreshBtn");
const historyMeta = document.getElementById("historyMeta");
const historyList = document.getElementById("historyList");

const API_BASE =
    window.location.protocol === "file:" ||
    (window.location.port && window.location.port !== "5000")
        ? "http://127.0.0.1:5000"
        : "";

const INDIA_CENTER = [22.9734, 78.6569];
let crimeMap = null;
let crimeLayer = null;
let markerCount = 0;

const SpeechRecognitionApi = window.SpeechRecognition || window.webkitSpeechRecognition;
let speechRecognizer = null;
let isVoiceListening = false;
let finalVoiceTranscript = "";
const AudioContextApi = window.AudioContext || window.webkitAudioContext;
let alertAudioContext = null;
let highAlertResetTimer = null;
let historySearchDebounce = null;

function initializeMap() {
    if (typeof L === "undefined") {
        mapStatus.textContent = "Map failed to load. Check internet/CDN access.";
        return;
    }

    crimeMap = L.map("crimeMap").setView(INDIA_CENTER, 5);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 19,
    }).addTo(crimeMap);

    crimeLayer = L.layerGroup().addTo(crimeMap);
}

function ensureCrimeLayer() {
    if (!crimeMap || typeof L === "undefined") {
        return null;
    }

    const validLayer =
        crimeLayer &&
        typeof crimeLayer.addLayer === "function" &&
        typeof crimeLayer.getLayers === "function" &&
        typeof crimeLayer.getBounds === "function" &&
        typeof crimeLayer.clearLayers === "function";

    if (!validLayer) {
        crimeLayer = L.layerGroup().addTo(crimeMap);
    }
    return crimeLayer;
}

function fitMapToCrimeLayer() {
    const layer = ensureCrimeLayer();
    if (!layer || typeof layer.getLayers !== "function" || typeof layer.getBounds !== "function") {
        return;
    }
    const layers = layer.getLayers();
    if (!Array.isArray(layers) || layers.length === 0) {
        return;
    }
    const bounds = layer.getBounds();
    if (bounds && typeof bounds.isValid === "function" && bounds.isValid()) {
        crimeMap.fitBounds(bounds.pad(0.25));
    }
}

function appendWithSpace(base, value) {
    const left = String(base || "").trim();
    const right = String(value || "").trim();
    if (!left) {
        return right;
    }
    if (!right) {
        return left;
    }
    return `${left} ${right}`;
}

function setVoiceStatus(message, isError = false) {
    if (!voiceStatus) {
        return;
    }
    voiceStatus.textContent = message;
    voiceStatus.classList.toggle("error", isError);
}

function updateMicUi(isListening) {
    if (!micBtn || !micBtnLabel) {
        return;
    }
    micBtn.classList.toggle("listening", isListening);
    micBtnLabel.textContent = isListening ? "Stop Voice Input" : "Start Voice Input";
    micBtn.setAttribute("aria-label", isListening ? "Stop voice input" : "Start voice input");
}

function stopVoiceRecognition(message) {
    if (speechRecognizer && isVoiceListening) {
        speechRecognizer.stop();
    }
    if (message) {
        setVoiceStatus(message);
    }
}

function setupVoiceInput() {
    if (!micBtn || !micBtnLabel || !voiceStatus || !firText) {
        return;
    }

    if (!SpeechRecognitionApi) {
        micBtn.disabled = true;
        setVoiceStatus("Voice input is not supported in this browser. Use Chrome or Edge.", true);
        return;
    }

    speechRecognizer = new SpeechRecognitionApi();
    speechRecognizer.continuous = true;
    speechRecognizer.interimResults = true;
    speechRecognizer.lang = "en-IN";

    speechRecognizer.onstart = () => {
        isVoiceListening = true;
        updateMicUi(true);
        setVoiceStatus("Listening... Speak FIR details clearly.");
    };

    speechRecognizer.onresult = (event) => {
        let interimTranscript = "";
        for (let index = event.resultIndex; index < event.results.length; index += 1) {
            const transcript = String(event.results[index][0]?.transcript || "").trim();
            if (!transcript) {
                continue;
            }
            if (event.results[index].isFinal) {
                finalVoiceTranscript = appendWithSpace(finalVoiceTranscript, transcript);
            } else {
                interimTranscript = appendWithSpace(interimTranscript, transcript);
            }
        }

        firText.value = appendWithSpace(finalVoiceTranscript, interimTranscript);
    };

    speechRecognizer.onerror = (event) => {
        const code = String(event.error || "").toLowerCase();
        let message = "Voice input failed. Please try again.";
        if (code === "not-allowed" || code === "service-not-allowed") {
            message = "Microphone permission denied. Please allow mic access and retry.";
        } else if (code === "no-speech") {
            message = "No speech detected. Please speak again.";
        } else if (code === "audio-capture") {
            message = "No microphone detected. Please connect a mic and retry.";
        }
        setVoiceStatus(message, true);
    };

    speechRecognizer.onend = () => {
        isVoiceListening = false;
        updateMicUi(false);
        if (!voiceStatus.classList.contains("error")) {
            const hasText = firText.value.trim().length > 0;
            setVoiceStatus(
                hasText
                    ? "Voice input completed. Review text, then click Analyze FIR."
                    : "Voice input stopped. Click mic to start again."
            );
        }
    };

    micBtn.addEventListener("click", () => {
        if (isVoiceListening) {
            stopVoiceRecognition("Stopping voice input...");
            return;
        }

        finalVoiceTranscript = firText.value.trim();
        setVoiceStatus("Starting microphone...");
        voiceStatus.classList.remove("error");
        try {
            speechRecognizer.start();
        } catch (_err) {
            setVoiceStatus("Could not start microphone. Try again in a moment.", true);
        }
    });
}

function formatPercent(value) {
    const num = Number(value);
    if (Number.isNaN(num)) {
        return "0.00%";
    }
    return `${num.toFixed(2)}%`;
}

function escapeHtml(value) {
    return String(value || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function renderAiSummary(data) {
    const shortSummary = data.short_summary || data.crime_summary || "Not available";
    const keyPointsRaw = Array.isArray(data.key_points) ? data.key_points : [];
    const keyPoints = keyPointsRaw
        .map((point) => String(point || "").trim())
        .filter((point) => point.length > 0);
    const keyPointsHtml = keyPoints.length
        ? `<ul class="ai-key-points">${keyPoints.map((point) => `<li>${escapeHtml(point)}</li>`).join("")}</ul>`
        : `<p class="ai-empty">No key points available.</p>`;
    const warningHtml = data.warning
        ? `<p class="ai-warning">Warning: ${escapeHtml(data.warning)}</p>`
        : "";

    aiResult.innerHTML =
`<div class="ai-section">
    <p class="ai-label">Short Summary</p>
    <p class="ai-value">${escapeHtml(shortSummary)}</p>
</div>
<div class="ai-section">
    <p class="ai-label">Key Points</p>
    ${keyPointsHtml}
</div>
<div class="ai-section">
    <p class="ai-label">Action</p>
    <p class="ai-value">${escapeHtml(data.suggested_police_action || "Not available")}</p>
</div>
<div class="ai-meta">
    <span>Crime: ${escapeHtml(data.predicted_crime_type || "N/A")}</span>
    <span>Risk: ${escapeHtml(data.risk_level || "N/A")}</span>
    <span>Provider: ${escapeHtml(data.provider || "N/A")}</span>
</div>
${warningHtml}`;
}

function updateProgress(labelEl, barEl, percent) {
    const value = Math.max(0, Math.min(100, Number(percent) || 0));
    labelEl.textContent = `${value.toFixed(2)}%`;
    barEl.style.width = `${value}%`;
}

function applyRiskBadge(badgeEl, riskLevel) {
    badgeEl.classList.remove("risk-low", "risk-medium", "risk-high");
    if (riskLevel === "High") {
        badgeEl.classList.add("risk-high");
        badgeEl.textContent = "🔴 High Risk";
    } else if (riskLevel === "Low") {
        badgeEl.classList.add("risk-low");
        badgeEl.textContent = "🟢 Low Risk";
    } else {
        badgeEl.classList.add("risk-medium");
        badgeEl.textContent = "🟡 Medium Risk";
    }
}

function tintCardByRisk(cardEl, riskLevel) {
    if (riskLevel === "High") {
        cardEl.style.boxShadow = "0 20px 40px rgba(0,0,0,0.3), 0 0 35px rgba(255,84,112,0.35)";
    } else if (riskLevel === "Low") {
        cardEl.style.boxShadow = "0 20px 40px rgba(0,0,0,0.3), 0 0 30px rgba(41,215,118,0.28)";
    } else {
        cardEl.style.boxShadow = "0 20px 40px rgba(0,0,0,0.3), 0 0 30px rgba(250,204,21,0.25)";
    }
}

function getAlertAudioContext() {
    if (!AudioContextApi) {
        return null;
    }
    if (!alertAudioContext) {
        alertAudioContext = new AudioContextApi();
    }
    return alertAudioContext;
}

async function playHighRiskSound() {
    const ctx = getAlertAudioContext();
    if (!ctx) {
        return;
    }

    try {
        if (ctx.state === "suspended") {
            await ctx.resume();
        }

        const notes = [740, 620, 740];
        const now = ctx.currentTime;
        notes.forEach((frequency, index) => {
            const start = now + index * 0.18;
            const oscillator = ctx.createOscillator();
            const gain = ctx.createGain();
            oscillator.type = "sawtooth";
            oscillator.frequency.setValueAtTime(frequency, start);
            gain.gain.setValueAtTime(0.0001, start);
            gain.gain.exponentialRampToValueAtTime(0.2, start + 0.02);
            gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.16);
            oscillator.connect(gain);
            gain.connect(ctx.destination);
            oscillator.start(start);
            oscillator.stop(start + 0.17);
        });
    } catch (_err) {
        // Audio can fail if browser blocks autoplay without recent interaction.
    }
}

function clearHighAlertState(hidePopup) {
    if (dashboard) {
        dashboard.classList.remove("high-alert");
    }
    riskAlert.classList.remove("alert-flash");
    if (hidePopup && riskPopup) {
        riskPopup.classList.add("hidden");
    }
    if (highAlertResetTimer) {
        clearTimeout(highAlertResetTimer);
        highAlertResetTimer = null;
    }
}

function triggerHighRiskEffects(message) {
    if (dashboard) {
        dashboard.classList.add("high-alert");
    }
    riskAlert.classList.add("alert-flash");

    if (riskPopup && riskPopupMessage) {
        riskPopupMessage.textContent = message || "Immediate police escalation is recommended.";
        riskPopup.classList.remove("hidden");
    }

    playHighRiskSound();
    if (highAlertResetTimer) {
        clearTimeout(highAlertResetTimer);
    }
    highAlertResetTimer = setTimeout(() => {
        if (dashboard) {
            dashboard.classList.remove("high-alert");
        }
        riskAlert.classList.remove("alert-flash");
        highAlertResetTimer = null;
    }, 10000);
}

function showRiskAlert(message, isHigh) {
    if (!isHigh) {
        riskAlert.hidden = true;
        highRiskBadge.hidden = true;
        clearHighAlertState(true);
        return;
    }
    riskAlert.textContent = message;
    riskAlert.hidden = false;
    highRiskBadge.hidden = false;
    triggerHighRiskEffects(message);
}

function setResultLoading(element, message) {
    element.classList.add("loading");
    element.textContent = message;
}

function clearResultLoading(element) {
    element.classList.remove("loading");
}

function setButtonLoading(button, loading, idleLabel) {
    const label = button.querySelector(".btn-label");
    const spinner = button.querySelector(".spinner");
    button.disabled = loading;
    label.textContent = loading ? "Processing..." : idleLabel;
    spinner.classList.toggle("hidden", !loading);
}

function showRawResponse(data) {
    rawResult.textContent = JSON.stringify(data, null, 2);
}

function riskColor(riskLevel) {
    if (riskLevel === "High") {
        return "#ff4d6d";
    }
    if (riskLevel === "Low") {
        return "#4ade80";
    }
    return "#ffd166";
}

async function addCrimeMarker(text, crimeType) {
    const layer = ensureCrimeLayer();
    if (!crimeMap || !layer || !text) {
        return;
    }

    const response = await timedFetch(`${API_BASE}/crime-location`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, crime_type: crimeType }),
    });
    const data = await parseResponse(response);
    if (!response.ok) {
        throw new Error(data.error || "Location extraction failed");
    }

    const lat = Number(data.latitude);
    const lng = Number(data.longitude);
    const color = riskColor(data.risk_level);

    const marker = L.circleMarker([lat, lng], {
        radius: 9,
        color,
        fillColor: color,
        fillOpacity: 0.85,
        weight: 2,
    });
    layer.addLayer(marker);

    marker.bindPopup(
        `<strong>${data.crime_type}</strong><br>` +
        `Risk: ${data.risk_level}<br>` +
        `Location: ${data.location_name}<br>` +
        `Source: ${data.source}<br>` +
        `<small>${data.fir_excerpt}</small>`
    );

    markerCount += 1;
    mapStatus.textContent = `${markerCount} crime marker(s) plotted on map.`;
    fitMapToCrimeLayer();
}

function addCrimeMarkerFromPrediction(data) {
    const layer = ensureCrimeLayer();
    if (!crimeMap || !layer || !data || !Array.isArray(data.coords) || data.coords.length !== 2) {
        return false;
    }

    const lat = Number(data.coords[0]);
    const lng = Number(data.coords[1]);
    if (Number.isNaN(lat) || Number.isNaN(lng)) {
        return false;
    }

    const riskLevel = data.risk_level || "Medium";
    const color = riskColor(riskLevel);
    const marker = L.circleMarker([lat, lng], {
        radius: 9,
        color,
        fillColor: color,
        fillOpacity: 0.85,
        weight: 2,
    });
    layer.addLayer(marker);

    marker.bindPopup(
        `<strong>${escapeHtml(data.predicted_crime_type || "Crime")}</strong><br>` +
        `Risk: ${escapeHtml(riskLevel)}<br>` +
        `Location: ${escapeHtml(data.location || "Unknown Location")}<br>` +
        `Source: ${escapeHtml(data.location_source || "prediction")}`
    );

    markerCount += 1;
    mapStatus.textContent = `${markerCount} crime marker(s) plotted on map.`;
    fitMapToCrimeLayer();
    return true;
}

async function parseResponse(response) {
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
        return response.json();
    }
    const text = await response.text();
    return { error: text || `HTTP ${response.status}` };
}

function setStatus(target, value, cls) {
    target.textContent = value;
    target.classList.remove("status-ok", "status-warn", "status-bad");
    if (cls) {
        target.classList.add(cls);
    }
}

function formatDateTime(value) {
    const date = new Date(String(value || "").replace(" ", "T"));
    if (Number.isNaN(date.getTime())) {
        return String(value || "Unknown time");
    }
    return date.toLocaleString();
}

function riskClassName(riskLevel) {
    const normalized = String(riskLevel || "").toLowerCase();
    if (normalized === "high") {
        return "high";
    }
    if (normalized === "low") {
        return "low";
    }
    return "medium";
}

function renderCaseHistory(payload) {
    if (!historyList || !historyMeta) {
        return;
    }

    const cases = Array.isArray(payload.cases) ? payload.cases : [];
    const counts = payload.risk_counts || {};
    historyMeta.textContent =
        `Cases: ${payload.total_cases ?? cases.length} | ` +
        `High: ${counts.High ?? 0} | Medium: ${counts.Medium ?? 0} | Low: ${counts.Low ?? 0}`;

    if (cases.length === 0) {
        historyList.innerHTML = `<p class="history-empty">No cases found for the selected filters.</p>`;
        return;
    }

    historyList.innerHTML = cases.map((item) => {
        const confidence = item.confidence_percent == null ? "N/A" : formatPercent(item.confidence_percent);
        const summary = item.short_summary ? escapeHtml(item.short_summary) : "No AI summary";
        const excerpt = escapeHtml(String(item.fir_text || "").slice(0, 230));
        const risk = escapeHtml(item.risk_level || "Medium");
        const crime = escapeHtml(item.predicted_crime_type || "Unknown");
        const createdAt = escapeHtml(formatDateTime(item.created_at));
        const caseId = escapeHtml(item.case_id || "");
        return `
<article class="history-item">
    <div class="history-item-head">
        <span class="history-id">Case #${caseId}</span>
        <span class="history-time">${createdAt}</span>
        <span class="history-chip ${riskClassName(item.risk_level)}">${risk}</span>
        <span class="history-chip">${crime}</span>
        <span class="history-chip">${confidence}</span>
    </div>
    <p class="history-text">${excerpt}</p>
    <p class="history-summary">${summary}</p>
</article>`;
    }).join("");
}

function normalizeHistoryPayload(data) {
    if (data && Array.isArray(data.cases) && typeof data.total_cases === "number") {
        return data;
    }

    const rows = Array.isArray(data?.cases) ? data.cases : [];
    const mapped = rows.map((item, index) => {
        const risk = item.risk_level || item.risk || "Medium";
        return {
            case_id: item.case_id || item.id || index + 1,
            created_at: item.created_at || item.createdAt || new Date().toISOString(),
            fir_text: item.fir_text || item.text || "",
            predicted_crime_type: item.predicted_crime_type || item.crime || "",
            confidence: item.confidence ?? null,
            confidence_percent: item.confidence_percent ?? null,
            risk_level: risk,
            model_source: item.model_source || "legacy_history",
            short_summary: item.short_summary || item.summary || "",
            key_points: Array.isArray(item.key_points) ? item.key_points : [],
            ai_provider: item.ai_provider || "",
        };
    });

    const riskCounts = { High: 0, Medium: 0, Low: 0 };
    mapped.forEach((item) => {
        const normalized = String(item.risk_level || "").toLowerCase();
        if (normalized === "high") {
            riskCounts.High += 1;
        } else if (normalized === "low") {
            riskCounts.Low += 1;
        } else {
            riskCounts.Medium += 1;
        }
    });

    return {
        total_cases: mapped.length,
        risk_counts: riskCounts,
        cases: mapped,
    };
}

async function loadCaseHistory() {
    if (!historyList || !historyMeta) {
        return;
    }

    const params = new URLSearchParams();
    const query = historySearch?.value?.trim() || "";
    const crimeType = historyCrimeFilter?.value || "";
    const riskLevel = historyRiskFilter?.value || "";

    if (query) {
        params.set("q", query);
    }
    if (crimeType) {
        params.set("crime_type", crimeType);
    }
    if (riskLevel) {
        params.set("risk_level", riskLevel);
    }
    params.set("limit", "150");

    historyMeta.textContent = "Loading case history...";
    try {
        let response = await timedFetch(`${API_BASE}/cases?${params.toString()}`);
        let data = await parseResponse(response);

        if (!response.ok) {
            // Compatibility fallback for older backend route naming.
            response = await timedFetch(`${API_BASE}/history?${params.toString()}`);
            data = await parseResponse(response);
        }

        if (!response.ok) {
            throw new Error(data.error || "Could not load case history.");
        }
        renderCaseHistory(normalizeHistoryPayload(data));
    } catch (err) {
        historyMeta.textContent = `Error loading history: ${err.message}`;
        historyList.innerHTML = `<p class="history-empty">Could not load case history.</p>`;
    }
}

async function timedFetch(url, options = {}) {
    const started = performance.now();
    const response = await fetch(url, options);
    const elapsed = performance.now() - started;
    responseStatus.textContent = `${elapsed.toFixed(0)} ms`;
    responseStatus.classList.remove("status-ok", "status-warn", "status-bad");
    responseStatus.classList.add(elapsed < 900 ? "status-ok" : "status-warn");
    return response;
}

async function checkHealth() {
    try {
        const response = await timedFetch(`${API_BASE}/health`);
        const data = await parseResponse(response);
        if (!response.ok || data.error) {
            throw new Error(data.error || "Backend unavailable");
        }

        setStatus(backendStatus, "Online", "status-ok");
        if (data.gemini_configured || data.openai_configured) {
            const provider = data.gemini_configured ? "Gemini" : "OpenAI";
            setStatus(aiStatus, `${provider} Active`, "status-ok");
        } else {
            setStatus(aiStatus, "Local Fallback", "status-warn");
        }
    } catch (_err) {
        setStatus(backendStatus, "Offline", "status-bad");
        setStatus(aiStatus, "Unavailable", "status-bad");
        setStatus(responseStatus, "-- ms", "");
    }
}

function updateSelectedFileLabel() {
    if (crimeImage.files && crimeImage.files.length > 0) {
        selectedFile.textContent = `Selected: ${crimeImage.files[0].name}`;
    } else {
        selectedFile.textContent = "No file selected";
    }
}

crimeImage.addEventListener("change", updateSelectedFileLabel);

dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
    const files = event.dataTransfer.files;
    if (files && files.length > 0) {
        const transfer = new DataTransfer();
        for (const file of files) {
            transfer.items.add(file);
        }
        crimeImage.files = transfer.files;
        updateSelectedFileLabel();
    }
});

analyzeFirBtn.addEventListener("click", async () => {
    const text = firText.value.trim();
    if (!text) {
        firResult.textContent = "Please enter FIR text before analysis.";
        return;
    }

    showRiskAlert("", false);
    setButtonLoading(analyzeFirBtn, true, "Analyze FIR");
    setResultLoading(firResult, "Analyzing FIR text...");

    try {
        const response = await timedFetch(`${API_BASE}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });
        const data = await parseResponse(response);
        if (!response.ok) {
            throw new Error(data.error || "FIR prediction failed");
        }

        clearResultLoading(firResult);
        firResult.textContent =
`Predicted Crime Type: ${data.predicted_crime_type}
Risk Level: ${data.risk_level}
Model Source: ${data.model_source}
Input Text: ${data.input_text}`;
        updateProgress(firConfidenceLabel, firConfidenceBar, data.confidence_percent);
        applyRiskBadge(firRiskBadge, data.risk_level);
        tintCardByRisk(firCard, data.risk_level);
        showRawResponse(data);

        if (data.risk_level === "High") {
            showRiskAlert(`HIGH RISK ⚠️ ${data.predicted_crime_type} detected from FIR.`, true);
        }

        try {
            const plotted = addCrimeMarkerFromPrediction(data);
            if (!plotted) {
                await addCrimeMarker(text, data.predicted_crime_type);
            }
        } catch (mapErr) {
            mapStatus.textContent = `Could not add map marker: ${mapErr.message}`;
        }

        loadCaseHistory();
    } catch (err) {
        clearResultLoading(firResult);
        firResult.textContent = `Error: ${err.message}`;
    } finally {
        setButtonLoading(analyzeFirBtn, false, "Analyze FIR");
    }
});

analyzeImageBtn.addEventListener("click", async () => {
    if (!crimeImage.files || crimeImage.files.length === 0) {
        imageResult.textContent = "Please select an image first.";
        return;
    }

    setButtonLoading(analyzeImageBtn, true, "Analyze Image");
    setResultLoading(imageResult, "Analyzing uploaded image...");
    annotatedPreviewWrap.classList.add("hidden");
    annotatedPreview.removeAttribute("src");

    const formData = new FormData();
    formData.append("image", crimeImage.files[0]);

    try {
        const response = await timedFetch(`${API_BASE}/image`, {
            method: "POST",
            body: formData,
        });
        const data = await parseResponse(response);
        if (!response.ok) {
            throw new Error(data.error || "Image analysis failed");
        }

        const matches = Array.isArray(data.matches) ? data.matches : [];
        const matchLines = matches.length
            ? matches.map((item) =>
`Face ${item.face_index}: ${item.match_found ? "Match Found" : "Not Found"}
Person: ${item.matched_person}
Confidence: ${formatPercent(item.confidence_percent)}`
            ).join("\n\n")
            : "No face match details available.";
        const weaponDetections = Array.isArray(data.weapon_detections) ? data.weapon_detections : [];
        const weaponLines = weaponDetections.length
            ? weaponDetections.map((item, index) =>
`${index + 1}. ${item.object_name} (${formatPercent(item.confidence_percent)})`
            ).join("\n")
            : "No weapons detected.";

        clearResultLoading(imageResult);
        imageResult.textContent =
`File: ${data.filename}
Faces Detected: ${data.faces_detected}
Known Faces in Database: ${data.known_faces_count ?? 0}
Any Match Found: ${data.match_found ? "Yes" : "No"}
Weapons Detected: ${data.weapons_detected ?? 0}
Weapon Names: ${(data.detected_weapon_names || []).join(", ") || "None"}

Face Matching Details:
${matchLines}

Weapon Detection Details:
${weaponLines}${data.warning ? `\n\nWarning: ${data.warning}` : ""}`;

        if (data.annotated_image) {
            const mime = data.annotated_image_mime || "image/jpeg";
            annotatedPreview.src = `data:${mime};base64,${data.annotated_image}`;
            annotatedPreviewWrap.classList.remove("hidden");
        } else {
            annotatedPreviewWrap.classList.add("hidden");
            annotatedPreview.removeAttribute("src");
        }

        showRawResponse(data);
    } catch (err) {
        clearResultLoading(imageResult);
        imageResult.textContent = `Error: ${err.message}`;
        annotatedPreviewWrap.classList.add("hidden");
        annotatedPreview.removeAttribute("src");
    } finally {
        setButtonLoading(analyzeImageBtn, false, "Analyze Image");
    }
});

aiAnalysisBtn.addEventListener("click", async () => {
    const text = firText.value.trim();
    if (!text) {
        aiResult.textContent = "Please enter FIR text before AI analysis.";
        return;
    }

    showRiskAlert("", false);
    setButtonLoading(aiAnalysisBtn, true, "AI Analysis");
    setResultLoading(aiResult, "Generating AI analysis...");

    try {
        const response = await timedFetch(`${API_BASE}/ai-analysis`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text }),
        });
        const data = await parseResponse(response);
        if (!response.ok) {
            throw new Error(data.error || "AI analysis failed");
        }

        clearResultLoading(aiResult);
        renderAiSummary(data);

        updateProgress(aiConfidenceLabel, aiConfidenceBar, data.confidence_percent || 0);
        applyRiskBadge(aiRiskBadge, data.risk_level);
        tintCardByRisk(aiCard, data.risk_level);
        showRawResponse(data);

        if (data.risk_level === "High") {
            showRiskAlert("HIGH RISK ⚠️ AI marked this FIR as high severity.", true);
        }

        loadCaseHistory();
    } catch (err) {
        clearResultLoading(aiResult);
        aiResult.textContent = `Error: ${err.message}`;
    } finally {
        setButtonLoading(aiAnalysisBtn, false, "AI Analysis");
    }
});

clearMapBtn.addEventListener("click", () => {
    const layer = ensureCrimeLayer();
    if (!layer || !crimeMap) {
        return;
    }
    layer.clearLayers();
    markerCount = 0;
    mapStatus.textContent = "Map cleared. Analyze an FIR to add markers.";
    crimeMap.setView(INDIA_CENTER, 5);
});

if (dismissRiskPopup) {
    dismissRiskPopup.addEventListener("click", () => {
        showRiskAlert("", false);
    });
}

if (riskPopup) {
    riskPopup.addEventListener("click", (event) => {
        if (event.target === riskPopup) {
            showRiskAlert("", false);
        }
    });
}

document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && riskPopup && !riskPopup.classList.contains("hidden")) {
        showRiskAlert("", false);
    }
});

document.addEventListener(
    "pointerdown",
    () => {
        const ctx = getAlertAudioContext();
        if (ctx && ctx.state === "suspended") {
            ctx.resume().catch(() => {});
        }
    },
    { once: true }
);

if (historyRefreshBtn) {
    historyRefreshBtn.addEventListener("click", () => {
        loadCaseHistory();
    });
}

if (historyCrimeFilter) {
    historyCrimeFilter.addEventListener("change", () => {
        loadCaseHistory();
    });
}

if (historyRiskFilter) {
    historyRiskFilter.addEventListener("change", () => {
        loadCaseHistory();
    });
}

if (historySearch) {
    historySearch.addEventListener("input", () => {
        if (historySearchDebounce) {
            clearTimeout(historySearchDebounce);
        }
        historySearchDebounce = setTimeout(() => {
            loadCaseHistory();
            historySearchDebounce = null;
        }, 260);
    });
    historySearch.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
            if (historySearchDebounce) {
                clearTimeout(historySearchDebounce);
                historySearchDebounce = null;
            }
            loadCaseHistory();
        }
    });
}

setupVoiceInput();
initializeMap();
checkHealth();
loadCaseHistory();
