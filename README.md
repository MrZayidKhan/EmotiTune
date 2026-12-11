![EmotiTune title card with an animated audio equalizer](docs/assets/emotitune-header.svg)

# EmotiTune

EmotiTune is a local music-control prototype. A webcam estimates a facial expression, Spotify plays a playlist mapped to that expression, and a browser dashboard shows the history saved to Google Sheets. An external ESP32 controller can send playback gestures to the same Flask app.

[Run locally](#quick-start) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [API reference](#api-reference) · [Project team](#project-team)

## The listening session

| Input | What happens |
| --- | --- |
| Webcam | OpenCV captures frames and DeepFace estimates the dominant expression and its confidence. |
| Spotify | A mapped expression can switch the active playlist when the cooldown passes. |
| Dashboard | The browser reads recorded expressions and displays a timeline, distribution chart, recent logs, and playlist embed. |
| Gesture controller | An ESP32 or another HTTP client can send play, pause, next, and previous commands. |

| Expression | Playlist |
| --- | --- |
| Happy | Happy Hits |
| Sad | Sad Songs |
| Angry | Calming vibes |
| Neutral | Mood Booster |

The dashboard can also display fear and surprise, which have no playlist assigned. Expression labels are model estimates.

## How it works

```mermaid
flowchart TD
    Camera[Webcam] --> Vision[OpenCV and DeepFace]
    Vision --> App[Python controller]
    Gestures[ESP32 gesture commands] --> App
    App --> Spotify[Spotify Web API]
    App --> Script[Google Apps Script]
    Script --> Sheet[(Google Sheets)]
    Dashboard[Browser dashboard] -->|Reads history via| Script
```

The Flask routes and webcam loop share one Python process. Google Apps Script handles the separate dashboard data connection.

<details>
<summary><strong>Inference, playback, and logging intervals</strong></summary>

<br />

| Operation | Behavior in the current code |
|---|---|
| Expression inference | At most once every **3 seconds**, with an unchanged-frame skip |
| Emotion logging | After **≥ 60%** confidence, subject to a **10-second** interval |
| Spotify playlist changes | On a mapped expression change, with a **20-second** cooldown |
| Dashboard data refresh | Polls Google Apps Script every **8 seconds** |
| Dashboard timeline | Displays the **20 most recent** valid entries |
| Recent emotion table | Displays the **10 most recent** valid entries |

These are code-level intervals, not guaranteed real-time performance. Device speed, network conditions, and external APIs can affect the experience.

</details>

## Tech stack

| Layer | Technology | Why it's here |
|---|---|---|
| **Vision** | OpenCV | Webcam capture, frame processing, overlay |
| **Expression AI** | DeepFace | Facial-expression classification |
| **Backend** | Python · Flask · Flask-CORS | Local endpoints for playback and gesture commands |
| **Music** | Spotipy · Spotify Web API | Authenticated Spotify playback control |
| **Data logging** | Google Apps Script · Google Sheets | Store and retrieve expression records |
| **Dashboard** | HTML · CSS · JavaScript | Dashboard layout and data fetching |
| **Visualizations** | Chart.js | Expression timeline and distribution |
| **Motion** | Anime.js | Dashboard refresh interaction |
| **IoT interface** | ESP32-compatible HTTP endpoint | Receive gesture events from external hardware |

## Repository layout

```text
EmotiTune/
├── Emotion_script.py     # Webcam AI + Flask API + Spotify + logging
├── index.html            # Dashboard + playlist embed + charts
└── README.md             # Setup and API documentation
```

## Quick start

> [!IMPORTANT]
> **Some setup is required before the project will run end to end.** The repository contains placeholders for Spotify and Google Apps Script credentials/URLs; it does **not** include a Google Apps Script implementation or ESP32 firmware.

### 1. Clone the project

```bash
git clone https://github.com/MrZayidKhan/EmotiTune.git
cd EmotiTune
```

### 2. Create an environment and install dependencies

Use a Python version supported by your local DeepFace/TensorFlow installation (Python **3.10 or 3.11** is a reasonable starting point).

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install opencv-python deepface requests flask flask-cors spotipy
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install opencv-python deepface requests flask flask-cors spotipy
```

Depending on your platform, DeepFace/TensorFlow may need additional compatible dependencies.

### 3. Connect Spotify

1. Create an app in the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
2. Enter the following values near the top of **`Emotion_script.py`**:

```python
SPOTIFY_CLIENT_ID = "your_spotify_client_id"
SPOTIFY_CLIENT_SECRET = "your_spotify_client_secret"
SPOTIFY_REDIRECT_URI = "http://127.0.0.1:5000/callback"
```

3. Register **`http://127.0.0.1:5000/callback`** as a redirect URI for your Spotify app, if permitted by your app settings.
4. Open Spotify on a playback device and make sure the account is authorized. Spotify Web API playback-control features generally require **Spotify Premium**.
5. The script uses **port 5000 for the OAuth redirect** and **port 5001 for its Flask API** — these are separate functions.

> [!CAUTION]
> The current script stores credentials directly in source code. **Do not commit actual client secrets or access tokens.** Move secrets to environment variables before publishing or sharing a configured version.

### 4. Connect Google Sheets

Create and deploy your own Google Apps Script web app that can:

- Accept a `POST` body such as `{"dominant_emotion":"happy"}` and save a timestamped entry to a Sheet.
- Respond to dashboard `GET` requests with data shaped like:

```json
{
  "data": [
    { "timestamp": "2026-11-19T10:00:00Z", "emotion": "happy" },
    { "timestamp": "2026-11-19T10:00:10Z", "emotion": "neutral" }
  ]
}
```

Use the deployed web-app URL in **both** locations:

```python
# Emotion_script.py
GAS_WEB_APP_URL = "https://script.google.com/macros/s/YOUR_DEPLOYMENT_ID/exec"
```

```javascript
// index.html
const GAS_URL = "https://script.google.com/macros/s/YOUR_DEPLOYMENT_ID/exec";
```

The JSON above is the **format expected by this frontend**, not proof of a bundled backend. Configure deployment permissions and cross-origin access appropriately for your environment.

### 5. Start the detector and dashboard

**Terminal 1 — emotion detection + Spotify/IoT API**

```bash
python Emotion_script.py
```

On Windows, if you did not activate the environment, use ` .\.venv\Scripts\python.exe Emotion_script.py ` instead.

- Allow webcam access.
- Complete Spotify OAuth authorization if prompted.
- Watch the **Mood Detector** window display detected expressions and confidence.
- Press **`q`** in the OpenCV window to exit.

**Terminal 2 — dashboard**

```bash
python -m http.server 8000
```

Open **http://localhost:8000** in your browser.

The dashboard **does not currently fetch directly from the Flask server**. It reads records using the configured Google Apps Script URL, so that data source must be working to display real history.

## API reference

The Python application starts Flask on **`http://localhost:5001`**.

### `POST /play_playlist`

Attempts to start playback using the playlist mapped to the given expression.

```bash
curl -X POST http://localhost:5001/play_playlist \
  -H "Content-Type: application/json" \
  -d '{"emotion":"happy"}'
```

**Supported values:** `happy`, `sad`, `angry`, `neutral`.

### `POST /esp32/gesture`

Accepts a gesture command from an ESP32 or any HTTP client.

```bash
curl -X POST http://localhost:5001/esp32/gesture \
  -H "Content-Type: application/json" \
  -d '{"gesture":"next"}'
```

**Supported values:** `next`, `previous`, `play`, `pause`.

<details>
<summary><b>📦 Response shapes and behavior</b></summary>

<br />

Successful requests return:

```json
{"status":"success"}
```

Errors return a JSON object containing `status: "error"` and a `message`, with an HTTP error status. The gesture endpoint currently requires an **active** Spotify playback device; the playlist endpoint can fall back to the first available device.

</details>

## Troubleshooting

| Symptom | What to check |
|---|---|
| **Spotify says no device was found** | Open Spotify and start or select a playback device on the authorized account. |
| **OAuth / authorization problems** | Confirm client ID, secret, account permissions, and the registered loopback redirect URI. |
| **Dashboard says “Connection error”** | `GAS_URL` is currently blank in the source. Deploy your Apps Script, fill in the URL, and confirm its response shape and browser access. |
| **Expressions show but no songs start** | Confirm Spotify playback permissions, the account/device, and that each `spotify:playlist:...` URI is valid. The included URIs have `?si=` tracking suffixes; removing those suffixes may be necessary. |
| **Webcam doesn't open** | Check camera permissions, available camera index (`cv2.VideoCapture(0)`), and whether another app is using it. |
| **ESP32 commands do nothing** | You need separate device firmware sending the expected HTTP requests to a reachable host. That firmware is not part of this repository. |
| **A mood is detected but no playlist matches** | Playback mappings cover only happy, sad, angry, and neutral. |

### Prototype scope

- ✅ Implemented in source: webcam pipeline, expression inference, playlist switching logic, Google Sheets integration hooks, Flask endpoints, responsive charts, and Spotify playlist embeds.
- ⚙️ Configuration needed: Spotify developer credentials, account/device authorization, and Google Apps Script endpoints.
- The Google Apps Script implementation, ESP32 firmware, automated tests, and deployment configuration are outside the current repository.
- 🔐 Prototype security: Flask binds to `0.0.0.0`, CORS is broadly enabled, and the endpoints have no app-level authentication. **Keep the backend on a trusted local network** unless you add proper security.

<details>
<summary><strong>Roadmap</strong></summary>

- Move Spotify credentials and service URLs into environment variables.
- Publish Google Apps Script and ESP32 firmware examples.
- Add editable playlist mappings, smoother predictions, and webcam and logging controls.
- Pin dependencies and add automated checks and a dashboard recording.

</details>

## Contributing

Have an idea for a better playlist mapping, a cleaner dashboard, or a new way to control the music? **Issues and pull requests are welcome.**

1. Fork the repository.
2. Create a branch (`git checkout -b feature/your-idea`).
3. Commit your changes and open a pull request explaining what changed.

If you find a bug, [open an issue](https://github.com/MrZayidKhan/EmotiTune/issues).

## Project team

| Team member | Contribution area |
| --- | --- |
| **Mohammed Zayid Khan** | Led the hardware setup and end-to-end integration, connecting the ESP32 gesture input, facial-expression pipeline, Spotify playback, and logging. |
| **Mohammad Hassan** | Designed the web interface and worked on the playback experience. |
| **Mohammad Muneeb** | Worked on gesture-to-playback controls and tested the ESP32 prototype. |
| **Mohammad Umair Z** | Organized mood-based playlists, checked the logging workflow, and prepared the demo. |
