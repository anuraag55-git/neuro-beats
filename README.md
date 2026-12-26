![Project banner](assets/project-banner.svg)

<div align="center">

# NeuroBeats

**A Flask-based MIDI generation prototype**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Music21](https://img.shields.io/badge/Music21-MIDI%20Processing-6A5ACD?style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

</div>

## Overview

NeuroBeats is a small web-based music-generation prototype built with Flask. It presents a simple browser interface and produces a downloadable MIDI file using Python and Music21.

The current checked-in Flask implementation runs in a **safe-mode generation path**: it selects notes from a local note list (or a small fallback list) and writes them to a MIDI file. Although TensorFlow is listed in the dependency file and the project has previously been described as an LSTM music-generation project, the current `app.py` does not load or run an LSTM model. This README describes the implementation that is currently present rather than claiming model inference that is not wired into the application.

## How the current application works

```mermaid
flowchart TD
    A[Open Flask page] --> B[Submit music form]
    B --> C[Load note_data.pkl if available]
    C --> D[Clean note names]
    D --> E[Fallback note list if needed]
    E --> F[Random note selection]
    F --> G[Music21 MIDI stream]
    G --> H[Download generated.mid]
```

## Features

- Flask-powered browser interface
- MIDI generation using Music21
- Note list loaded from `note_data.pkl` when available
- Fallback note names if the note-data file is absent or unusable
- Downloadable `generated.mid` output
- Simple loading indicator in the web interface

## Technology Stack

| Technology | Current role |
|---|---|
| Python | Application logic |
| Flask | Web server and routes |
| Music21 | Creating and writing MIDI streams |
| NumPy | Random note selection |
| TensorFlow | Listed dependency; not currently invoked by the Flask generation route |
| PrettyMIDI / SoundFile | Listed dependencies; not directly invoked in the current `app.py` |

## Getting Started

### Prerequisites

- Python
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/anuraag55-git/neuro-beats.git
cd neuro-beats
```

### 2. Create a virtual environment (recommended)

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
python app.py
```

Open the local address printed by Flask in your browser (by default, `http://127.0.0.1:5000`).

## Using the Application

1. Open the NeuroBeats page in your browser.
2. Select a file in the music form.
3. Submit the form using **Generate Music**.
4. The current backend creates a MIDI file named `generated.mid` and returns it as a download.

**Current implementation note:** the HTML form displays a file input, but the present `/generate` route does not read or parse the uploaded file. Generation currently uses the local note list instead. The Flask app is also configured with `debug=True`, which is suitable only for local development—not public production deployment.

## Repository Files

| File / directory | Purpose |
|---|---|
| `app.py` | Flask routes and MIDI generation |
| `templates/index.html` | Browser upload form and loading indicator |
| `static/style.css` | Additional page styling |
| `requirements.txt` | Python dependencies |
| `note_data.pkl` | Optional local note data read by the application |
| `uploads/` | Upload directory created at runtime |
| `outputs/` | Generated MIDI output directory created at runtime |

## Current Scope and Next Steps

The current version is a functional MIDI-output prototype. To deliver the originally intended LSTM workflow, the next development steps would be:

- Connect a trained TensorFlow/Keras sequence model to the generation route.
- Parse and validate the uploaded MIDI file instead of ignoring the form input.
- Document the training dataset, preprocessing and model architecture.
- Add deterministic generation controls such as sequence length and temperature.
- Include a legally shareable sample MIDI input and generated audio/MIDI preview.
- Disable Flask debug mode for any deployed environment.

---

<div align="center">

**NeuroBeats — A starting point for exploring programmatic music generation.**

</div>
