![NeuroBeats project banner](assets/project-banner.svg)

# NeuroBeats — Notes-to-MIDI Generator

**A Flask prototype that selects notes from a local note set, builds a Music21 stream and returns a downloadable MIDI file.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Music21](https://img.shields.io/badge/Music21-MIDI%20Generation-6A5ACD)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

> **Implementation note:** The current Flask route uses random note selection. It does not load `music_weights.h5`, run TensorFlow/LSTM inference or parse the uploaded file input. This README documents the checked-in application path rather than the original model-based project concept.

## Overview

NeuroBeats exposes a small browser form backed by Flask. At application startup, `app.py` attempts to load string note names from `note_data.pkl`. It filters non-string entries, removes duplicates and sorts the usable notes. If the file is missing or contains no usable strings, a short built-in fallback note list is used.

When the user submits the form, the `/generate` route selects 100 notes with NumPy, converts them into Music21 note objects, places them at half-step offsets and writes `outputs/generated.mid`. Flask returns the MIDI file as a download.

## Generation pipeline

<p align="center">
  <img src="assets/workflow-overview.svg" alt="NEUROBEATS · NOTES-TO-MIDI PROTOTYPE — workflow diagram" width="100%">
</p>

```mermaid
flowchart TD
  A[Start Flask app] --> B{note_data.pkl exists?}
  B -->|Yes| C[Load pickle]
  B -->|No| D[Built-in fallback notes]
  C --> E[Keep string notes]
  E --> F[Unique sorted pitch names]
  F --> G{Usable notes?}
  G -->|No| D
  G -->|Yes| H[Ready for requests]
  D --> H
  H --> I[POST /generate]
  I --> J[NumPy random choice: 100 notes]
  J --> K[Music21 note objects]
  K --> L[Offsets increment by 0.5]
  L --> M[Write outputs/generated.mid]
  M --> N[Return generated.mid attachment]
```

## Features currently implemented

- Flask home page rendered from `templates/index.html`.
- A `/generate` POST endpoint.
- Optional local note data loaded from `note_data.pkl`.
- Built-in fallback pitches when note data is absent or unusable.
- Random selection of 100 note names using NumPy.
- MIDI stream creation and file writing using Music21.
- Direct browser download of `generated.mid`.
- A client-side loading indicator when the form is submitted.

## Important form behaviour

The HTML form displays a required file picker, but the current Flask `/generate` handler does not read `request.files`, save the upload or use it in generation. The uploaded file therefore has no effect on the output. The current handler returns the generated MIDI attachment directly; the separate `templates/player.html` is not connected to a Flask route in the checked-in `app.py`.

## Technology

| Technology | Current role |
|---|---|
| Python | Application logic |
| Flask | HTTP routes and download response |
| NumPy | Random note selection |
| Music21 | Note objects, stream construction and MIDI writing |
| Pickle | Loading the local note-name list |
| TensorFlow | Listed in requirements; not called by the current route |
| PrettyMIDI / SoundFile | Listed dependencies; not directly used by `app.py` |

## Setup

### Prerequisites

- Python version compatible with the pinned TensorFlow dependency if installing the full requirements file
- Git and pip

Clone the repository:

```bash
git clone https://github.com/anuraag55-git/neuro-beats.git
cd neuro-beats
```

Create and activate a virtual environment:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install the declared dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the development server:

```bash
python app.py
```

Open `http://127.0.0.1:5000` in a browser. The application currently runs Flask with `debug=True`; use this only for local development, not a public deployment.

## Using the application

1. Open the NeuroBeats home page.
2. Select a file in the visible file picker (the current backend does not consume it).
3. Select **Generate Music**.
4. The server creates a MIDI file and returns it as an attachment named `generated.mid`.
5. Open the downloaded MIDI file in a compatible MIDI player or DAW.

The generated sequence is random and may differ between requests. No audio preview or in-app MIDI player is wired into the current Flask routes.

## Repository structure

```text
.
├── app.py                 # Flask routes and generation pipeline
├── note_data.pkl          # Optional pickled note-name list
├── music_weights.h5       # Present model artifact; not loaded by app.py
├── requirements.txt
├── Procfile               # Deployment process declaration
├── runtime.txt            # Runtime declaration
├── templates/
│   ├── index.html         # Generation form
│   └── player.html        # Unused preview template
├── static/
│   └── style.css
└── assets/
    └── project-banner.svg
```

Runtime directories `uploads/` and `outputs/` are created by the application when it starts. The generated MIDI is written under `outputs/`.

## Screenshots and output evidence

The repository currently contains a project banner but no verified browser screenshot or committed generated MIDI example. The banner is decorative artwork, not an application capture. A real screenshot and a sample MIDI file should be added after a fresh local run; no synthetic UI evidence is presented here.

## Testing and validation

The current repository does not include an automated test suite. The code path and templates were inspected for this README update, but the Flask application was not launched and no MIDI file was generated in the connected GitHub environment. No runtime-success claim is made.

## Known limitations

- The file picker is not connected to backend upload processing.
- The generation algorithm is random note selection, not a trained sequence model.
- The model file `music_weights.h5` is not used by the current application.
- TensorFlow is declared but not imported or invoked in `app.py`.
- The generated output is written to a fixed filename, so concurrent requests may overwrite each other's file.
- Flask debug mode is enabled in the current entry point.
- `templates/player.html` is not routed by the current Flask application.

## Future improvements

- Implement safe MIDI upload validation and parse the supplied source file.
- Connect a trained sequence model only after verifying its architecture, weights and inference path.
- Use unique output filenames and clean up temporary files.
- Add tests for note loading, fallback behaviour, MIDI generation and download responses.
- Add a real application screenshot and a playable sample output.
- Disable debug mode and configure production deployment settings.

## Author

**Popuri Anuraag** · [GitHub](https://github.com/anuraag55-git)
