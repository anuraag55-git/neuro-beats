<div align="center">

# NeuroBeats

**AI-assisted music generation with LSTM neural networks**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Music21](https://img.shields.io/badge/Music21-MIDI%20Processing-6A5ACD?style=for-the-badge)

</div>

## Overview

NeuroBeats explores **sequence learning for music generation**. It uses a Long Short-Term Memory (LSTM) neural network to learn patterns from MIDI music and generate a continuation based on an uploaded musical sample.

The project brings together a Flask application, TensorFlow-based sequence modelling and Music21 for working with symbolic music.

## How it works

1. Upload a sample MIDI file through the application.
2. The music-processing workflow reads the MIDI sequence.
3. The trained LSTM model predicts the next musical pattern.
4. The generated sequence is used to create new music.

```mermaid
flowchart TD
    A[Sample MIDI upload] --> B[MIDI parsing]
    B --> C[Sequence preparation]
    C --> D[LSTM model]
    D --> E[Next-pattern prediction]
    E --> F[Generated music]
```

## Features

- MIDI sample upload
- LSTM-based next-pattern prediction
- Automatic generation of a new musical sequence
- Flask application interface
- Symbolic music processing with Music21

## Technology Stack

| Technology | Role |
|---|---|
| Python | Application and model workflow |
| Flask | Web application |
| TensorFlow | LSTM model implementation |
| Music21 | MIDI and symbolic music processing |

## Getting Started

### Prerequisites

- Python installed
- Git
- The dependencies listed in the repository's `requirements.txt`, if provided

### Clone the repository

```bash
git clone https://github.com/anuraag55-git/neuro-beats.git
cd neuro-beats
```

### Install dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

If dependencies are managed another way, follow the dependency files included in the repository.

### Run

The project uses Flask. Start it using the application entry point present in the repository. The exact filename and launch command should match the checked-in application file.

## Project Structure

The repository contains the implementation for the Flask application, LSTM music-generation workflow and MIDI processing. Refer to the source files for the exact module layout.

## Scope and Notes

This is an educational music-generation project focused on learning patterns in symbolic MIDI sequences. Generated output depends on the training data, model configuration and input sequence.

## Future Improvements

- Add a clear example MIDI input and generated output
- Document model training configuration and dataset provenance
- Include reproducible evaluation examples
- Add sample audio/MIDI previews when redistribution rights permit
- Improve input validation and generation controls

---

<div align="center">

**NeuroBeats — Learning musical patterns, one sequence at a time.**

</div>
