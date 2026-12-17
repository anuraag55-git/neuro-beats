# Neuro Beats

An AI music-generation project that uses an LSTM neural network to learn patterns from MIDI input and generate a continuation.

## Project workflow

1. Upload a sample MIDI file.
2. Process the musical sequence as input to the trained model.
3. Predict the next music pattern.
4. Generate a new musical sequence from the prediction.

## Technology stack

- **Python** — application logic
- **TensorFlow** — neural-network implementation
- **Flask** — web application
- **Music21** — symbolic music and MIDI processing
- **LSTM (Long Short-Term Memory)** — sequence modelling

## Getting started

Clone the repository:

```bash
git clone https://github.com/anuraag55-git/neuro-beats.git
cd neuro-beats
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Start the Flask application using the project's entry-point script.

> If your local setup uses a different entry-point filename, run the Flask command configured in the project.

## Project focus

This project explores sequence learning for symbolic music: representing musical events as ordered data, learning temporal patterns, and using model predictions to create a continuation.

## Future improvements

- Add sample MIDI files and generated output examples.
- Document the model architecture, training configuration and evaluation approach.
- Include screenshots of the application workflow.

---

*Built as a learning project exploring deep learning and generative applications.*
