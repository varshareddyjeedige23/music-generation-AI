import numpy as np
import pickle
import random
import time
from keras.models import load_model
from music21 import instrument, note, chord, stream

# ---------- Temperature Sampling Function ----------
def sample_with_temperature(preds, temperature=0.9):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(preds), p=preds)

# ---------- Load Notes ----------
with open("notes.pkl", "rb") as file:
    notes = pickle.load(file)

# ---------- Load Trained Model ----------
model = load_model("music_model.h5")

# ---------- Create Note Mappings ----------
pitchnames = sorted(set(notes))
note_to_int = {note: number for number, note in enumerate(pitchnames)}
int_to_note = {number: note for number, note in enumerate(pitchnames)}

sequence_length = 50  # keep same as training

# ---------- Select Random Seed ----------
start = random.randint(0, len(notes) - sequence_length - 1)
pattern = [note_to_int[note] for note in notes[start:start + sequence_length]]

print("🎼 Generating music...")

# ---------- Generate Notes ----------
prediction_output = []
num_notes = 400   # more notes = better melody

for i in range(num_notes):
    prediction_input = np.reshape(pattern, (1, len(pattern), 1))
    prediction_input = prediction_input / float(len(pitchnames))

    prediction = model.predict(prediction_input, verbose=0)[0]

    index = sample_with_temperature(prediction, temperature=0.85)
    result = int_to_note[index]
    prediction_output.append(result)

    pattern.append(index)
    pattern = pattern[1:]

# ---------- Convert Notes to MIDI ----------
offset = 0
output_notes = []

for pattern in prediction_output:
    if ('.' in pattern) or pattern.isdigit():
        notes_in_chord = pattern.split('.')
        chord_notes = []
        for current_note in notes_in_chord:
            new_note = note.Note(int(current_note))
            new_note.storedInstrument = instrument.Piano()
            chord_notes.append(new_note)
        new_chord = chord.Chord(chord_notes)
        new_chord.offset = offset
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)

    offset += 0.75   # slower & smoother tempo

# ---------- Save Unique MIDI File ----------
midi_stream = stream.Stream(output_notes)
filename = f"generated_music_{int(time.time())}.mid"
midi_stream.write("midi", fp=filename)

print(f"🎵 Music generated successfully: {filename}")
12