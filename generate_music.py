import numpy as np
import pickle
from keras.models import load_model
from music21 import instrument, note, chord, stream
import random

# Load notes and model
with open("notes.pkl", "rb") as file:
    notes = pickle.load(file)

model = load_model("music_model.h5")

# Map notes to integers
pitchnames = sorted(set(notes))
note_to_int = dict((note, number) for number, note in enumerate(pitchnames))
int_to_note = dict((number, note) for number, note in enumerate(pitchnames))

sequence_length = 50

# Pick a random seed
start = random.randint(0, len(notes) - sequence_length - 1)
pattern = [note_to_int[note] for note in notes[start:start + sequence_length]]

# Generate notes
prediction_output = []

for i in range(200):  # number of notes to generate
    prediction_input = np.reshape(pattern, (1, len(pattern), 1))
    prediction_input = prediction_input / float(len(pitchnames))

    prediction = model.predict(prediction_input, verbose=0)
    index = np.argmax(prediction)
    result = int_to_note[index]
    prediction_output.append(result)

    pattern.append(index)
    pattern = pattern[1:]

# Convert notes to MIDI
offset = 0
output_notes = []

for pattern in prediction_output:
    if ('.' in pattern) or pattern.isdigit():
        notes_in_chord = pattern.split('.')
        notes_list = []
        for current_note in notes_in_chord:
            new_note = note.Note(int(current_note))
            new_note.storedInstrument = instrument.Piano()
            notes_list.append(new_note)
        new_chord = chord.Chord(notes_list)
        new_chord.offset = offset
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        new_note.offset = offset
        new_note.storedInstrument = instrument.Piano()
        output_notes.append(new_note)

    offset += 0.5

midi_stream = stream.Stream(output_notes)
midi_stream.write("midi", fp="generated_music.mid")

print("🎵 Music generated successfully! File saved as generated_music.mid")
