from music21 import converter, instrument, note, chord
import os

notes = []

for file in os.listdir('dataset/midi'):
    midi = converter.parse('dataset/midi/' + file)
    parts = instrument.partitionByInstrument(midi)
    if parts:
        elements = parts.parts[0].recurse()
    else:
        elements = midi.flat.notes

    for element in elements:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

print("Total notes extracted:", len(notes))
import pickle

with open("notes.pkl", "wb") as file:
    pickle.dump(notes, file)

print("Notes saved successfully!")
