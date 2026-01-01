from music21 import converter

midi = converter.parse('dataset/midi/1.mid')
midi.show('text')
