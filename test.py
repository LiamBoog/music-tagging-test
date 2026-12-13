from flamingo_tag import *

SONG = "music\\Passion Flower - Shigeru Suzuki - Topic (128k).mp3"

model = load_model()
print(tag_song(model, SONG, 10))