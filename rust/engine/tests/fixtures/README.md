# Audio format fixtures

One second of a 440 Hz sine tone each, made with ffmpeg from `lavfi`, at
44.1 or 48 kHz as the name says (`tone51.wav` is a 44.1 kHz WAV). The decode
tests in `rust/engine/src/asr/decode.rs` run them through `decode_audio` and
check a 16 kHz signal with the tone level intact (Goertzel sum at 440 Hz,
length within 60 ms).

Regenerate with:

```sh
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -c:a libmp3lame -b:a 64k tone44.mp3
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -c:a libmp3lame -q:a 5 tone44vbr.mp3
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -c:a libmp3lame -b:a 64k -ac 2 tone44st.mp3
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -c:a flac tone44.flac
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 -c:a libvorbis -b:a 64k tone48.ogg
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 -c:a libopus -b:a 64k tone48.opus
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 -c:a libopus -b:a 64k tone48.webm
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=48000:duration=1 -c:a aac tone48.m4a
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -c:a pcm_s16le tone51.wav
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=48000:duration=3 -c:a libvorbis -b:a 64k tone3-48.ogg
ffmpeg -y -v error -f lavfi -i sine=frequency=440:sample_rate=44100:duration=3 -c:a libmp3lame -b:a 64k tone3-44.mp3
```

The damaged/truncated fixtures derive from the 3 s tones:
`truncated-tone3-48.ogg` is `tone3-48.ogg` cut at the third page boundary
(5122 bytes, so whole pages decode), `truncated-tone3-44.mp3` is the first
45% of `tone3-44.mp3`, and `damaged-tone3-44.mp3` has 128 bytes at the
middle of `tone3-44.mp3` overwritten with 0xFF.
