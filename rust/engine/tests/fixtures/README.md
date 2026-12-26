# Audio format fixtures

One second of a 440 Hz sine tone each, made with ffmpeg from `lavfi`, at
44.1 or 48 kHz as the name says (`tone51.wav` is a 44.1 kHz WAV). The decode
tests in `rust/engine/src/asr/decode.rs` run them through `decode_audio` and
check a 16 kHz signal with the tone level intact.
