# whisper-server

OpenAI-compatible local transcription server in Rust — a thin [axum](https://github.com/tokio-rs/axum) shim over [whisper-rs](https://github.com/tmmster/whisper-rs) (which wraps whisper.cpp), serving `/v1/audio/transcriptions` on loopback so a voice-control agent can transcribe speech with a local Whisper model instead of a cloud API.

Built to wire **DeskDive**'s `openai-transcribe` speech role, but any OpenAI-compatible client works (OpenAI SDK, `curl`, faster-whisper clients, etc.).

## What it is

A single-binary HTTP server:

- **Route:** `POST /v1/audio/transcriptions` (multipart: `file`, `language`, `model`).
- **Audio:** 16 kHz mono PCM16 WAV — the format DeskDive sends to controlled HTTP transcribers.
- **Engine:** whisper-rs 0.16 (`metal` feature ⇒ whisper.cpp on Apple Silicon Metal, with a CPU fallback via `WHISPER_USE_GPU`).
- **Model:** any whisper.cpp `ggml*.bin` (base, tiny, medium, …), loaded at startup from `WHISPER_MODEL`.
- **Response:** `{ text, language, duration, model }` — a subset of the OpenAI response shape.

No API key. Bound to `127.0.0.1` only, so loopback clients never need a credential.

## Requirements

- macOS (Apple Silicon; Metal backend) — works on CPU too via `WHISPER_USE_GPU=0`.
- Rust toolchain (`cargo`, `rustc`) — built with cargo 1.100 / edition 2024.
- A whisper.cpp model file (downloaded on demand, see below).

## Model download

The model is **not** committed (148 MiB binary). Download one:

```sh
# base (default, 147,951,465 bytes, sha256 prefix 60ed5bc3…)
curl -L -o models/ggml-base.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin

# tiny (77,691,713 bytes, sha256 prefix be07e048…) — faster, less accurate
curl -L -o models/ggml-tiny.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin
```

Point `WHISPER_MODEL` at whichever file you downloaded.

## Build & run

```sh
cargo build --release

# default: models/ggml-base.bin on 127.0.0.1:8080
./target/release/whisper-server

# custom model / port / CPU-only
WHISPER_MODEL=models/ggml-medium.bin \
WHISPER_PORT=8091 \
WHISPER_USE_GPU=0 \
./target/release/whisper-server
```

| env var | default | meaning |
|---|---|---|
| `WHISPER_MODEL` | `models/ggml-base.bin` | path to the `ggml*.bin` model |
| `WHISPER_PORT` | `8080` | TCP port to bind (loopback) |
| `WHISPER_USE_GPU` | `1` (Metal) | `0` / `false` → CPU-only context |

## Usage

```sh
curl -s -F "file=@clip.wav;type=audio/wav" \
     -F "model=whisper-1" \
     -F "language=en" \
     http://127.0.0.1:8080/v1/audio/transcriptions | jq
```

Response:

```json
{
  "text": "the quick brown fox jumps over the lazy dog",
  "language": "en",
  "duration": 5.92,
  "model": "whisper-1"
}
```

- `file` — 16 kHz mono PCM16 WAV (the only accepted format; anything else → `415`).
- `language` — optional BCP-47/ISO code; omit it to let Whisper auto-detect.
- `model` — optional label echoed back; defaults to `whisper-base`.

## DeskDive wiring

Add a provider that points at this server and route the `speech` role to it:

```toml
[providers.whisper_local]
kind = "openai-transcribe"
endpoint = "http://127.0.0.1:8080/v1"
model = "whisper-1"

[routing]
speech = "whisper_local"
```

Verify:

```sh
deskdive provider list          # whisper_local → openai-transcribe
deskdive config show            # speech = whisper_local
```

## Notes & debugging

- **Decode path.** `hound` reads PCM16; samples are normalized by `/32768.0` before inference. Raw ±32767 integers would produce `Z-`-token garbage — normalization is mandatory.
- **Greedy sampling** (`best_of: 5`, whisper.cpp default) rather than beam search.
- **Body limit** is 64 MiB (`DefaultBodyLimit`) to accept longer utterances; axum's 2 MiB default would reject them.
- **TTS audio quality.** Local `say`-generated TTS audio (22050 Hz → 16 kHz) can produce degraded transcripts because the resampled TTS signal is low-pass — formant energy in the mid/high mel bands collapses, and Whisper recognizes the words phonetically but degrades the text. Real microphone audio and cleaner TTS voices transcribe cleanly. This is a property of the input audio, not the server.

## License

MIT — see [LICENSE](LICENSE).