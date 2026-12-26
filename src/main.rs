//! OpenAI-compatible `/v1/audio/transcriptions` shim over whisper-rs (whisper.cpp).
//!
//! Serves local loopback transcription for DeskDive's `openai-transcribe` speech role:
//!
//! ```toml
//! [providers.whisper_local]
//! kind = "openai-transcribe"
//! endpoint = "http://127.0.0.1:8080/v1"
//! model = "whisper-1"
//! ```
//!
//! Env: `WHISPER_MODEL` (default `models/ggml-base.bin`), `WHISPER_PORT` (default `8080`),
//! `WHISPER_USE_GPU` (default `1` = Metal; `0`/`false` → CPU-only context).
//! Audio: 16 kHz mono WAV, the format DeskDive sends to controlled HTTP transcribers.
//!
//! Routes: `POST /v1/audio/transcriptions` (transcribe), `GET /v1/models` (model list,
//! what `deskdive doctor` probes for reachability).

use std::io::Cursor;
use std::sync::{Arc, Mutex};

use axum::{
    extract::{DefaultBodyLimit, Multipart, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use hound::WavReader;
use whisper_rs::{
    get_lang_str, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
};

/// OpenAI-compatible model list for the models the server serves.
async fn models() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": "whisper-1",
            "object": "model",
        }],
    }))
}

struct AppState {
    ctx: Mutex<WhisperContext>,
}

type Err = (StatusCode, String);

fn err(status: StatusCode, msg: impl Into<String>) -> Err {
    (status, msg.into())
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<serde_json::Value>, Err> {
    let mut audio: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;
    let mut model: Option<String> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| err(e.status(), e.body_text()))?
    {
        match field.name() {
            Some("file") => audio = Some(field.bytes().await.map_err(|e| err(e.status(), e.body_text()))?.to_vec()),
            Some("language") => {
                language = Some(field.text().await.map_err(|e| err(e.status(), e.body_text()))?)
            }
            Some("model") => {
                model = Some(field.text().await.map_err(|e| err(e.status(), e.body_text()))?)
            }
            _ => {}
        }
    }
    let bytes = audio.ok_or_else(|| err(StatusCode::BAD_REQUEST, "missing `file` field"))?;

    let reader =
        WavReader::new(Cursor::new(bytes)).map_err(|e| err(StatusCode::BAD_REQUEST, format!("wav: {e}")))?;
    let spec = reader.spec();
    if spec.sample_rate != 16000 || spec.channels != 1 {
        return Err(err(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            format!(
                "expected 16 kHz mono wav, got {} Hz / {} ch",
                spec.sample_rate, spec.channels
            ),
        ));
    }
    let samples: Vec<f32> = reader
        .into_samples::<i16>()
        .map(|s| s.map_err(|e| err(StatusCode::BAD_REQUEST, format!("wav samples: {e}"))))
        .collect::<Result<Vec<i16>, Err>>()?
        .into_iter()
        .map(|s| f32::from(s) / 32768.0)
        .collect();
    if samples.is_empty() {
        return Err(err(StatusCode::BAD_REQUEST, "no samples in audio"));
    }

    let model_name = model.unwrap_or_else(|| "whisper-base".to_string());
    let duration = samples.len() as f64 / 16000.0;
    let (text, lang_id) = tokio::task::spawn_blocking(move || {
        let ctx = state
            .ctx
            .lock()
            .map_err(|_| err(StatusCode::INTERNAL_SERVER_ERROR, "context lock poisoned"))?;
        let mut st = ctx
            .create_state()
            .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });
        // `set_language(None)` (nullptr) makes whisper.cpp auto-detect the language and
        // then transcribe. Do NOT use `set_detect_language(true)`: in whisper.cpp it
        // returns right after detection and leaves the transcript empty.
        params.set_language(language.as_deref());
        st.full(params, &samples)
            .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let mut text = String::new();
        for i in 0..st.full_n_segments() {
            if let Some(seg) = st.get_segment(i) {
                let s = seg
                    .to_str_lossy()
                    .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(s.trim());
            }
        }
        Ok::<_, Err>((text, st.full_lang_id_from_state()))
    })
    .await
    .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("decode task: {e}")))??;

    let lang_code = (lang_id >= 0).then(|| get_lang_str(lang_id).map(str::to_string));
    Ok(Json(serde_json::json!({
        "text": text,
        "language": lang_code,
        "duration": duration,
        "model": model_name,
    })))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::var("WHISPER_MODEL")
        .unwrap_or_else(|_| "models/ggml-base.bin".to_string());
    let mut ctx_params = WhisperContextParameters::default();
    if let Ok(v) = std::env::var("WHISPER_USE_GPU") {
        ctx_params.use_gpu = v != "0" && !v.eq_ignore_ascii_case("false");
    }
    let ctx =
        WhisperContext::new_with_params(&model_path, ctx_params)
            .map_err(|e| {
                format!(
                    "model `{model_path}`: {e}\n\
                     download: curl -L -o {model_path} \
                     https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
                )
            })?;
    let port: u16 = std::env::var("WHISPER_PORT")
        .unwrap_or_else(|_| "8080".to_string())
        .parse()?;
    let state = Arc::new(AppState {
        ctx: Mutex::new(ctx),
    });
    let app = Router::new()
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/models", get(models))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    axum::serve(listener, app).await?;
    Ok(())
}