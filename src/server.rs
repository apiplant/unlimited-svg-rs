//! HTTP image-to-SVG API, built on ntex. The model is loaded once, requests
//! are admitted through a bounded queue, and inference runs on ntex's blocking
//! pool so image decoding and Candle work do not occupy async workers.

use std::net::TcpListener;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use ntex::http::{header, StatusCode};
use ntex::server::Server;
use ntex::util::BytesMut;
use ntex::web::types::{Payload, State};
use ntex::web::{self, App, HttpRequest, HttpResponse, HttpServer, ServiceConfig};
use serde_json::{json, Value};
use tokio::sync::{Mutex, Semaphore};

use crate::UnlimitedSvg;

/// Maximum encoded image upload size.
pub const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Waiting slots on top of the one in-flight request.
    pub max_queued: usize,
    /// Text appended after the image marker, matching the CLI's `--prompt`.
    pub prompt: String,
    /// Maximum generated tokens, matching the CLI's `--max-new-tokens`.
    pub max_new_tokens: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_queued: 4,
            prompt: " SVG:".to_owned(),
            max_new_tokens: 30000,
        }
    }
}

struct Inner {
    model: Arc<Mutex<UnlimitedSvg>>,
    model_name: String,
    prompt: String,
    max_new_tokens: usize,
    admission: Arc<Semaphore>,
}

#[derive(Clone)]
pub struct ServerState(Arc<Inner>);

impl ServerState {
    fn new(model: UnlimitedSvg, model_name: String, config: ServerConfig) -> Self {
        Self(Arc::new(Inner {
            model: Arc::new(Mutex::new(model)),
            model_name,
            prompt: config.prompt,
            max_new_tokens: config.max_new_tokens,
            admission: Arc::new(Semaphore::new(config.max_queued.saturating_add(1))),
        }))
    }

    async fn execute(&self, image: Vec<u8>) -> Result<Value, ExecError> {
        let permit = self
            .0
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| ExecError::QueueFull)?;
        let mut lock = self.0.model.clone().lock_owned().await;
        let prompt = self.0.prompt.clone();
        let max_new_tokens = self.0.max_new_tokens;
        let model_name = self.0.model_name.clone();
        ntex::rt::spawn_blocking(move || {
            let started = Instant::now();
            let result = lock.infer_bytes(&image, &prompt, max_new_tokens);
            drop(lock);
            drop(permit);
            result.map(|output| {
                let elapsed = started.elapsed();
                eprintln!(
                    "Generated {} tokens in {:.2?} ({:.1} tokens/s)",
                    output.tokens_generated,
                    elapsed,
                    output.tokens_generated as f64 / elapsed.as_secs_f64().max(1e-9)
                );
                json!({
                    "model": model_name,
                    "svg": output.svg,
                    "raw": output.raw,
                    "tokens_generated": output.tokens_generated,
                })
            })
        })
        .await
        .map_err(|error| ExecError::Internal(format!("inference task failed: {error}")))?
        .map_err(|error| ExecError::Internal(error.to_string()))
    }
}

#[derive(Debug)]
enum ExecError {
    QueueFull,
    Internal(String),
}

fn json_response(status: StatusCode, retry_after: bool, body: Value) -> HttpResponse {
    let mut builder = HttpResponse::build(status);
    builder.content_type("application/json");
    if retry_after {
        builder.header("retry-after", "1");
    }
    builder.body(body.to_string())
}

fn invalid(message: impl Into<String>) -> HttpResponse {
    json_response(
        StatusCode::UNPROCESSABLE_ENTITY,
        false,
        json!({"error": {"message": message.into(), "type": "invalid_request_error", "code": 422}}),
    )
}

async fn drain(mut payload: Payload) {
    let mut seen = 0usize;
    while let Some(Ok(chunk)) = payload.recv().await {
        seen += chunk.len();
        if seen > MAX_BODY_BYTES {
            break;
        }
    }
}

async fn read_body(req: &HttpRequest, mut payload: Payload) -> Option<Vec<u8>> {
    let declared = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok());
    if declared.is_some_and(|size| size > MAX_BODY_BYTES) {
        drain(payload).await;
        return None;
    }
    let mut buffer = BytesMut::new();
    while let Some(chunk) = payload.recv().await {
        let chunk = chunk.ok()?;
        if buffer.len() + chunk.len() > MAX_BODY_BYTES {
            drain(payload).await;
            return None;
        }
        buffer.extend_from_slice(&chunk);
    }
    if buffer.is_empty() {
        return None;
    }
    Some(buffer.to_vec())
}

async fn infer(state: State<ServerState>, req: HttpRequest, payload: Payload) -> HttpResponse {
    if let Some(content_type) = req.headers().get(header::CONTENT_TYPE) {
        let mime = content_type
            .to_str()
            .unwrap_or_default()
            .split(';')
            .next()
            .unwrap_or_default()
            .trim();
        if !mime.starts_with("image/") {
            return invalid(format!("Content-Type must be image/* (got '{mime}')"));
        }
    }
    let Some(image) = read_body(&req, payload).await else {
        return invalid("image body is empty or exceeds the 32 MiB limit");
    };
    match state.execute(image).await {
        Ok(result) => json_response(StatusCode::OK, false, result),
        Err(ExecError::QueueFull) => json_response(
            StatusCode::TOO_MANY_REQUESTS,
            true,
            json!({"detail": "inference queue is full"}),
        ),
        Err(ExecError::Internal(cause)) => {
            eprintln!("Unlimited-SVG inference failed: {cause}");
            json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                false,
                json!({"detail": "internal inference error"}),
            )
        }
    }
}

async fn health(state: State<ServerState>) -> HttpResponse {
    json_response(
        StatusCode::OK,
        false,
        json!({"status": "ready", "model": state.0.model_name}),
    )
}

async fn ui_index() -> HttpResponse {
    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(include_str!("../ui/dist/index.html"))
}

async fn ui_javascript() -> HttpResponse {
    HttpResponse::Ok()
        .content_type("text/javascript; charset=utf-8")
        .body(include_bytes!("../ui/dist/assets/app.js").as_slice())
}

async fn ui_stylesheet() -> HttpResponse {
    HttpResponse::Ok()
        .content_type("text/css; charset=utf-8")
        .body(include_bytes!("../ui/dist/assets/app.css").as_slice())
}

pub fn routes(state: ServerState) -> impl FnOnce(&mut ServiceConfig) {
    move |config| {
        config
            .state(state)
            .route("/", web::get().to(ui_index))
            .route("/assets/app.js", web::get().to(ui_javascript))
            .route("/assets/app.css", web::get().to(ui_stylesheet))
            .route("/v1/svg", web::post().to(infer))
            .route("/health", web::get().to(health));
    }
}

pub struct ServerHandle {
    pub port: u16,
    server: Server,
}

impl ServerHandle {
    pub async fn wait(self) {
        let _ = self.server.await;
    }

    pub async fn stop(self) {
        self.server.stop(true).await;
    }
}

/// Bind `host:port` and serve a model that has already been loaded.
pub async fn start_server(
    host: &str,
    port: u16,
    model: UnlimitedSvg,
    config: ServerConfig,
) -> Result<ServerHandle> {
    let state = ServerState::new(model, "baidu/Unlimited-SVG".to_owned(), config);
    let listener = TcpListener::bind((host, port))
        .map_err(|error| anyhow::anyhow!("failed to bind {host}:{port}: {error}"))?;
    let port = listener.local_addr()?.port();
    let server = HttpServer::new(async move || App::new().configure(routes(state.clone())))
        .workers(2)
        .listen(listener)?
        .run();
    Ok(ServerHandle { port, server })
}
