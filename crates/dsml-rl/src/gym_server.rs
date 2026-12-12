//! A Gym-compatible environment server over HTTP/JSON, std-only.
//!
//! The routes follow OpenAI's `gym-http-api` protocol, so existing clients for it work. The
//! replies also carry Gymnasium's `terminated` / `truncated` split and an `info` object.
//! `python/dsml_gym.py` is a Gymnasium-style client (`reset()` returns `(obs, info)`,
//! `step()` returns a 5-tuple).
//!
//! | Method and path | Body | Reply |
//! |---|---|---|
//! | `POST /v1/envs/` | `{"env_id": "CartPole-v1"}` | `{"instance_id": "…"}` |
//! | `GET /v1/envs/` | | `{"all_envs": {id: env_id}}` |
//! | `POST /v1/envs/{id}/reset/` | `{"seed": 0}` (optional) | `{"observation": […], "info": {}}` |
//! | `POST /v1/envs/{id}/step/` | `{"action": 1}` or `{"action": [0.3]}` | `{"observation", "reward", "done", "terminated", "truncated", "info"}` |
//! | `GET /v1/envs/{id}/action_space/` | | `{"info": {"name": "Discrete", "n": 2}}` or a `Box` |
//! | `GET /v1/envs/{id}/observation_space/` | | `{"info": {"name": "Box", "shape", "low", "high"}}` |
//! | `POST /v1/envs/{id}/close/` | | `{}` |
//! | `POST /v1/shutdown/` | | `{}`, then the server stops |
//!
//! Environments: `CartPole-v1`, `GridWorld-v0` (4×4), `Pendulum-v1` and `PointMass-v0`.
//! Continuous actions are in `[-1, 1]` (each env scales them internally).
//!
//! **Security.** It binds wherever the caller binds the listener (the CLI defaults to
//! `127.0.0.1`). With a token set, every request must carry `Authorization: Bearer <token>`
//! (compared in constant time). Headers are capped at 16 KiB, bodies at 1 MiB, live instances at
//! [`GymServerConfig::max_instances`], and each connection has a read timeout. Traffic is plain
//! HTTP, so put it behind TLS before exposing it beyond the local machine.

use crate::continuous::{ContinuousEnv, Pendulum, PointMass};
use crate::env::{CartPole, Env, GridWorld, Step};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Result, Rng};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_HEADER: usize = 16 * 1024;
const MAX_BODY: usize = 1 << 20;

/// Server settings.
#[derive(Clone, Debug)]
pub struct GymServerConfig {
    /// Required bearer token (`None` disables authentication; use only on localhost).
    pub token: Option<String>,
    pub max_instances: usize,
    pub read_timeout: Duration,
}

impl Default for GymServerConfig {
    fn default() -> Self {
        GymServerConfig {
            token: None,
            max_instances: 64,
            read_timeout: Duration::from_secs(30),
        }
    }
}

/// Environment ids the server can create.
pub const ENV_IDS: &[&str] = &["CartPole-v1", "GridWorld-v0", "Pendulum-v1", "PointMass-v0"];

enum AnyEnv {
    Discrete(Box<dyn Env + Send>),
    Continuous(Box<dyn ContinuousEnv + Send>),
}

struct Instance {
    env_id: String,
    env: AnyEnv,
    rng: Rng,
    steps: usize,
    /// Episode step limit (to report `truncated`).
    limit: usize,
    needs_reset: bool,
}

fn make_env(id: &str) -> Option<(AnyEnv, usize)> {
    Some(match id {
        "CartPole-v1" => {
            let e = CartPole::default();
            let l = e.max_steps;
            (AnyEnv::Discrete(Box::new(e)), l)
        }
        "GridWorld-v0" => {
            let e = GridWorld::new(4, 4, vec![5, 7]);
            let l = e.max_steps;
            (AnyEnv::Discrete(Box::new(e)), l)
        }
        "Pendulum-v1" => {
            let e = Pendulum::default();
            let l = e.max_steps;
            (AnyEnv::Continuous(Box::new(e)), l)
        }
        "PointMass-v0" => (AnyEnv::Continuous(Box::new(PointMass::default())), 25),
        _ => return None,
    })
}

fn box_space(low: Vec<f64>, high: Vec<f64>) -> Json {
    Json::object()
        .with("name", "Box")
        .with("shape", Json::Array(vec![Json::Number(low.len() as f64)]))
        .with("low", low)
        .with("high", high)
        .with("dtype", "float32")
}

fn observation_space(id: &str, dim: usize) -> Json {
    // JSON has no infinity; f32::MAX stands for an unbounded coordinate
    let big = f32::MAX as f64;
    match id {
        "CartPole-v1" => box_space(
            vec![-4.8, -big, -0.418_879, -big],
            vec![4.8, big, 0.418_879, big],
        ),
        "Pendulum-v1" => box_space(vec![-1.0, -1.0, -8.0], vec![1.0, 1.0, 8.0]),
        "PointMass-v0" => box_space(vec![-1.0], vec![1.0]),
        _ => box_space(vec![0.0; dim], vec![1.0; dim]),
    }
}

fn obs_json(o: &[f32]) -> Json {
    Json::Array(o.iter().map(|&v| Json::Number(v as f64)).collect())
}

struct Shared {
    cfg: GymServerConfig,
    instances: BTreeMap<String, Instance>,
    next_id: u64,
    salt: u64,
    shutdown: bool,
}

fn http_error(status: u16, msg: impl Into<String>) -> (u16, Json) {
    (status, Json::object().with("message", msg.into()))
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Handle one parsed request.
fn route(sh: &mut Shared, method: &str, path: &str, body: &Json) -> (u16, Json) {
    let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
    match (method, parts.as_slice()) {
        ("POST", ["v1", "shutdown"]) => {
            sh.shutdown = true;
            (200, Json::object())
        }
        ("GET", ["v1", "envs"]) => {
            let mut all = Json::object();
            for (k, v) in &sh.instances {
                all.insert(k.clone(), v.env_id.as_str());
            }
            (200, Json::object().with("all_envs", all))
        }
        ("POST", ["v1", "envs"]) => {
            let Some(id) = body.get("env_id").and_then(|v| v.as_str()) else {
                return http_error(400, "missing env_id");
            };
            if sh.instances.len() >= sh.cfg.max_instances {
                return http_error(429, "too many environment instances; close some first");
            }
            let Some((env, limit)) = make_env(id) else {
                return http_error(
                    400,
                    format!("unknown env_id `{id}`; available: {}", ENV_IDS.join(", ")),
                );
            };
            sh.next_id += 1;
            // unguessable-enough ids so clients cannot trivially step each other's envs
            let iid = format!(
                "{:016x}",
                (sh.next_id ^ sh.salt).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            );
            sh.instances.insert(
                iid.clone(),
                Instance {
                    env_id: id.to_string(),
                    env,
                    rng: Rng::new(sh.next_id),
                    steps: 0,
                    limit,
                    needs_reset: true,
                },
            );
            (200, Json::object().with("instance_id", iid))
        }
        (m, ["v1", "envs", iid, action]) => {
            let Some(inst) = sh.instances.get_mut(*iid) else {
                return http_error(404, format!("no environment instance `{iid}`"));
            };
            match (m, *action) {
                ("POST", "reset") => {
                    if let Some(seed) = body.get("seed").and_then(|v| v.as_f64()) {
                        if seed < 0.0 || seed.fract() != 0.0 {
                            return http_error(400, "seed must be a non-negative integer");
                        }
                        inst.rng = Rng::new(seed as u64);
                    }
                    let o = match &mut inst.env {
                        AnyEnv::Discrete(e) => e.reset(&mut inst.rng),
                        AnyEnv::Continuous(e) => e.reset(&mut inst.rng),
                    };
                    inst.steps = 0;
                    inst.needs_reset = false;
                    (
                        200,
                        Json::object()
                            .with("observation", obs_json(&o))
                            .with("info", Json::object()),
                    )
                }
                ("POST", "step") => {
                    if inst.needs_reset {
                        return http_error(400, "call reset before step (episode is over)");
                    }
                    let Some(a) = body.get("action") else {
                        return http_error(400, "missing action");
                    };
                    let st: Step = match &mut inst.env {
                        AnyEnv::Discrete(e) => {
                            let v = a
                                .as_f64()
                                .or_else(|| a.as_array().and_then(|x| x.first()?.as_f64()));
                            match v {
                                Some(v)
                                    if v >= 0.0
                                        && v.fract() == 0.0
                                        && (v as usize) < e.n_actions() =>
                                {
                                    e.step(v as usize, &mut inst.rng)
                                }
                                _ => {
                                    return http_error(
                                        400,
                                        format!(
                                            "action must be an integer in [0, {})",
                                            e.n_actions()
                                        ),
                                    )
                                }
                            }
                        }
                        AnyEnv::Continuous(e) => {
                            let v: Option<Vec<f32>> = match a {
                                Json::Number(x) => Some(vec![*x as f32]),
                                Json::Array(xs) => {
                                    xs.iter().map(|x| x.as_f64().map(|f| f as f32)).collect()
                                }
                                _ => None,
                            };
                            match v {
                                Some(v)
                                    if v.len() == e.action_dim()
                                        && v.iter().all(|x| x.is_finite()) =>
                                {
                                    e.step(&v, &mut inst.rng)
                                }
                                _ => {
                                    return http_error(
                                        400,
                                        format!(
                                            "action must be {} finite number(s) in [-1, 1]",
                                            e.action_dim()
                                        ),
                                    )
                                }
                            }
                        }
                    };
                    inst.steps += 1;
                    let truncated = st.done && inst.steps >= inst.limit;
                    let terminated = st.done && !truncated;
                    if st.done {
                        inst.needs_reset = true;
                    }
                    (
                        200,
                        Json::object()
                            .with("observation", obs_json(&st.obs))
                            .with("reward", st.reward as f64)
                            .with("done", st.done)
                            .with("terminated", terminated)
                            .with("truncated", truncated)
                            .with("info", Json::object()),
                    )
                }
                ("GET", "action_space") => {
                    let info = match &inst.env {
                        AnyEnv::Discrete(e) => Json::object()
                            .with("name", "Discrete")
                            .with("n", e.n_actions()),
                        AnyEnv::Continuous(e) => {
                            box_space(vec![-1.0; e.action_dim()], vec![1.0; e.action_dim()])
                        }
                    };
                    (200, Json::object().with("info", info))
                }
                ("GET", "observation_space") => {
                    let dim = match &inst.env {
                        AnyEnv::Discrete(e) => e.obs_dim(),
                        AnyEnv::Continuous(e) => e.obs_dim(),
                    };
                    (
                        200,
                        Json::object().with("info", observation_space(&inst.env_id, dim)),
                    )
                }
                ("POST", "close") => {
                    sh.instances.remove(*iid);
                    (200, Json::object())
                }
                _ => http_error(404, "unknown route"),
            }
        }
        _ => http_error(404, "unknown route"),
    }
}

fn respond(s: &mut TcpStream, status: u16, body: &Json) {
    let text = body.to_string_compact();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        _ => "Error",
    };
    let _ = write!(
        s,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
    let _ = s.flush();
}

fn handle(mut s: TcpStream, shared: &Mutex<Shared>) {
    let timeout = shared
        .lock()
        .map(|g| g.cfg.read_timeout)
        .unwrap_or(Duration::from_secs(30));
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER {
            return respond(
                &mut s,
                413,
                &Json::object().with("message", "headers too large"),
            );
        }
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let req = lines.next().unwrap_or("");
    let mut it = req.split_whitespace();
    let (method, target) = (it.next().unwrap_or(""), it.next().unwrap_or("/"));
    let path = target.split('?').next().unwrap_or("/").to_string();
    let mut content_length = 0usize;
    let mut auth: Option<String> = None;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            if k == "content-length" {
                match v.parse::<usize>() {
                    Ok(n) if n <= MAX_BODY => content_length = n,
                    _ => {
                        return respond(
                            &mut s,
                            413,
                            &Json::object().with("message", "body too large"),
                        )
                    }
                }
            } else if k == "authorization" {
                auth = Some(v.to_string());
            }
        }
    }
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < content_length {
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
        }
    }
    body.truncate(content_length);
    let Ok(mut sh) = shared.lock() else {
        return respond(
            &mut s,
            500,
            &Json::object().with("message", "server state poisoned"),
        );
    };
    if let Some(tok) = &sh.cfg.token {
        let want = format!("Bearer {tok}");
        if !auth.is_some_and(|a| ct_eq(a.as_bytes(), want.as_bytes())) {
            drop(sh);
            return respond(
                &mut s,
                401,
                &Json::object().with("message", "missing or wrong token"),
            );
        }
    }
    let json = if body.iter().all(|b| b.is_ascii_whitespace()) {
        Json::object()
    } else {
        match std::str::from_utf8(&body)
            .ok()
            .and_then(|t| Json::parse(t).ok())
        {
            Some(j) => j,
            None => {
                drop(sh);
                return respond(
                    &mut s,
                    400,
                    &Json::object().with("message", "body is not JSON"),
                );
            }
        }
    };
    let (status, reply) = route(&mut sh, method, &path, &json);
    drop(sh);
    respond(&mut s, status, &reply);
}

/// Serve requests on `listener` until `POST /v1/shutdown/`.
pub fn serve(listener: TcpListener, cfg: GymServerConfig) -> Result<()> {
    let salt = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ std::process::id() as u64;
    let shared = Arc::new(Mutex::new(Shared {
        cfg,
        instances: BTreeMap::new(),
        next_id: 0,
        salt,
        shutdown: false,
    }));
    listener
        .set_nonblocking(true)
        .map_err(|e| DsmlError::Io(e.to_string()))?;
    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    loop {
        if shared.lock().map(|g| g.shutdown).unwrap_or(true) {
            return Ok(());
        }
        match listener.accept() {
            Ok((s, _)) => {
                let _ = s.set_nonblocking(false);
                // bound the number of concurrent connections
                if active.load(std::sync::atomic::Ordering::SeqCst) >= 64 {
                    let mut s = s;
                    respond(&mut s, 429, &Json::object().with("message", "server busy"));
                    continue;
                }
                active.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let (sh, act) = (shared.clone(), active.clone());
                std::thread::spawn(move || {
                    handle(s, &sh);
                    act.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => return Err(DsmlError::Io(e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn call(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: &str,
        token: Option<&str>,
    ) -> (u16, Json) {
        let mut s = TcpStream::connect(addr).unwrap();
        let auth = token
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        write!(
            s,
            "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        let status: u16 = out[9..12].parse().unwrap();
        let body = out.split("\r\n\r\n").nth(1).unwrap();
        (status, Json::parse(body).unwrap())
    }

    fn start(cfg: GymServerConfig) -> (SocketAddr, std::thread::JoinHandle<Result<()>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        (addr, std::thread::spawn(move || serve(l, cfg)))
    }

    #[test]
    fn gym_protocol_round_trip() {
        let (addr, h) = start(GymServerConfig::default());
        let (st, j) = call(
            addr,
            "POST",
            "/v1/envs/",
            r#"{"env_id":"CartPole-v1"}"#,
            None,
        );
        assert_eq!(st, 200);
        let id = j.req_str("instance_id").unwrap().to_string();
        let (_, sp) = call(
            addr,
            "GET",
            &format!("/v1/envs/{id}/action_space/"),
            "",
            None,
        );
        assert_eq!(sp.get("info").unwrap().req_f64("n").unwrap(), 2.0);
        let (_, os) = call(
            addr,
            "GET",
            &format!("/v1/envs/{id}/observation_space/"),
            "",
            None,
        );
        assert_eq!(os.get("info").unwrap().req_str("name").unwrap(), "Box");
        // stepping before reset is refused
        let (st, _) = call(
            addr,
            "POST",
            &format!("/v1/envs/{id}/step/"),
            r#"{"action":0}"#,
            None,
        );
        assert_eq!(st, 400);
        let (_, r1) = call(
            addr,
            "POST",
            &format!("/v1/envs/{id}/reset/"),
            r#"{"seed":7}"#,
            None,
        );
        let (_, r2) = call(
            addr,
            "POST",
            &format!("/v1/envs/{id}/reset/"),
            r#"{"seed":7}"#,
            None,
        );
        assert_eq!(
            r1.get("observation"),
            r2.get("observation"),
            "seeded resets match"
        );
        let mut n = 0;
        loop {
            let (st, s) = call(
                addr,
                "POST",
                &format!("/v1/envs/{id}/step/"),
                r#"{"action":1}"#,
                None,
            );
            assert_eq!(st, 200);
            n += 1;
            if s.get("done").unwrap().as_bool().unwrap() {
                assert_eq!(s.get("terminated").unwrap().as_bool(), Some(true));
                break;
            }
        }
        assert!(n < 100, "always pushing right fails quickly");
        // bad inputs
        assert_eq!(
            call(addr, "POST", "/v1/envs/", r#"{"env_id":"Nope"}"#, None).0,
            400
        );
        assert_eq!(call(addr, "POST", "/v1/envs/zzz/reset/", "", None).0, 404);
        assert_eq!(call(addr, "POST", "/v1/envs/", "not json", None).0, 400);
        let (_, p) = call(
            addr,
            "POST",
            "/v1/envs/",
            r#"{"env_id":"Pendulum-v1"}"#,
            None,
        );
        let pid = p.req_str("instance_id").unwrap().to_string();
        call(addr, "POST", &format!("/v1/envs/{pid}/reset/"), "", None);
        assert_eq!(
            call(
                addr,
                "POST",
                &format!("/v1/envs/{pid}/step/"),
                r#"{"action":[0.1,0.2]}"#,
                None
            )
            .0,
            400
        );
        let (st, s) = call(
            addr,
            "POST",
            &format!("/v1/envs/{pid}/step/"),
            r#"{"action":[0.5]}"#,
            None,
        );
        assert_eq!(st, 200);
        assert!(s.req_f64("reward").unwrap() <= 0.0);
        let (_, all) = call(addr, "GET", "/v1/envs/", "", None);
        assert_eq!(all.get("all_envs").unwrap().as_object().unwrap().len(), 2);
        assert_eq!(
            call(addr, "POST", &format!("/v1/envs/{pid}/close/"), "", None).0,
            200
        );
        call(addr, "POST", "/v1/shutdown/", "", None);
        h.join().unwrap().unwrap();
    }

    #[test]
    fn token_and_limits() {
        let (addr, h) = start(GymServerConfig {
            token: Some("s3cret-token".into()),
            max_instances: 1,
            ..Default::default()
        });
        assert_eq!(call(addr, "GET", "/v1/envs/", "", None).0, 401);
        assert_eq!(call(addr, "GET", "/v1/envs/", "", Some("wrong")).0, 401);
        let tok = Some("s3cret-token");
        assert_eq!(
            call(
                addr,
                "POST",
                "/v1/envs/",
                r#"{"env_id":"PointMass-v0"}"#,
                tok
            )
            .0,
            200
        );
        assert_eq!(
            call(
                addr,
                "POST",
                "/v1/envs/",
                r#"{"env_id":"PointMass-v0"}"#,
                tok
            )
            .0,
            429
        );
        // oversized body is refused before it is read
        let mut s = TcpStream::connect(addr).unwrap();
        write!(
            s,
            "POST /v1/envs/ HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n"
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 413"), "{out}");
        call(addr, "POST", "/v1/shutdown/", "", tok);
        h.join().unwrap().unwrap();
    }
}
