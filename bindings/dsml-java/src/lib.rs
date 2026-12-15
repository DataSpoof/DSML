//! JNI bindings: the native half of `ai.dataspoof.dsml.Model`.
//!
//! Models live in a process-wide handle table (id -> model) instead of behind raw pointers,
//! so this crate has no `unsafe` blocks. The only exemption is `#[no_mangle]`, which
//! JNI needs to export its symbols. A stale or forged handle is an error, not memory
//! corruption. Every DSML error becomes an `ai.dataspoof.dsml.DsmlException`.

#![deny(unsafe_code)]

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::json::Json;
use dsml_core::params::ParamValue;
use dsml_core::{Matrix, Params};
use dsml_security::Signer;
use jni::objects::{JByteArray, JClass, JDoubleArray, JString};
use jni::sys::{jdoubleArray, jint, jlong, jstring};
use jni::JNIEnv;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

type Handle = Arc<RwLock<RustBackend>>;

fn table() -> &'static Mutex<HashMap<i64, Handle>> {
    static T: OnceLock<Mutex<HashMap<i64, Handle>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

static NEXT: AtomicI64 = AtomicI64::new(1);

fn put(m: RustBackend) -> i64 {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, Arc::new(RwLock::new(m)));
    id
}

fn get(id: i64) -> Result<Handle, String> {
    table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned()
        .ok_or_else(|| "model is closed or invalid".to_string())
}

/// Parse `{"n_estimators": 100, "criterion": "gini", ...}` into DSML parameters.
pub fn params_from_json(text: &str) -> Result<Params, String> {
    let mut p = Params::new();
    if text.trim().is_empty() {
        return Ok(p);
    }
    let j = Json::parse(text).map_err(|e| e.to_string())?;
    let obj = j.as_object().ok_or("params must be a JSON object")?;
    for (k, v) in obj {
        let pv = match v {
            Json::Null => ParamValue::None,
            Json::Bool(b) => ParamValue::Bool(*b),
            Json::Number(n) if n.fract() == 0.0 && n.abs() < 9e15 => ParamValue::Int(*n as i64),
            Json::Number(n) => ParamValue::Float(*n),
            Json::String(s) => ParamValue::Str(s.clone()),
            _ => return Err(format!("unsupported value for param '{k}'")),
        };
        p.insert(k.to_lowercase(), pv);
    }
    Ok(p)
}

fn throw<T: Default>(env: &mut JNIEnv, r: Result<T, String>) -> T {
    match r {
        Ok(v) => v,
        Err(msg) => {
            let _ = env.throw_new("ai/dataspoof/dsml/DsmlException", msg);
            T::default()
        }
    }
}

fn matrix(env: &mut JNIEnv, x: &JDoubleArray, rows: jint, cols: jint) -> Result<Matrix, String> {
    let n = env.get_array_length(x).map_err(|e| e.to_string())? as usize;
    let (r, c) = (
        usize::try_from(rows).map_err(|_| "rows < 0")?,
        usize::try_from(cols).map_err(|_| "cols < 0")?,
    );
    if r.checked_mul(c) != Some(n) {
        return Err(format!("x has {n} values, expected rows*cols = {r}*{c}"));
    }
    let mut buf = vec![0.0; n];
    env.get_double_array_region(x, 0, &mut buf)
        .map_err(|e| e.to_string())?;
    Matrix::from_vec(r, c, buf).map_err(|e| e.to_string())
}

fn out_array(env: &mut JNIEnv, v: &[f64]) -> Result<jdoubleArray, String> {
    let a = env
        .new_double_array(v.len() as i32)
        .map_err(|e| e.to_string())?;
    env.set_double_array_region(&a, 0, v)
        .map_err(|e| e.to_string())?;
    Ok(a.into_raw())
}

fn key(env: &mut JNIEnv, k: &JByteArray) -> Result<Option<Signer>, String> {
    if k.is_null() {
        return Ok(None);
    }
    let bytes = env.convert_byte_array(k).map_err(|e| e.to_string())?;
    Signer::new("dsml-java", &bytes)
        .map(Some)
        .map_err(|e| e.to_string())
}

fn string(env: &mut JNIEnv, s: &JString) -> Result<String, String> {
    env.get_string(s)
        .map(String::from)
        .map_err(|e| e.to_string())
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_create(
    mut env: JNIEnv,
    _c: JClass,
    name: JString,
    params: JString,
) -> jlong {
    let r = (|| {
        let name = string(&mut env, &name)?;
        let params = if params.is_null() {
            String::new()
        } else {
            string(&mut env, &params)?
        };
        let m = RustBackend::new(&name, &params_from_json(&params)?).map_err(|e| e.to_string())?;
        Ok(put(m))
    })();
    throw(&mut env, r)
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_fit(
    mut env: JNIEnv,
    _c: JClass,
    h: jlong,
    x: JDoubleArray,
    rows: jint,
    cols: jint,
    y: JDoubleArray,
) {
    let r = (|| {
        let m = matrix(&mut env, &x, rows, cols)?;
        let n = env.get_array_length(&y).map_err(|e| e.to_string())? as usize;
        let mut yv = vec![0.0; n];
        env.get_double_array_region(&y, 0, &mut yv)
            .map_err(|e| e.to_string())?;
        let model = get(h)?;
        let mut g = model.write().map_err(|_| "model lock poisoned")?;
        g.fit(&m, &yv).map_err(|e| e.to_string())
    })();
    throw(&mut env, r)
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_predict(
    mut env: JNIEnv,
    _c: JClass,
    h: jlong,
    x: JDoubleArray,
    rows: jint,
    cols: jint,
) -> jdoubleArray {
    let r = (|| {
        let m = matrix(&mut env, &x, rows, cols)?;
        let p = get(h)?
            .read()
            .map_err(|_| "model lock poisoned")?
            .predict(&m)
            .map_err(|e| e.to_string())?;
        out_array(&mut env, &p)
    })();
    throw(&mut env, r.map(Some)).unwrap_or(std::ptr::null_mut())
}

/// Row-major probabilities; the class count is `length / rows`.
#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_predictProba(
    mut env: JNIEnv,
    _c: JClass,
    h: jlong,
    x: JDoubleArray,
    rows: jint,
    cols: jint,
) -> jdoubleArray {
    let r = (|| {
        let m = matrix(&mut env, &x, rows, cols)?;
        let p = get(h)?
            .read()
            .map_err(|_| "model lock poisoned")?
            .predict_proba(&m)
            .map_err(|e| e.to_string())?;
        out_array(&mut env, p.as_slice())
    })();
    throw(&mut env, r.map(Some)).unwrap_or(std::ptr::null_mut())
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_save(
    mut env: JNIEnv,
    _c: JClass,
    h: jlong,
    path: JString,
    k: JByteArray,
) {
    let r = (|| {
        let path = string(&mut env, &path)?;
        let signer = key(&mut env, &k)?;
        get(h)?
            .read()
            .map_err(|_| "model lock poisoned")?
            .save(Path::new(&path), signer.as_ref())
            .map_err(|e| e.to_string())
    })();
    throw(&mut env, r)
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_load0(
    mut env: JNIEnv,
    _c: JClass,
    path: JString,
    k: JByteArray,
) -> jlong {
    let r = (|| {
        let path = string(&mut env, &path)?;
        let signer = key(&mut env, &k)?;
        Ok(put(
            RustBackend::load(Path::new(&path), signer.as_ref()).map_err(|e| e.to_string())?
        ))
    })();
    throw(&mut env, r)
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_info(
    mut env: JNIEnv,
    _c: JClass,
    h: jlong,
) -> jstring {
    let r = (|| {
        let s = get(h)?
            .read()
            .map_err(|_| "model lock poisoned")?
            .info()
            .to_string_compact();
        env.new_string(s)
            .map(|j| j.into_raw())
            .map_err(|e| e.to_string())
    })();
    throw(&mut env, r.map(Some)).unwrap_or(std::ptr::null_mut())
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_free(_env: JNIEnv, _c: JClass, h: jlong) {
    table().lock().unwrap_or_else(|e| e.into_inner()).remove(&h);
}

#[allow(unsafe_code)] // JNI symbol export
#[no_mangle]
pub extern "system" fn Java_ai_dataspoof_dsml_Model_estimators0(
    mut env: JNIEnv,
    _c: JClass,
) -> jstring {
    let names: Vec<&str> = dsml::estimator_names().into_iter().map(|e| e.0).collect();
    let r = env
        .new_string(names.join(","))
        .map(|j| j.into_raw())
        .map_err(|e| e.to_string());
    throw(&mut env, r.map(Some)).unwrap_or(std::ptr::null_mut())
}

#[cfg(test)]
mod tests {
    #[test]
    fn params_json() {
        let p = super::params_from_json(
            r#"{"n_estimators": 10, "C": 0.5, "criterion": "gini", "x": null}"#,
        )
        .unwrap();
        assert_eq!(p.len(), 4);
        assert!(p.contains_key("c"));
        assert!(super::params_from_json("[1]").is_err());
        assert!(super::get(424242).is_err());
    }
}
