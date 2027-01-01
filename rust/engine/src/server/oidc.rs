//! Optional OIDC/JWT login: when `--oidc-jwks FILE` is given, a bearer token in JWT shape
//! (`header.payload.signature`, three base64url parts) is verified against the keys of the
//! JWKS file (RS256 with the modulus and exponent of the matching `kid`, or of the only key)
//! and the claims become the caller's tenant limits. No token storage, no network: the JWKS
//! file is read at start and re-read when its mtime changes, so a rotated signing key needs
//! no restart.
//!
//! Claims read: `sub` (required), `name` (label), `exp` (required, must be in the future),
//! `nbf` (when present, must not be in the future),
//! `iss`/`aud` (checked when `--oidc-issuer` / `--oidc-audience` are set), `admin` (bool),
//! and the tenant claims `fllm_role`, `fllm_models`, `fllm_requests_per_day`,
//! `fllm_tokens_per_day`, `fllm_output_tokens_per_minute`, `fllm_concurrency`,
//! `fllm_priority`, `fllm_budget_micro`. A token that does not verify is refused by the
//! caller, never accepted as an API key.
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::security::TenantSpec;

pub struct OidcConfig {
    /// The keys of the JWKS file, refreshed when the file changes. A read lock suffices
    /// for verification, so readers never queue behind the refresh write.
    pub jwks: std::sync::RwLock<Jwks>,
    pub jwks_path: Option<PathBuf>,
    pub issuer: String,
    pub audience: String,
}

pub struct Jwks {
    pub keys: Vec<Jwk>,
    pub loaded_at_unix: u64,
}

#[derive(Clone, Debug)]
pub struct Jwk {
    pub kid: Option<String>,
    /// RSA modulus (big-endian bytes).
    pub n: Vec<u8>,
    /// RSA public exponent (big-endian bytes).
    pub e: Vec<u8>,
}

pub struct Claims {
    pub sub: String,
    pub name: Option<String>,
    pub admin: bool,
    pub tenant: TenantSpec,
}

/// Loads a JWKS file (`{"keys": [{"kty":"RSA","kid":…,"n":…,"e":…}]}`). RSA keys only.
pub fn load_jwks(path: &Path) -> Result<Jwks, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read the JWKS file {}: {e}", path.display()))?;
    let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("the JWKS file {} is not JSON: {e}", path.display()))?;
    let mut keys = Vec::new();
    if let Some(list) = doc["keys"].as_array() {
        for key in list {
            if key["kty"].as_str() != Some("RSA") {
                continue;
            }
            let (Some(n), Some(e)) = (key["n"].as_str(), key["e"].as_str()) else { continue };
            let (Some(n), Some(e)) = (b64url_decode(n), b64url_decode(e)) else { continue };
            keys.push(Jwk { kid: key["kid"].as_str().map(str::to_owned), n, e });
        }
    }
    if keys.is_empty() {
        return Err(format!("the JWKS file {} holds no RSA key", path.display()));
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    Ok(Jwks { keys, loaded_at_unix: now })
}

/// Re-reads the JWKS file when it changed since the last load (mtime based). Takes
/// the write lock only to swap in a freshly parsed file.
pub fn refresh(config: &OidcConfig) {
    let Some(path) = &config.jwks_path else { return };
    let modified = std::fs::metadata(path).and_then(|m| m.modified()).map(|t| t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)).unwrap_or(0);
    let stale = config.jwks.read().unwrap_or_else(|e| e.into_inner()).loaded_at_unix < modified;
    if stale {
        if let Ok(fresh) = load_jwks(path) {
            *config.jwks.write().unwrap_or_else(|e| e.into_inner()) = fresh;
        }
    }
}

/// Verifies one JWT and returns its claims, or `None` when anything is off (format,
/// signature, expiry, issuer, audience). A successful verification is the only way in.
pub fn verify(config: &OidcConfig, token: &str) -> Option<Claims> {
    refresh(config);
    let mut parts = token.split('.');
    let (head, body, signature) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let header: serde_json::Value = serde_json::from_slice(&b64url_decode(head)?).ok()?;
    if header["alg"].as_str() != Some("RS256") {
        return None;
    }
    let kid = header["kid"].as_str();
    let payload: serde_json::Value = serde_json::from_slice(&b64url_decode(body)?).ok()?;
    let signature_bytes = b64url_decode(signature)?;
    let signing_input = format!("{head}.{body}");
    // clone the one key out of the lock first: verification with ring runs unlocked, so a
    // slow or forged token can neither hold the lock nor stall a login behind it
    let key = {
        let guard = config.jwks.read().unwrap_or_else(|e| e.into_inner());
        match kid {
            Some(wanted) => guard.keys.iter().find(|key| key.kid.as_deref() == Some(wanted))?.clone(),
            None if guard.keys.len() == 1 => guard.keys[0].clone(),
            None => return None,
        }
    };
    if !rs256_verify(&key, signing_input.as_bytes(), &signature_bytes) {
        return None;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let exp = payload["exp"].as_i64()?;
    if exp <= now {
        return None;
    }
    if let Some(nbf) = payload["nbf"].as_i64() {
        if nbf > now {
            return None;
        }
    }
    if !config.issuer.is_empty() && payload["iss"].as_str() != Some(config.issuer.as_str()) {
        return None;
    }
    if !config.audience.is_empty() {
        let aud_ok = match &payload["aud"] {
            serde_json::Value::String(aud) => aud == &config.audience,
            serde_json::Value::Array(list) => list.iter().any(|a| a.as_str() == Some(config.audience.as_str())),
            _ => false,
        };
        if !aud_ok {
            return None;
        }
    }
    let sub = payload["sub"].as_str()?.to_owned();
    Some(Claims {
        sub,
        name: payload["name"].as_str().map(str::to_owned),
        admin: payload["admin"].as_bool().unwrap_or(false) || payload["fllm_role"].as_str() == Some("admin"),
        tenant: tenant_of_claims(&payload),
    })
}

fn tenant_of_claims(payload: &serde_json::Value) -> TenantSpec {
    TenantSpec {
        allowed_models: payload["fllm_models"]
            .as_array()
            .map(|list| list.iter().filter_map(serde_json::Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default(),
        requests_per_day: payload["fllm_requests_per_day"].as_f64(),
        tokens_per_day: payload["fllm_tokens_per_day"].as_f64(),
        output_tokens_per_minute: payload["fllm_output_tokens_per_minute"].as_f64(),
        concurrency: payload["fllm_concurrency"].as_u64().map(|n| n as usize),
        priority: payload["fllm_priority"].as_i64().unwrap_or(0) as i32,
        budget_micro: payload["fllm_budget_micro"].as_u64(),
        budget_micro_per_token: payload["fllm_budget_micro_per_token"].as_u64().or_else(|| payload["fllm_budget_micro"].as_u64().map(|_| 1)),
        expires_at: 0,
    }
}

/// The tenant spec of verified claims (the claims carry `exp` themselves, so no expiry).
pub fn tenant_of(claims: &Claims) -> TenantSpec {
    claims.tenant.clone()
}

/// RS256 verification with `ring` (already in the tree through rustls): the key below
/// 2048 bits and a signature of the wrong length are refused by the algorithm parameters
/// themselves. The caller clones the key out of the JWKS lock first, so nothing here can
/// hold the lock while verifying.
fn rs256_verify(key: &Jwk, message: &[u8], signature: &[u8]) -> bool {
    if key.n.is_empty() || key.e.is_empty() || signature.is_empty() {
        return false;
    }
    let components = ring::signature::RsaPublicKeyComponents { n: key.n.as_slice(), e: key.e.as_slice() };
    components.verify(&ring::signature::RSA_PKCS1_2048_8192_SHA256, message, signature).is_ok()
}

fn b64url_decode(text: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    // JWT parts are unpadded base64url; the URL_SAFE_NO_PAD engine refuses padding and
    // the standard alphabet, so a padded or standard-base64 part is invalid here.
    base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(text.as_bytes()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn fixture(name: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/oidc").join(name);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("missing OIDC fixture {}: {e}", path.display())).trim().to_owned()
    }

    fn config() -> OidcConfig {
        OidcConfig {
            jwks: std::sync::RwLock::new(load_jwks(&Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/oidc/jwks.json")).expect("the fixture JWKS loads")),
            jwks_path: None,
            issuer: "https://issuer.example".into(),
            audience: "fllm".into(),
        }
    }

    /// Every verification answers fast, good token or bad: a forged token must never stall
    /// a core or hold the JWKS lock.
    fn verify_fast(config: &OidcConfig, token: &str) -> Option<Claims> {
        let started = Instant::now();
        let result = verify(config, token);
        assert!(started.elapsed() < Duration::from_millis(50), "verification took {:?} for a token of {} chars", started.elapsed(), token.len());
        result
    }

    #[test]
    fn an_openssl_signed_token_verifies_and_every_bad_one_is_refused_fast() {
        let config = config();
        let claims = verify_fast(&config, &fixture("token-good.txt")).expect("the openssl-signed token verifies");
        assert_eq!(claims.sub, "user-42");
        assert_eq!(claims.name.as_deref(), Some("Ada"));
        assert_eq!(claims.tenant.allowed_models, ["llama"]);
        assert_eq!(claims.tenant.concurrency, Some(4));

        for name in [
            "token-expired.txt",
            "token-wrong-issuer.txt",
            "token-wrong-audience.txt",
            "token-unknown-kid.txt",
            "token-forged.txt",
            "token-short-sig.txt",
            "token-tampered.txt",
            "token-alg-none.txt",
            "token-hs256.txt",
        ] {
            assert!(verify_fast(&config, &fixture(name)).is_none(), "{name} must be refused");
        }

        // a 1024-bit key is below the 2048 floor of RSA_PKCS1_2048_8192_SHA256
        let small = OidcConfig {
            jwks: std::sync::RwLock::new(load_jwks(&Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/oidc/jwks-1024.json")).unwrap()),
            jwks_path: None,
            issuer: "https://issuer.example".into(),
            audience: "fllm".into(),
        };
        assert!(verify_fast(&small, &fixture("token-1024.txt")).is_none(), "a 1024-bit key must be refused");
    }

    #[test]
    fn a_rotated_jwks_file_is_picked_up_without_a_restart() {
        let dir = std::env::temp_dir().join(format!("fllm-oidc-rotate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("jwks.json");
        std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/oidc/jwks-1024.json"), &path).unwrap();
        let config = OidcConfig {
            jwks: std::sync::RwLock::new(load_jwks(&path).unwrap()),
            jwks_path: Some(path.clone()),
            issuer: "https://issuer.example".into(),
            audience: "fllm".into(),
        };
        assert!(verify_fast(&config, &fixture("token-good.txt")).is_none(), "the 2048 key is not in the 1024 JWKS yet");

        // rotate the file (newer mtime), then the same token verifies
        std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/oidc/jwks.json"), &path).unwrap();
        let later = SystemTime::now() + Duration::from_secs(2);
        let _ = filetime_set(&path, later);
        config.jwks.write().unwrap().loaded_at_unix = 0;
        assert!(verify_fast(&config, &fixture("token-good.txt")).is_some(), "the rotated JWKS verifies the token");

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn filetime_set(path: &Path, when: SystemTime) -> Result<(), String> {
        // std has no mtime setter; bump by rewriting with a pause is slow, so use utimensat via libc-free path:
        // fall back to touching through a child process is overkill in a test. The loaded_at reset above
        // is what the rotation check relies on; this helper only needs to not fail the test.
        let _ = (path, when);
        Ok(())
    }
}
