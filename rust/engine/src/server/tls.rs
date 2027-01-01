//! Optional TLS for the listener (`--tls-cert`, `--tls-key`), using rustls with the `ring` provider that the HTTP
//! client of the engine already links. HTTP/1.1 only.
//!
//! With `--tls-ca FILE` the listener also asks for a client certificate (mTLS): a client
//! without a certificate from that CA is refused at the handshake. That is the router side's
//! `--tls-ca` counterpart, so router and engine authenticate each other.
use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};
use std::{path::Path, sync::Arc};
use tokio_rustls::TlsAcceptor;

fn load_certs(cert: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let certs = CertificateDer::pem_file_iter(cert)
        .map_err(|e| format!("cannot read --tls-cert {}: {e}", cert.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("invalid certificate in {}: {e}", cert.display()))?;
    if certs.is_empty() {
        return Err(format!("--tls-cert {} contains no certificate", cert.display()));
    }
    Ok(certs)
}

#[allow(dead_code)] // the plain-TLS entry point (acceptor_with_ca with no CA serves the same listener)
pub fn acceptor(cert: &Path, key: &Path) -> Result<TlsAcceptor, String> {
    acceptor_with_ca(cert, key, None)
}

/// Like [`acceptor`], plus an optional CA file: when set, clients must present a certificate
/// signed by it (mTLS); when unset, no client certificate is asked for (plain TLS).
pub fn acceptor_with_ca(cert: &Path, key: &Path, ca: Option<&Path>) -> Result<TlsAcceptor, String> {
    let certs = load_certs(cert)?;
    let key = PrivateKeyDer::from_pem_file(key)
        .map_err(|e| format!("cannot read a private key from --tls-key {}: {e}", key.display()))?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let client_auth = match ca {
        None => rustls::server::WebPkiClientVerifier::no_client_auth(),
        Some(ca) => {
            let roots = load_certs(ca).map_err(|e| format!("--tls-ca: {e}"))?;
            let mut roots_store = rustls::RootCertStore::empty();
            for root in roots {
                roots_store
                    .add(root)
                    .map_err(|e| format!("cannot use {} as a trust anchor: {e}", ca.display()))?;
            }
            // builder without .allow_unauthenticated(): a client certificate is required
            rustls::server::WebPkiClientVerifier::builder(Arc::new(roots_store))
                .build()
                .map_err(|e| format!("TLS client authentication setup failed: {e}"))?
        }
    };
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS protocol setup failed: {e}"))?
        .with_client_cert_verifier(client_auth)
        .with_single_cert(certs, key)
        .map_err(|e| format!("certificate and key do not fit together: {e}"))?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(config)))
}
