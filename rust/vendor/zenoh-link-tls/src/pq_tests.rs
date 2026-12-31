//! Skulk: the data-plane provider negotiates hybrid post-quantum key exchange
//! with a peer that has it, and still connects to a classical-only peer.

use std::{
    io::{Cursor, Read, Write},
    sync::Arc,
};

use rustls::{
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::{verify_tls12_signature, verify_tls13_signature, CryptoProvider},
    pki_types::{CertificateDer, ServerName, UnixTime},
    ClientConnection, DigitallySignedStruct, Error, NamedGroup, ServerConnection,
    SignatureScheme,
};

use crate::utils::data_plane_provider;

// Test-only self-signed P-256 certificate, the same one the concurrent I/O
// test uses.
const CERT_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----
MIIBfTCCASOgAwIBAgIUFCCgjj1A4yw15OS5zdvdwZUBPJwwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJbG9jYWxob3N0MB4XDTI2MTEwMzE1NTIzNloXDTM2MTAzMTE1
NTIzNlowFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYIKoZIzj0D
AQcDQgAEdJOZ4027hsu5kWVNKJ3fKS8ZuofJYK+cvev3yqbd8SGBhJyoMm1fDxDW
CzVNh/vD41lcC0W0kt3rBbVpJlFkkaNTMFEwHQYDVR0OBBYEFOrHLnePcUXlql8y
P6EGWjM+JmiXMB8GA1UdIwQYMBaAFOrHLnePcUXlql8yP6EGWjM+JmiXMA8GA1Ud
EwEB/wQFMAMBAf8wCgYIKoZIzj0EAwIDSAAwRQIhAK5yKysrvlIWdvHn+kc1JG9h
r0SR+jtt3GO21NLy4O2jAiBYZckd6xYSUc18SbOMt5uB8JZImQCsvpzh5280X/Ue
3w==
-----END CERTIFICATE-----
";

const KEY_PEM: &[u8] = b"-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQg3whi2DEKrL4t/CAy
U09twYqqZeaF6Do+WPEfR6u5ZhChRANCAAR0k5njTbuGy7mRZU0ond8pLxm6h8lg
r5y96/fKpt3xIYGEnKgybV8PENYLNU2H+8PjWVwLRbSS3esFtWkmUWSR
-----END PRIVATE KEY-----
";

#[derive(Debug)]
struct SkipServerVerification(Arc<CryptoProvider>);

impl ServerCertVerifier for SkipServerVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls12_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

fn server(provider: Arc<CryptoProvider>) -> ServerConnection {
    let cert = rustls_pemfile::certs(&mut Cursor::new(CERT_PEM))
        .next()
        .expect("cert pem")
        .expect("cert");
    let key = rustls_pemfile::private_key(&mut Cursor::new(KEY_PEM))
        .expect("key pem")
        .expect("key");
    let config = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls versions")
        .with_no_client_auth()
        .with_single_cert(vec![cert], key)
        .expect("server config");
    ServerConnection::new(Arc::new(config)).expect("server connection")
}

fn client(provider: Arc<CryptoProvider>) -> ClientConnection {
    let config = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .expect("tls versions")
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(SkipServerVerification(provider)))
        .with_no_client_auth();
    ClientConnection::new(Arc::new(config), ServerName::try_from("localhost").expect("name"))
        .expect("client connection")
}

/// Run a TLS 1.3 handshake in memory and return the group both sides agreed on.
fn negotiated_group(
    client_provider: Arc<CryptoProvider>,
    server_provider: Arc<CryptoProvider>,
) -> NamedGroup {
    let mut client = client(client_provider);
    let mut server = server(server_provider);
    for _ in 0..16 {
        if !client.is_handshaking() && !server.is_handshaking() {
            break;
        }
        let mut wire = Vec::new();
        client.write_tls(&mut wire).expect("client write");
        server.read_tls(&mut wire.as_slice()).expect("server read");
        server.process_new_packets().expect("server process");
        let mut wire = Vec::new();
        server.write_tls(&mut wire).expect("server write");
        client.read_tls(&mut wire.as_slice()).expect("client read");
        client.process_new_packets().expect("client process");
    }
    assert!(!client.is_handshaking() && !server.is_handshaking(), "handshake did not finish");
    // Application data flows, so the agreed keys work.
    client.writer().write_all(b"ping").expect("client data");
    let mut wire = Vec::new();
    client.write_tls(&mut wire).expect("client write");
    server.read_tls(&mut wire.as_slice()).expect("server read");
    server.process_new_packets().expect("server process");
    let mut received = [0_u8; 4];
    server.reader().read_exact(&mut received).expect("server data");
    assert_eq!(&received, b"ping");
    let client_group = client.negotiated_key_exchange_group().expect("client group").name();
    let server_group = server.negotiated_key_exchange_group().expect("server group").name();
    assert_eq!(client_group, server_group);
    client_group
}

fn classical_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

#[test]
fn data_plane_peers_agree_on_hybrid_post_quantum_key_exchange() {
    assert_eq!(
        negotiated_group(data_plane_provider(), data_plane_provider()),
        NamedGroup::X25519MLKEM768
    );
}

#[test]
fn a_classical_server_still_accepts_a_data_plane_client() {
    assert_eq!(
        negotiated_group(data_plane_provider(), classical_provider()),
        NamedGroup::X25519
    );
}

#[test]
fn a_classical_client_still_reaches_a_data_plane_server() {
    assert_eq!(
        negotiated_group(classical_provider(), data_plane_provider()),
        NamedGroup::X25519
    );
}

#[test]
fn the_data_plane_provider_prefers_the_hybrid_group() {
    let provider = data_plane_provider();
    assert_eq!(provider.kx_groups[0].name(), NamedGroup::X25519MLKEM768);
    assert!(provider.kx_groups.iter().any(|group| group.name() == NamedGroup::X25519));
}
