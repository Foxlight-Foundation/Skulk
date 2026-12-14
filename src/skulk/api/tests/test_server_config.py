"""The relay-only API listener accepts TLS 1.3 and nothing older."""

import ssl
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from skulk.api.server_config import create_operator_relay_server_config

_SERVER_NAME = "gateway.skulk.invalid"


def _write_identity(directory: Path) -> tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, _SERVER_NAME)])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(_SERVER_NAME)]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    certificate_path = directory / "relay-tls.pem"
    key_path = directory / "relay-tls-key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_path, key_path


def _handshake(server_context: ssl.SSLContext, client_context: ssl.SSLContext) -> str:
    """Run an in-memory handshake and return the negotiated protocol version."""
    client_in, client_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    server_in, server_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = client_context.wrap_bio(
        client_in, client_out, server_hostname=_SERVER_NAME
    )
    server = server_context.wrap_bio(server_in, server_out, server_side=True)
    client_done = server_done = False
    for _ in range(20):
        if not client_done:
            try:
                client.do_handshake()
                client_done = True
            except ssl.SSLWantReadError:
                pass
        server_in.write(client_out.read())
        if not server_done:
            try:
                server.do_handshake()
                server_done = True
            except ssl.SSLWantReadError:
                pass
        client_in.write(server_out.read())
        if client_done and server_done:
            version = client.version()
            assert version is not None
            return version
    raise AssertionError("handshake did not finish")


def _relay_context(tmp_path: Path) -> ssl.SSLContext:
    certificate_path, key_path = _write_identity(tmp_path)
    config = create_operator_relay_server_config(52499, certificate_path, key_path)
    assert config.bind == ["127.0.0.1:52499"]
    context = config.create_ssl_context()
    assert context is not None
    return context


def _client_context(tmp_path: Path) -> ssl.SSLContext:
    context = ssl.create_default_context(cafile=str(tmp_path / "relay-tls.pem"))
    return context


def test_relay_listener_context_has_a_tls13_floor(tmp_path: Path) -> None:
    assert _relay_context(tmp_path).minimum_version == ssl.TLSVersion.TLSv1_3


def test_relay_listener_completes_a_tls13_handshake(tmp_path: Path) -> None:
    server = _relay_context(tmp_path)
    assert _handshake(server, _client_context(tmp_path)) == "TLSv1.3"


def test_relay_listener_refuses_a_tls12_client(tmp_path: Path) -> None:
    server = _relay_context(tmp_path)
    client = _client_context(tmp_path)
    client.maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(ssl.SSLError):
        _handshake(server, client)
