"""The relay-only API listener: TLS 1.3 only, hybrid key exchange preferred.

The hybrid handshakes need an OpenSSL 3.5 or newer command-line tool as the
peer (Python 3.13 cannot choose client groups) and skip without one.
"""

import shutil
import socket
import ssl
import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from skulk.api.server_config import create_operator_relay_server_config
from skulk.security.pq_tls import (
    HYBRID_GROUP,
    HYBRID_OPENSSL,
    offers_hybrid_by_default,
)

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


@pytest.mark.parametrize("group", ["X25519", "prime256v1"])
def test_relay_listener_accepts_a_classical_only_peer(
    tmp_path: Path, group: str
) -> None:
    """A phone that offers no hybrid group still connects: preference never excludes."""
    server = _relay_context(tmp_path)
    client = _client_context(tmp_path)
    # Python 3.13 can only restrict a context to exactly one group, which is
    # what a classical-only peer offers.
    client.set_ecdh_curve(group)
    assert _handshake(server, client) == "TLSv1.3"


def _hybrid_openssl() -> str | None:
    """An OpenSSL 3.5 or newer command-line tool, which can offer X25519MLKEM768."""
    candidates = [
        shutil.which("openssl"),
        "/opt/homebrew/opt/openssl@3/bin/openssl",
        "/usr/local/opt/openssl@3/bin/openssl",
    ]
    for candidate in candidates:
        if candidate is None or not Path(candidate).is_file():
            continue
        try:
            version = subprocess.run(
                [candidate, "version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.split()
        except OSError:
            continue
        if len(version) < 2 or version[0] != "OpenSSL":
            continue
        numbers = tuple(int(part) for part in version[1].split(".")[:2] if part.isdigit())
        if numbers >= HYBRID_OPENSSL:
            return candidate
    return None


def _negotiated_group(
    tool: str, server_context: ssl.SSLContext, groups: str | None
) -> str:
    """Connect ``openssl s_client`` to a listener and return its connection report."""
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def serve() -> None:
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(10)
            try:
                with server_context.wrap_socket(connection, server_side=True) as tls:
                    tls.recv(1)
            except (OSError, ssl.SSLError):
                pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    command = [
        tool,
        "s_client",
        "-connect",
        f"127.0.0.1:{port}",
        "-servername",
        _SERVER_NAME,
        "-tls1_3",
    ]
    if groups is not None:
        command += ["-groups", groups]
    try:
        report = subprocess.run(
            command,
            input="",
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    finally:
        thread.join(timeout=10)
        listener.close()
    return report.stdout + report.stderr


def _require_hybrid(tool: str | None) -> str:
    if tool is None:
        pytest.skip("no OpenSSL 3.5 or newer command-line tool on this machine")
    if not offers_hybrid_by_default() and not hasattr(ssl.SSLContext, "set_groups"):
        pytest.skip(f"this interpreter's TLS library ({ssl.OPENSSL_VERSION}) has no ML-KEM")
    return tool


def test_relay_listener_negotiates_hybrid_with_a_hybrid_peer(tmp_path: Path) -> None:
    """A peer offering its default groups (hybrid first) gets X25519MLKEM768."""
    tool = _require_hybrid(_hybrid_openssl())
    report = _negotiated_group(tool, _relay_context(tmp_path), None)
    assert HYBRID_GROUP in report, report


def test_relay_listener_accepts_a_hybrid_only_peer(tmp_path: Path) -> None:
    tool = _require_hybrid(_hybrid_openssl())
    report = _negotiated_group(tool, _relay_context(tmp_path), HYBRID_GROUP)
    assert HYBRID_GROUP in report, report
    assert "TLSv1.3" in report, report


def test_relay_listener_falls_back_for_a_classical_peer_tool(tmp_path: Path) -> None:
    tool = _require_hybrid(_hybrid_openssl())
    report = _negotiated_group(tool, _relay_context(tmp_path), "X25519")
    assert "TLSv1.3" in report, report
    assert HYBRID_GROUP not in report, report

