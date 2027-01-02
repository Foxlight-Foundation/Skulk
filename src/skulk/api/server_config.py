"""Production direct-API transport configuration shared with installed checks."""

from pathlib import Path
from ssl import SSLContext, TLSVersion

from hypercorn.config import Config

from skulk.api.realtime import REALTIME_WEBSOCKET_MAX_MESSAGE_BYTES
from skulk.security.pq_tls import prefer_hybrid_key_exchange
from skulk.shared.logging import InterceptLogger


def create_local_api_server_config(port: int) -> Config:
    """Return direct-API server settings without opening a listener.

    Args:
        port: The configured direct API port; zero permits an ephemeral bind.

    Returns:
        Hypercorn configuration admitting bounded native packets and realtime
        events. Individual endpoints retain their own smaller JSON limits.
    """
    configuration = Config()
    configuration.bind = [f"0.0.0.0:{port}"]
    # Keep the logging bridge aligned with shared.logging. This config is also
    # used by signed installed qualification so transport bounds cannot drift.
    configuration.accesslog = None
    configuration.errorlog = "-"
    configuration.logger_class = InterceptLogger
    configuration.websocket_max_message_size = REALTIME_WEBSOCKET_MAX_MESSAGE_BYTES
    configuration.websocket_ping_interval = 20.0
    return configuration


class _Tls13Config(Config):
    """Hypercorn settings whose TLS context refuses anything below TLS 1.3.

    Hypercorn builds its own context from ``certfile``/``keyfile`` with a
    TLS 1.2 floor, so the floor is raised on that context itself rather than
    on a separately built one. The same context prefers the hybrid
    post-quantum group X25519MLKEM768 and keeps classical fallback
    (`skulk.security.pq_tls`).
    """

    def create_ssl_context(self) -> SSLContext | None:
        """Return Hypercorn's context with a TLS 1.3 floor and hybrid preference."""
        context = super().create_ssl_context()
        if context is not None:
            context.minimum_version = TLSVersion.TLSv1_3
            prefer_hybrid_key_exchange(context)
        return context


def create_operator_relay_server_config(
    port: int, certificate_path: Path, private_key_path: Path
) -> Config:
    """Return settings for the relay-only authenticated TLS listener.

    Args:
        port: Loopback port the relay bridge forwards inner-TLS bytes to.
        certificate_path: The gateway's pinned TLS certificate.
        private_key_path: The certificate's protected private key.

    Returns:
        Hypercorn configuration bound to loopback that accepts TLS 1.3 only,
        prefers hybrid post-quantum key exchange with classical fallback, and
        keeps the direct API's logging and realtime transport bounds.
    """
    configuration = _Tls13Config()
    configuration.bind = [f"127.0.0.1:{port}"]
    configuration.certfile = str(certificate_path)
    configuration.keyfile = str(private_key_path)
    configuration.accesslog = None
    configuration.errorlog = "-"
    configuration.logger_class = InterceptLogger
    configuration.websocket_max_message_size = REALTIME_WEBSOCKET_MAX_MESSAGE_BYTES
    configuration.websocket_ping_interval = 20.0
    return configuration
