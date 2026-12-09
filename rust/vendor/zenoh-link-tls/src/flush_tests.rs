// Copyright 2026 Foxlight Foundation
//
// SPDX-License-Identifier: EPL-2.0 OR Apache-2.0
//
//! Every byte `write_all` has accepted must reach the peer with no further write.
//!
//! tokio-rustls encrypts what it is given and passes the socket as much as the
//! socket takes. When the socket is full, the rest stays in its buffer until
//! the stream is flushed or written again. A link that returns from
//! `write_all` without flushing leaves the end of a message there: the peer
//! receives it only when something else is written, which on an idle Zenoh
//! link is the keep-alive, a quarter of the lease later (2.5 s by default).
//!
//! The test writes while nobody reads until the writer can make no progress,
//! then stops the writer. The peer must be able to read every chunk whose
//! `write_all` returned, although nothing is written on the link any more.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use rustls::pki_types::ServerName;
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};
use zenoh_link_commons::LinkUnicastTrait;

use super::{link_from_stream, tls_ends};
use crate::unicast::LinkUnicastTls;

const CHUNK_BYTES: usize = 8 * 1024;

/// How often the writer's progress is sampled; two equal samples mean the
/// socket is full and the writer is waiting for the reader.
const PROGRESS_SAMPLE: Duration = Duration::from_millis(150);

const DEADLINE: Duration = Duration::from_secs(5);

async fn connected_pair() -> (Arc<LinkUnicastTls>, Arc<LinkUnicastTls>) {
    let ends = tls_ends();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("listener addr");
    let acceptor = TlsAcceptor::from(Arc::clone(&ends.server));
    let connector = TlsConnector::from(Arc::clone(&ends.client));

    let server = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.expect("accept");
        tcp.set_nodelay(true).expect("nodelay");
        let tls = acceptor.accept(tcp).await.expect("server handshake");
        link_from_stream(TlsStream::Server(tls))
    });

    let tcp = TcpStream::connect(addr).await.expect("connect");
    tcp.set_nodelay(true).expect("nodelay");
    let server_name = ServerName::try_from("localhost").expect("server name");
    let tls = connector
        .connect(server_name, tcp)
        .await
        .expect("client handshake");
    let client = Arc::new(link_from_stream(TlsStream::Client(tls)));
    let server = Arc::new(server.await.expect("server task"));
    (client, server)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_accepted_byte_reaches_the_peer_without_another_write() {
    let (client, server) = connected_pair().await;
    let chunk: Arc<[u8]> = (0..CHUNK_BYTES).map(|index| (index % 251) as u8).collect();
    let accepted_chunks = Arc::new(AtomicUsize::new(0));

    let writer_link = Arc::clone(&client);
    let writer_chunk = Arc::clone(&chunk);
    let writer_count = Arc::clone(&accepted_chunks);
    let writer = tokio::spawn(async move {
        loop {
            writer_link
                .write_all(&writer_chunk, None)
                .await
                .expect("tls write");
            writer_count.fetch_add(1, Ordering::SeqCst);
        }
    });

    // Nobody reads, so the writer stops once the socket is full.
    tokio::time::timeout(DEADLINE, async {
        let mut previous = 0;
        loop {
            tokio::time::sleep(PROGRESS_SAMPLE).await;
            let now = accepted_chunks.load(Ordering::SeqCst);
            if now > 0 && now == previous {
                break;
            }
            previous = now;
        }
    })
    .await
    .expect("the writer never filled the socket");

    // From here on nothing is written on the link, as on an idle one.
    writer.abort();
    let _ = writer.await;
    let accepted = accepted_chunks.load(Ordering::SeqCst);

    let mut received = vec![0u8; accepted * CHUNK_BYTES];
    tokio::time::timeout(DEADLINE, server.read_exact(&mut received, None))
        .await
        .expect("bytes that write_all had accepted stayed in the sender's TLS buffer")
        .expect("tls read");
    for delivered in received.chunks(CHUNK_BYTES) {
        assert_eq!(delivered, &chunk[..]);
    }
}
