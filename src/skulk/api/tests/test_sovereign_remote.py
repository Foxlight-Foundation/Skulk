# pyright: reportPrivateUsage=false
"""Exercise a management node without hosting a Library, including on Windows."""

from functools import partial
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from skulk.api.main import API
from skulk.api.preservation_forwarding import HOP_HEADER
from skulk.api.sovereign import (
    LibraryEntry,
    LibraryPage,
    LibrarySelection,
    LibraryStart,
    LibraryStatus,
)
from skulk.store.sovereign_session import Progress


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["127.0.0.1", "100.88.129.92", "192.168.1.11"])
async def test_management_node_routes_only_exact_library_controls(peer: str) -> None:
    """Forward a direct review and start once, retaining neither headers nor model files."""
    node = object.__new__(API)
    node.set_preservation_provider(None)
    node._sovereign = None
    app = FastAPI()
    root = "/store/sovereign"
    app.get(root)(node.sovereign_models)
    app.post(root + "/review")(node.sovereign_review)
    app.post(root + "/place")(node.sovereign_place)
    app.post(root + "/status")(node.sovereign_status)
    host = "http://100.88.129.94:52415"
    owner = AsyncMock(return_value=host)
    requests: list[str] = []
    review = LibraryEntry(
        review_id="3" * 64,
        model_id="demo/model",
        repository="demo/model",
        revision="b" * 40,
        quantization="Q4",
        size_bytes=42,
        requires_owner_approval=True,
    )
    selection = LibrarySelection(copy_id="1" * 64, manifest_id="2" * 64)
    start = LibraryStart(review_id=review.review_id, approve_owner_copy=True)
    operation = LibraryStatus(review_id=review.review_id)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers[HOP_HEADER] == "1"
        assert not {"origin", "cookie", "authorization"}.intersection(
            request.headers.keys()
        )
        assert str(request.url).startswith(host + root)
        path = request.url.path
        requests.append(path)
        if path == root:
            assert request.method == "GET"
            return httpx.Response(200, json=LibraryPage(models=(review,)).model_dump())
        assert request.method == "POST"
        if path == root + "/review":
            assert LibrarySelection.model_validate_json(request.content) == selection
            return httpx.Response(200, json=review.model_dump())
        if path == root + "/place":
            actual = LibraryStart.model_validate_json(request.content)
            if actual.review_id != start.review_id:
                return httpx.Response(
                    409, json={"error": {"message": "review_expired"}}
                )
            assert actual == start
            raise httpx.ReadTimeout("reply lost")
        assert path == root + "/status"
        assert LibraryStatus.model_validate_json(request.content) == operation
        return httpx.Response(200, json={"state": "ready"})

    address = "http://100.88.129.93:52415"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 4300)),
        base_url=address,
        headers={"Origin": address, "Cookie": "local=only", "Authorization": "local"},
    ) as browser:
        with (
            patch.object(node, "_preservation_forward_url", owner),
            patch.object(
                httpx,
                "AsyncClient",
                partial(httpx.AsyncClient, transport=httpx.MockTransport(handle)),
            ),
        ):
            for header in (
                {"Forwarded": "for=other"},
                {"X-Forwarded-Host": "other"},
                {"Origin": "http://100.88.129.94:52415"},
            ):
                assert (await browser.get(root, headers=header)).status_code == 403
            assert (
                await browser.get(root, headers={HOP_HEADER: "1"})
            ).status_code == 503
            owner.assert_not_awaited()
            assert not requests
            assert LibraryPage.model_validate_json(
                (await browser.get(root)).content
            ).models == (review,)
            result = await browser.post(root + "/review", json=selection.model_dump())
            assert LibraryEntry.model_validate_json(result.content) == review
            result = await browser.post(root + "/place", json=start.model_dump())
            assert result.status_code == 503 and "start_unconfirmed" in result.text
            result = await browser.post(root + "/status", json=operation.model_dump())
            assert Progress.model_validate_json(result.content).state == "ready"
            assert requests == [
                root,
                root + "/review",
                root + "/place",
                root + "/status",
            ]
            expired = start.model_copy(update={"review_id": "4" * 64})
            result = await browser.post(root + "/place", json=expired.model_dump())
            assert result.status_code == 409 and "review_expired" in result.text
