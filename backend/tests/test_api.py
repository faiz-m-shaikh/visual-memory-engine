import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from media_factory import BLUE, GREEN, RED, write_image, write_video


def upload(client: TestClient, path: Path, name: str | None = None):  # type: ignore[no-untyped-def]
    return client.post(
        "/api/media", params={"filename": name or path.name}, content=path.read_bytes()
    )


def wait_until_indexed(client: TestClient, expected: int) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        counts = client.get("/api/indexing").json()["counts"]
        if counts["indexed"] + counts["failed"] >= expected:
            return
        time.sleep(0.05)
    raise AssertionError(f"Indexing did not finish: {counts}")


def test_upload_search_inspect_delete(client: TestClient, tmp_path: Path) -> None:
    response = upload(client, write_image(tmp_path / "cup.jpg", RED, marker="cup"))
    assert (response.status_code, response.json()["outcome"]) == (201, "imported")
    media_id = response.json()["media_id"]
    upload(client, write_video(tmp_path / "clip.mp4", [GREEN, BLUE]))
    wait_until_indexed(client, 2)

    found = client.post("/api/search/text", json={"query": "a red cup"}).json()
    top = found["results"][0]
    assert top["media"]["id"] == media_id
    assert top["regions"][0]["label"] == "cup"
    assert {signal["name"] for signal in top["signals"]} == {"semantic", "region", "objects"}

    detail = client.get(f"/api/media/{media_id}").json()
    assert detail["frames"][0]["detections"][0]["searchable"]
    assert detail["locations"] == []  # Managed copies do not expose where they live.
    frame_id = detail["frames"][0]["id"]
    assert client.get(f"/api/frames/{frame_id}/thumbnail").headers["content-type"] == "image/webp"
    assert client.get(f"/api/frames/{frame_id}/image").status_code == 200
    part = client.get(f"/api/media/{media_id}/file", headers={"Range": "bytes=0-9"})
    assert (part.status_code, len(part.content)) == (206, 10)

    assert client.get("/api/objects").json()[0]["label"] == "cup"
    overview = client.get("/api/overview").json()
    assert overview["totals"]["video_frames"] == 2
    assert overview["discoveries"][0]["label"] == "cup"

    assert client.post("/api/media/delete", json={"media_ids": [media_id]}).json()["count"] == 1
    assert client.get(f"/api/media/{media_id}").status_code == 404
    assert client.get(f"/api/frames/{frame_id}/thumbnail").status_code == 404


def test_search_by_uploaded_image(client: TestClient, tmp_path: Path) -> None:
    upload(client, write_image(tmp_path / "a.jpg", RED, seed=1))
    wait_until_indexed(client, 1)
    example = write_image(tmp_path / "b.jpg", RED, seed=2).read_bytes()
    found = client.post("/api/search/image", content=example).json()
    assert len(found["results"]) == 1
    filtered = client.post(
        "/api/search/image", params={"filters": '{"kind":"video"}'}, content=example
    )
    assert filtered.json()["results"] == []
    assert client.post("/api/search/image", params={"filters": "{"}, content=b"").status_code == 422
    assert client.post("/api/search/image", content=b"not an image").status_code == 422


def test_invalid_uploads_are_refused_and_cleaned_up(client: TestClient, tmp_path: Path) -> None:
    junk = tmp_path / "junk.jpg"
    junk.write_bytes(b"not an image")
    assert upload(client, junk).status_code == 422
    settings = client.app.state.services.settings  # type: ignore[attr-defined]
    assert list(settings.paths.incoming.iterdir()) == []

    settings.max_upload_bytes = 100
    assert upload(client, write_image(tmp_path / "a.jpg")).status_code == 413
    assert list(settings.paths.incoming.iterdir()) == []


def test_upload_names_cannot_escape(client: TestClient, tmp_path: Path) -> None:
    image = write_image(tmp_path / "a.jpg")
    media_id = upload(client, image, "../../etc/passwd.jpg").json()["media_id"]
    assert client.get(f"/api/media/{media_id}").json()["filename"] == "passwd.jpg"


def test_other_websites_cannot_use_the_api(client: TestClient) -> None:
    evil = {"Origin": "https://evil.example"}
    assert client.post("/api/indexing/pause", headers=evil).status_code == 403
    assert client.get("/api/overview", headers={"Host": "evil.example"}).status_code == 403
    same = {"Origin": "http://localhost:8765"}
    assert client.post("/api/indexing/pause", headers=same).status_code == 204
    dev = {"Origin": "http://localhost:5173"}
    assert client.post("/api/indexing/resume", headers=dev).status_code == 204


def test_collections(client: TestClient, tmp_path: Path) -> None:
    media_id = upload(client, write_image(tmp_path / "a.jpg")).json()["media_id"]
    wait_until_indexed(client, 1)
    created = client.post("/api/collections", json={"name": "  Trips "}).json()
    assert created["name"] == "Trips"
    assert client.post("/api/collections", json={"name": "Trips"}).status_code == 409
    items = f"/api/collections/{created['id']}/items"
    for _ in range(2):  # Adding twice is harmless.
        assert client.post(items, json={"media_ids": [media_id, 404]}).status_code == 204
    (listed,) = client.get("/api/collections").json()
    assert (listed["item_count"], len(listed["cover_frame_ids"])) == (1, 1)
    page = client.get("/api/media", params={"collection_id": created["id"]}).json()
    assert page["total"] == 1

    client.post(f"{items}/remove", json={"media_ids": [media_id]})
    assert client.get("/api/collections").json()[0]["item_count"] == 0
    client.delete(f"/api/collections/{created['id']}")
    assert client.get("/api/collections").json() == []
    assert client.get("/api/media").json()["total"] == 1


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("post", "/api/search/text", {"query": ""}),
        ("post", "/api/search/text", {"query": "x", "filters": {"objects": ["unicorn"]}}),
        ("get", "/api/media?sort=nonsense", None),
        ("put", "/api/preferences", {"video": {"sample_interval_s": 0}}),
        ("post", "/api/indexing/scans", {"path": "/etc"}),
    ],
)
def test_invalid_input_is_rejected(client: TestClient, method: str, path: str, body) -> None:  # type: ignore[no-untyped-def]
    assert client.request(method, path, json=body).status_code == 422


def test_preferences_persist_and_apply(client: TestClient) -> None:
    preferences = client.get("/api/preferences").json()
    preferences["ranking"] = {"semantic": 1, "region": 0, "objects": 0}
    preferences["index"]["mode"] = "hnsw"
    assert client.put("/api/preferences", json=preferences).json() == preferences
    services = client.app.state.services  # type: ignore[attr-defined]
    services.maintenance.wait()
    assert {s["kind"] for s in client.get("/api/system").json()["indexes"]} == {"hnsw"}
    assert client.post("/api/system/rebuild-index").status_code == 202
    services.maintenance.wait()
    assert all(s["consistent"] for s in client.post("/api/system/repair-index").json())
