import json
import math
from pathlib import Path
import tempfile
import unittest
from urllib.parse import parse_qs, urlsplit

from comic.movie.comfy_client import (
    ComfyClient,
    ComfyJobError,
    ComfyTimeoutError,
    ComfyUIError,
    detect_comfy_error,
    discover_video_media,
    find_video_media,
)


class FakeResponse:
    def __init__(self, body):
        if isinstance(body, bytes):
            self.body = body
        elif isinstance(body, str):
            self.body = body.encode("utf-8")
        else:
            self.body = json.dumps(body).encode("utf-8")
        self.closed = False

    def read(self):
        return self.body

    def close(self):
        self.closed = True


class FakeOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        if not self.responses:
            raise AssertionError("unexpected HTTP request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


class HistoryOpener:
    def __init__(self, records):
        self.records = list(records)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        record = self.records.pop(0) if self.records else self.records[-1]
        return FakeResponse(json.dumps({"job/1": record}))


class ComfyClientTests(unittest.TestCase):
    def test_health_and_queue_use_expected_endpoints_and_payload(self):
        opener = FakeOpener([
            {"system": {"os": "Windows"}},
            {"prompt_id": "job-123", "number": 7},
        ])
        client = ComfyClient(
            "http://comfy.test/",
            client_id="test-client",
            opener=opener,
        )

        self.assertEqual(client.health_check(), {"system": {"os": "Windows"}})
        self.assertEqual(client.queue_workflow({"1": {"class_type": "SaveVideo"}}), "job-123")
        self.assertEqual(urlsplit(opener.requests[0][0].full_url).path, "/system_stats")
        queue_request = opener.requests[1][0]
        self.assertEqual(urlsplit(queue_request.full_url).path, "/prompt")
        self.assertEqual(queue_request.get_method(), "POST")
        payload = json.loads(queue_request.data.decode("utf-8"))
        self.assertEqual(payload["client_id"], "test-client")
        self.assertEqual(payload["prompt"]["1"]["class_type"], "SaveVideo")

    def test_upload_image_builds_multipart_body_and_returns_load_image_key(self):
        opener = FakeOpener([{"name": "anchor.png", "subfolder": "movie/input"}])
        client = ComfyClient("http://comfy.test", opener=opener)

        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "anchor.png"
            source.write_bytes(b"PNG bytes")
            result = client.upload_image(source, "requested/folder")

        self.assertEqual(result, "movie/input/anchor.png")
        request = opener.requests[0][0]
        self.assertEqual(urlsplit(request.full_url).path, "/upload/image")
        self.assertEqual(request.get_method(), "POST")
        content_type = request.headers["Content-type"]
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        boundary = content_type.split("boundary=", 1)[1]
        body = request.data
        self.assertIn(b'filename="anchor.png"', body)
        self.assertIn(b"Content-Type: image/png", body)
        self.assertIn(b"PNG bytes", body)
        self.assertIn(b'name="subfolder"\r\n\r\nrequested/folder', body)
        self.assertIn(f"--{boundary}--".encode("ascii"), body)

    def test_wait_for_video_polls_history_and_recursively_finds_media(self):
        opener = HistoryOpener([
            {},
            {"status": {"status_str": "success", "completed": True}, "outputs": {
                "node": {"nested": [{"images": [{"filename": "wrong.png"}]}]},
                "video_node": {"result": {"gifs": [{
                    "filename": "clip.WEBM",
                    "subfolder": "movie/01",
                    "type": "output",
                }]}}},
            },
        ])
        sleeps = []
        client = ComfyClient(
            "http://comfy.test",
            timeout=5,
            poll_interval=0.25,
            opener=opener,
            sleeper=sleeps.append,
        )

        media = client.wait_for_video("job/1")

        self.assertEqual(media, {
            "filename": "clip.WEBM",
            "subfolder": "movie/01",
            "type": "output",
        })
        self.assertEqual(len(opener.requests), 2)
        self.assertEqual(urlsplit(opener.requests[0][0].full_url).path, "/history/job%2F1")
        self.assertEqual(sleeps, [0.25])

    def test_wait_for_video_accepts_string_success_status(self):
        opener = HistoryOpener([
            {
                "status": "success",
                "outputs": {
                    "video_node": {
                        "gifs": [{"filename": "clip.mp4"}],
                    }
                },
            }
        ])
        client = ComfyClient(
            "http://comfy.test",
            timeout=1,
            poll_interval=0,
            opener=opener,
        )

        self.assertEqual(client.wait_for_video("job/1"), {
            "filename": "clip.mp4",
            "subfolder": "",
            "type": "output",
        })
        self.assertEqual(len(opener.requests), 1)

    def test_wait_for_job_raises_on_string_error_status(self):
        opener = HistoryOpener([{"status": "error"}])
        client = ComfyClient(
            "http://comfy.test",
            opener=opener,
            sleeper=lambda _: None,
        )

        with self.assertRaisesRegex(ComfyJobError, "failed"):
            client.wait_for_job("job/1", timeout=1, poll_interval=0)

    def test_wait_for_job_raises_on_comfy_execution_error(self):
        opener = HistoryOpener([{
            "status": {
                "status_str": "error",
                "messages": [["execution_error", {"exception_message": "bad node"}]],
            },
        }])
        client = ComfyClient("http://comfy.test", opener=opener, sleeper=lambda _: None)

        with self.assertRaisesRegex(ComfyJobError, "bad node") as raised:
            client.wait_for_job("job/1", timeout=1, poll_interval=0)
        self.assertEqual(raised.exception.prompt_id, "job/1")

    def test_wait_for_job_timeout_is_configurable(self):
        opener = HistoryOpener([{}])
        client = ComfyClient("http://comfy.test", opener=opener, sleeper=lambda _: None)

        with self.assertRaises(ComfyTimeoutError):
            client.wait_for_job("job/1", timeout=0, poll_interval=0)

    def test_timeout_and_polling_values_must_be_finite(self):
        for field in ("timeout", "job_timeout", "request_timeout"):
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        ComfyClient("http://comfy.test", **{field: value})

        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(field="poll_interval", value=value):
                with self.assertRaises(ValueError):
                    ComfyClient("http://comfy.test", poll_interval=value)

        client = ComfyClient(
            "http://comfy.test",
            opener=HistoryOpener([{}]),
            sleeper=lambda _: None,
        )
        with self.assertRaises(ValueError):
            client.wait_for_job("job/1", timeout=math.nan, poll_interval=0)
        with self.assertRaises(ValueError):
            client.wait_for_job("job/1", timeout=1, poll_interval=math.inf)

    def test_download_video_uses_view_query_and_writes_atomically(self):
        opener = FakeOpener([b"video bytes"])
        client = ComfyClient("http://comfy.test/", opener=opener)

        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "nested" / "clip.mp4"
            result = client.download_video(
                {"filename": "clip.mp4", "subfolder": "movie/01", "type": "output"},
                destination,
            )
            self.assertEqual(result, destination)
            self.assertEqual(destination.read_bytes(), b"video bytes")
            self.assertFalse(destination.with_suffix(".mp4.part").exists())

        request = opener.requests[0][0]
        self.assertEqual(urlsplit(request.full_url).path, "/view")
        self.assertEqual(parse_qs(urlsplit(request.full_url).query), {
            "filename": ["clip.mp4"],
            "subfolder": ["movie/01"],
            "type": ["output"],
        })

    def test_download_image_alias_uses_video_download_behavior(self):
        opener = FakeOpener([b"video bytes"])
        client = ComfyClient("http://comfy.test", opener=opener)

        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "clip.mp4"
            result = client.download_image(
                {"filename": "clip.mp4", "subfolder": "movie", "type": "output"},
                destination,
            )

            self.assertEqual(result, destination)
            self.assertEqual(destination.read_bytes(), b"video bytes")

    def test_media_and_error_helpers_handle_nested_shapes(self):
        payload = {
            "outputs": {
                "one": {"images": [{"filename": "still.png"}]},
                "two": {"videos": [{"filename": "a.mp4"}]},
                "three": {"gifs": [{"filename": "b.webm", "subfolder": "x"}]},
            }
        }
        self.assertEqual([item["filename"] for item in discover_video_media(payload)], ["a.mp4", "b.webm"])
        self.assertEqual(find_video_media(payload)["filename"], "a.mp4")
        self.assertIn("node exploded", detect_comfy_error({"node_errors": {"3": "node exploded"}}))
        self.assertFalse(detect_comfy_error({"status": {"status_str": "success"}}))

    def test_invalid_upload_response_is_reported_as_comfy_error(self):
        client = ComfyClient("http://comfy.test", opener=FakeOpener([{}]))
        with self.assertRaises(ComfyUIError):
            client.upload_image(b"bytes")


if __name__ == "__main__":
    unittest.main()
