import json

import pytest

from src.trading import alerts

DEFAULT = "https://discord.com/api/webhooks/1/default"
OPTIONS = "https://discord.com/api/webhooks/2/options"


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "alert_settings.json"
    path.write_text(
        json.dumps({"discord_webhook_url": DEFAULT, "channel_webhooks": {"options": OPTIONS}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(alerts, "ALERT_SETTINGS_PATH", path)
    return path


class _Resp:
    def raise_for_status(self):
        return None


def test_resolve_webhook_routes_and_falls_back(settings_file):
    assert alerts.resolve_webhook("options") == OPTIONS
    assert alerts.resolve_webhook("futures") == DEFAULT  # unmapped -> default
    assert alerts.resolve_webhook(None) == DEFAULT
    # Nested dict must not leak into the flat string settings.
    assert alerts.load_alert_settings()["discord_webhook_url"] == DEFAULT


def test_send_alert_message_posts_to_channel_hook(settings_file, monkeypatch):
    posted = []
    monkeypatch.setattr(alerts.requests, "post", lambda url, **kw: posted.append(url) or _Resp())
    alerts.send_alert_message("hi", channel="options", discord_payload={"content": "x"})
    alerts.send_alert_message("hi")
    assert posted == [OPTIONS, DEFAULT]


def test_save_alert_settings_keeps_channel_map(settings_file):
    alerts.save_alert_settings(discord_webhook_url="https://discord.com/api/webhooks/3/new")
    saved = json.loads(settings_file.read_text(encoding="utf-8"))
    assert saved["channel_webhooks"] == {"options": OPTIONS}
    assert saved["discord_webhook_url"].endswith("/3/new")


def test_send_discord_files_attaches_images(settings_file, monkeypatch, tmp_path):
    img = tmp_path / "plot.png"
    img.write_bytes(b"\x89PNG fake")
    calls = []

    def fake_post(url, data=None, files=None, timeout=None):
        calls.append((url, json.loads(data["payload_json"]), sorted(files or {})))
        return _Resp()

    monkeypatch.setattr(alerts.requests, "post", fake_post)
    out = alerts.send_discord_files({"content": "run"}, files=[img, tmp_path / "missing.png"], channel="options")
    assert calls == [(OPTIONS, {"content": "run"}, ["files[0]"])]
    assert "1 attachment" in out
