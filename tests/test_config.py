import pytest

from watcher import source


def test_configured_username(tmp_path, monkeypatch):
    path = tmp_path / "config.ini"
    path.write_text("[discord]\nusername =  NewStreamer  \n", encoding="utf-8")
    monkeypatch.setattr(source, "TARGET", source.load_username(path))
    assert source.TARGET == "NewStreamer"
    assert source.matches_target("Discord | NEWSTREAMER")
    assert source.matches_target("Watching newstreamer’s stream")
    assert not source.matches_target("SomeoneElse | Discord")


@pytest.mark.parametrize("settings", ["", "[discord]\n", "[discord]\nusername =   \n"])
def test_missing_or_blank_username_is_rejected(tmp_path, settings):
    path = tmp_path / "config.ini"
    path.write_text(settings, encoding="utf-8")
    with pytest.raises(ValueError, match="username"):
        source.load_username(path)
