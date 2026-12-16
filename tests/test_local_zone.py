from pathlib import Path

import pytest

from ccmem.local_zone import LocalZoneUnknown, machine_zone


def test_tz_names_the_zone():
    assert machine_zone(tz_variable=":Europe/Paris").key == "Europe/Paris"


def test_localtime_link_names_the_zone_when_tz_is_unset(tmp_path: Path):
    link = tmp_path / "localtime"
    link.symlink_to("/usr/share/zoneinfo/America/Denver")
    assert machine_zone(tz_variable="", localtime=link).key == "America/Denver"


def test_a_localtime_that_names_no_zone_fails(tmp_path: Path):
    plain = tmp_path / "localtime"
    plain.write_bytes(b"TZif")
    with pytest.raises(LocalZoneUnknown, match="set TZ"):
        machine_zone(tz_variable="", localtime=plain)
