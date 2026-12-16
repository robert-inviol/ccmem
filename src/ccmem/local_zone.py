"""The machine's IANA time zone, used for every local date and time ccmem shows or counts."""

import os
from pathlib import Path
from zoneinfo import ZoneInfo

_ZONEINFO_DIR = "zoneinfo/"


class LocalZoneUnknown(RuntimeError):
    pass


def machine_zone(tz_variable: str | None = None, localtime: Path = Path("/etc/localtime")) -> ZoneInfo:
    """The zone named by `TZ`, else the zone `/etc/localtime` links to."""
    name = tz_variable if tz_variable is not None else os.environ.get("TZ")
    if name:
        return ZoneInfo(name.removeprefix(":"))
    target = str(localtime.resolve())
    if _ZONEINFO_DIR not in target:
        raise LocalZoneUnknown(f"cannot name the local time zone: {localtime} resolves to {target}; set TZ")
    return ZoneInfo(target.split(_ZONEINFO_DIR, 1)[1])


LOCAL_ZONE = machine_zone()
