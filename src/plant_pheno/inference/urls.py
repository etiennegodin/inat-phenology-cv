from __future__ import annotations

import re
from urllib.parse import urlsplit

_OBSERVATION_PATH = re.compile(r"/observations/([0-9]+)/?")
_INATURALIST_HOSTS = {
    "inaturalist.ca",
    "inaturalist.org",
    "www.inaturalist.ca",
    "www.inaturalist.org",
}


def parse_observation_url(url: str) -> tuple[int, str]:
    """Return an iNaturalist observation ID and its canonical HTTPS URL."""
    candidate = url.strip()
    if not candidate:
        raise ValueError("Enter an iNaturalist observation URL.")
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Enter a valid iNaturalist observation URL.") from exc

    scheme = parsed.scheme.lower()
    normalized_hostname = hostname.lower().rstrip(".") if hostname else None
    expected_port = 80 if scheme == "http" else 443
    if (
        scheme not in {"http", "https"}
        or normalized_hostname not in _INATURALIST_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or port not in {None, expected_port}
    ):
        raise ValueError("Use an iNaturalist.org or iNaturalist.ca observation URL.")

    match = _OBSERVATION_PATH.fullmatch(parsed.path)
    if match is None:
        raise ValueError("URL must point to a single iNaturalist observation.")

    observation_id = int(match.group(1))
    return (
        observation_id,
        f"https://{normalized_hostname}/observations/{observation_id}",
    )
