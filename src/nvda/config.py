"""Runtime configuration, read only from environment variables.

Decision thresholds are NOT configured here: they are frozen in policy.py so
runtime settings cannot override them during replay.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when the runtime configuration is unusable (e.g. replay without credentials)."""


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    state_path: Path
    mlflow_tracking_uri: str
    log_level: str

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"

    def redacted(self) -> dict:
        """Settings safe to log or expose: the token is never included."""
        return {
            "roll_no": self.roll_no,
            "data_mode": self.data_mode,
            "dataset_path": str(self.dataset_path),
            "market_api_url": self.market_api_url,
            "market_api_token": "***" if self.market_api_token else "",
            "session_id": self.session_id,
            "poll_seconds": self.poll_seconds,
            "bars_limit": self.bars_limit,
            "evidence_path": str(self.evidence_path),
            "state_path": str(self.state_path),
            "mlflow_tracking_uri": self.mlflow_tracking_uri,
        }


def load_settings(env: dict | None = None) -> Settings:
    e = os.environ if env is None else env
    mode = e.get("DATA_MODE", "offline").strip().lower()
    if mode not in ("offline", "replay"):
        raise ConfigError(f"DATA_MODE must be 'offline' or 'replay', got {mode!r}")
    roll = e.get("ROLL_NO", "").strip()
    if not roll:
        raise ConfigError("ROLL_NO is required")
    try:
        poll = float(e.get("POLL_SECONDS", "5"))
        limit = int(e.get("BARS_LIMIT", "750"))
    except ValueError as exc:
        raise ConfigError(f"invalid numeric setting: {exc}") from exc
    if poll <= 0:
        raise ConfigError("POLL_SECONDS must be positive")
    if not 1 <= limit <= 1500:
        raise ConfigError("BARS_LIMIT must be in 1..1500")

    s = Settings(
        roll_no=roll,
        data_mode=mode,
        dataset_path=Path(e.get("DATASET_PATH", "/data/nvda.csv")),
        market_api_url=e.get("MARKET_API_URL", "").strip().rstrip("/"),
        market_api_token=e.get("MARKET_API_TOKEN", "").strip(),
        session_id=e.get("SESSION_ID", "").strip(),
        poll_seconds=poll,
        bars_limit=limit,
        evidence_path=Path(e.get("EVIDENCE_PATH", "/evidence")),
        state_path=Path(e.get("STATE_PATH", "/state")),
        mlflow_tracking_uri=e.get("MLFLOW_TRACKING_URI", "").strip(),
        log_level=e.get("LOG_LEVEL", "INFO"),
    )
    if s.replay:
        missing = [k for k, v in (("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token),
                                  ("SESSION_ID", s.session_id)) if not v]
        if missing:
            raise ConfigError(
                "DATA_MODE=replay requires central credentials; missing: " + ", ".join(missing))
        if s.market_api_url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without the /v1 suffix")
    return s
