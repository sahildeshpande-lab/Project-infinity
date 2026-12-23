"""Replaceable structured storage layer for processed audio metadata."""
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd

from config import CARTESIAN_CSV, CARTESIAN_JSON

COLUMNS = [
    "record_id",
    "timestamp",
    "sample_rate",
    "duration",
    "sample_count",
    "rms_amplitude",
    "peak_amplitude",
    "dominant_frequency",
    "processing_status",
]


@dataclass
class CartesianRecord:
    record_id: int
    timestamp: str
    sample_rate: int
    duration: float
    sample_count: int
    rms_amplitude: float
    peak_amplitude: float
    dominant_frequency: float
    processing_status: str


class CartesianDataStore:
    """Pandas + CSV/JSON store designed to be swapped for a real database later."""

    def __init__(self, csv_path: Optional[Path] = CARTESIAN_CSV, json_path: Optional[Path] = CARTESIAN_JSON):
        self.csv_path = csv_path
        self.json_path = json_path
        self._records: List[CartesianRecord] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if self.json_path and self.json_path.exists():
            try:
                raw = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self._records = [CartesianRecord(**item) for item in raw]
            except (OSError, json.JSONDecodeError, TypeError):
                self._records = []

    def add_record(
        self,
        sample_rate: int,
        duration: float,
        sample_count: int,
        rms_amplitude: float,
        peak_amplitude: float,
        dominant_frequency: float,
        processing_status: str,
    ) -> CartesianRecord:
        next_id = (max((r.record_id for r in self._records), default=0) + 1)
        rec = CartesianRecord(
            record_id=next_id,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            sample_rate=int(sample_rate),
            duration=round(float(duration), 4),
            sample_count=int(sample_count),
            rms_amplitude=round(float(rms_amplitude), 6),
            peak_amplitude=round(float(peak_amplitude), 6),
            dominant_frequency=round(float(dominant_frequency), 2),
            processing_status=str(processing_status),
        )
        self._records.append(rec)
        self._persist()
        return rec

    def get_dataframe(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame(columns=COLUMNS)
        return pd.DataFrame([asdict(r) for r in self._records], columns=COLUMNS)

    def clear(self) -> None:
        self._records.clear()
        self._persist()

    def export_csv(self) -> str:
        return self.get_dataframe().to_csv(index=False)

    def export_json(self) -> str:
        return json.dumps([asdict(r) for r in self._records], indent=2)

    def _persist(self) -> None:
        try:
            df = self.get_dataframe()
            if self.csv_path:
                self.csv_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(self.csv_path, index=False)
            if self.json_path:
                self.json_path.parent.mkdir(parents=True, exist_ok=True)
                self.json_path.write_text(self.export_json(), encoding="utf-8")
        except OSError:
            pass
