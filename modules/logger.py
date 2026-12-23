"""Timestamped application event logger with optional JSON persistence."""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import LOG_FILE


class SystemLogger:
    """Records timestamped application events for UI display and export."""

    def __init__(self, log_path: Optional[Path] = LOG_FILE, max_entries: int = 500):
        self.log_path = log_path
        self.max_entries = max_entries
        self._entries: List[Dict[str, Any]] = []
        if self.log_path and self.log_path.exists():
            try:
                loaded = json.loads(self.log_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self._entries = loaded[-self.max_entries :]
            except (OSError, json.JSONDecodeError):
                self._entries = []

    def log(self, level: str, category: str, message: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "level": level.upper(),
            "category": category,
            "message": message,
            "details": details or {},
        }
        self._entries.append(entry)
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries :]
        self._persist()
        return entry

    def info(self, category: str, message: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("INFO", category, message, details)

    def warning(self, category: str, message: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("WARNING", category, message, details)

    def error(self, category: str, message: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.log("ERROR", category, message, details)

    def get_entries(self, level_filter: Optional[str] = None, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = list(reversed(self._entries))
        if level_filter and level_filter != "ALL":
            rows = [r for r in rows if r["level"] == level_filter]
        if category_filter and category_filter != "ALL":
            rows = [r for r in rows if r["category"] == category_filter]
        return rows

    def categories(self) -> List[str]:
        return sorted({r["category"] for r in self._entries})

    def clear(self) -> None:
        self._entries.clear()
        self._persist()

    def export_json(self) -> str:
        return json.dumps(self._entries, indent=2)

    def _persist(self) -> None:
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")
        except OSError:
            pass
