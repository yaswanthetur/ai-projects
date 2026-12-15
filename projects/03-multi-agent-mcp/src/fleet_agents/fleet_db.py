"""Fleet operations data: machines, parts inventory, and work orders (SQLite)."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "fleet.db"
SERVICE_INTERVAL_HOURS = 250

SCHEMA = """
CREATE TABLE assets (
    asset_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    site TEXT NOT NULL,
    hours INTEGER NOT NULL,
    last_service_hours INTEGER NOT NULL,
    status TEXT NOT NULL,
    fault_code TEXT
);
CREATE TABLE parts (
    part_number TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    compatible_models TEXT NOT NULL,
    quantity_on_hand INTEGER NOT NULL,
    warehouse TEXT NOT NULL,
    unit_price REAL NOT NULL,
    lead_time_days INTEGER NOT NULL
);
CREATE TABLE work_orders (
    work_order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id TEXT NOT NULL REFERENCES assets(asset_id),
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE part_reservations (
    reservation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    part_number TEXT NOT NULL REFERENCES parts(part_number),
    work_order_id INTEGER NOT NULL REFERENCES work_orders(work_order_id),
    quantity INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""

ASSETS = [
    ("EX-1001", "EX-320", "Peoria Quarry", 4120, 3900, "Operating", None),
    ("EX-1002", "EX-320", "Peoria Quarry", 6310, 6250, "Operating", None),
    ("EX-1003", "EX-320", "Dallas Highway Project", 2875, 2500, "Down", "H-214"),
    ("EX-1004", "EX-336", "Denver Logistics Park", 980, 750, "Operating", None),
    ("WL-2001", "WL-950", "Peoria Quarry", 7740, 7500, "Idle", None),
    ("WL-2002", "WL-950", "Dallas Highway Project", 3305, 3250, "Operating", None),
    ("WL-2003", "WL-966", "Denver Logistics Park", 1510, 1250, "Down", "E-117"),
    ("DZ-3001", "DZ-D6", "Dallas Highway Project", 5020, 4990, "Operating", None),
    ("DZ-3002", "DZ-D8", "Denver Logistics Park", 8900, 8600, "Operating", None),
    ("GN-4001", "GN-500", "Peoria Quarry", 12040, 12000, "Operating", None),
]

PARTS = [
    ("PS-7781", "Pump Pressure Sensor", "EX-320,EX-336", 6, "Memphis", 412.00, 2),
    ("HP-2209", "Hydraulic Pump Assembly", "EX-320,EX-336", 0, "Memphis", 7400.00, 21),
    ("HF-1150", "Hydraulic Return Filter", "EX-320,EX-336,WL-950,WL-966", 48, "Memphis", 96.50, 1),
    (
        "OF-0310",
        "Engine Oil Filter",
        "EX-320,EX-336,WL-950,WL-966,DZ-D6,DZ-D8",
        120,
        "Memphis",
        38.00,
        1,
    ),
    ("AF-4410", "Air Filter Kit", "EX-320,EX-336,WL-950,WL-966", 35, "Memphis", 180.00, 1),
    ("TR-5521", "Track Roller", "EX-320,DZ-D6", 14, "Memphis", 950.00, 5),
    ("TS-6602", "Transmission Speed Sensor", "WL-950,WL-966", 2, "Memphis", 288.00, 3),
    ("FI-3390", "Fuel Injector", "EX-336,WL-966,DZ-D8", 9, "Memphis", 1250.00, 4),
    ("BT-1180", "Bucket Teeth Set", "EX-320,EX-336", 22, "Memphis", 640.00, 2),
    ("FD-8840", "Final Drive", "DZ-D6,DZ-D8", 1, "Memphis", 15800.00, 30),
]

WORK_ORDERS = [
    (
        "EX-1003",
        "Pump pressure sensor fault H-214, machine down",
        "Critical",
        "Open",
        "2026-12-10T08:15:00",
    ),
    (
        "WL-2003",
        "Fault E-117 transmission speed sensor intermittent",
        "High",
        "Open",
        "2026-12-11T13:40:00",
    ),
    ("DZ-3002", "Replace worn track rollers", "Medium", "In Progress", "2026-12-02T09:00:00"),
    ("EX-1001", "250-hour service", "Low", "Closed", "2026-11-20T07:30:00"),
]

FAULT_CODES = {
    "H-214": "Pump pressure sensor reading out of range",
    "E-117": "Transmission speed sensor signal lost",
}


def seed(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?)", ASSETS)
        conn.executemany("INSERT INTO parts VALUES (?, ?, ?, ?, ?, ?, ?)", PARTS)
        conn.executemany(
            "INSERT INTO work_orders (asset_id, description, priority, status, created_at) VALUES (?, ?, ?, ?, ?)",
            WORK_ORDERS,
        )
        conn.commit()
    return path


class FleetService:
    """Business operations exposed as tools. Raises ``ValueError`` for invalid requests."""

    PRIORITIES = ("Low", "Medium", "High", "Critical")

    def __init__(self, path: Path) -> None:
        self.path = path
        if not path.exists():
            seed(path)

    @classmethod
    def from_env(cls) -> FleetService:
        return cls(Path(os.getenv("FLEET_DB_PATH", DEFAULT_DB_PATH)))

    def _query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    @staticmethod
    def _with_service(asset: dict[str, Any]) -> dict[str, Any]:
        since = asset["hours"] - asset["last_service_hours"]
        asset["hours_since_service"] = since
        asset["service_due"] = since >= SERVICE_INTERVAL_HOURS
        if asset.get("fault_code"):
            asset["fault_description"] = FAULT_CODES.get(asset["fault_code"], "Unknown fault code")
        return asset

    def list_assets(
        self, site: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM assets WHERE 1=1", []
        if site:
            sql += " AND site LIKE ?"
            params.append(f"%{site}%")
        if status:
            sql += " AND status = ?"
            params.append(status.title())
        return [
            self._with_service(a) for a in self._query(sql + " ORDER BY asset_id", tuple(params))
        ]

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        rows = self._query("SELECT * FROM assets WHERE asset_id = ?", (asset_id.upper(),))
        if not rows:
            raise ValueError(f"Unknown asset_id {asset_id!r}")
        asset = self._with_service(rows[0])
        asset["open_work_orders"] = self.list_work_orders(asset_id=asset["asset_id"])
        return asset

    def list_work_orders(
        self, asset_id: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM work_orders WHERE 1=1", []
        if asset_id:
            sql += " AND asset_id = ?"
            params.append(asset_id.upper())
        if status:
            sql += " AND status = ?"
            params.append(status.title())
        else:
            sql += " AND status <> 'Closed'"
        return self._query(sql + " ORDER BY work_order_id", tuple(params))

    def create_work_order(
        self, asset_id: str, description: str, priority: str = "Medium"
    ) -> dict[str, Any]:
        priority = priority.title()
        if priority not in self.PRIORITIES:
            raise ValueError(f"priority must be one of {self.PRIORITIES}")
        self.get_asset(asset_id)
        with closing(sqlite3.connect(self.path)) as conn:
            cursor = conn.execute(
                "INSERT INTO work_orders (asset_id, description, priority, status, created_at) VALUES (?, ?, ?, 'Open', ?)",
                (
                    asset_id.upper(),
                    description,
                    priority,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
            work_order_id = cursor.lastrowid
        return self._query("SELECT * FROM work_orders WHERE work_order_id = ?", (work_order_id,))[0]

    def search_parts(self, query: str, model: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM parts WHERE (name LIKE ? OR part_number LIKE ?)"
        params: list[Any] = [f"%{query}%", f"%{query}%"]
        if model:
            sql += " AND compatible_models LIKE ?"
            params.append(f"%{model.upper()}%")
        rows = self._query(sql, tuple(params))
        if not rows:
            # Fall back to any-word matching so "pressure sensor pump" still finds "Pump Pressure Sensor".
            words = [w for w in query.split() if len(w) > 2]
            if words:
                clause = " OR ".join("name LIKE ?" for _ in words)
                rows = self._query(
                    f"SELECT * FROM parts WHERE {clause}", tuple(f"%{w}%" for w in words)
                )
                if model:
                    rows = [r for r in rows if model.upper() in r["compatible_models"]]
        return rows

    def check_part_stock(self, part_number: str) -> dict[str, Any]:
        rows = self._query("SELECT * FROM parts WHERE part_number = ?", (part_number.upper(),))
        if not rows:
            raise ValueError(f"Unknown part_number {part_number!r}")
        part = rows[0]
        part["in_stock"] = part["quantity_on_hand"] > 0
        return part

    def reserve_part(self, part_number: str, quantity: int, work_order_id: int) -> dict[str, Any]:
        part = self.check_part_stock(part_number)
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        if part["quantity_on_hand"] < quantity:
            raise ValueError(
                f"Only {part['quantity_on_hand']} of {part_number} on hand; lead time {part['lead_time_days']} days"
            )
        if not self._query("SELECT 1 FROM work_orders WHERE work_order_id = ?", (work_order_id,)):
            raise ValueError(f"Unknown work_order_id {work_order_id}")
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(
                "UPDATE parts SET quantity_on_hand = quantity_on_hand - ? WHERE part_number = ?",
                (quantity, part["part_number"]),
            )
            conn.execute(
                "INSERT INTO part_reservations (part_number, work_order_id, quantity, created_at) VALUES (?, ?, ?, ?)",
                (
                    part["part_number"],
                    work_order_id,
                    quantity,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
        return {
            "reserved": quantity,
            "part_number": part["part_number"],
            "work_order_id": work_order_id,
            "remaining": part["quantity_on_hand"] - quantity,
        }
