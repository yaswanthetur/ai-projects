"""Generate a deterministic dealer-sales SQLite database for demos, tests, and evals."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

REGIONS = {
    "North America": ["United States", "Canada", "Mexico"],
    "Europe": ["Germany", "France", "United Kingdom", "Spain"],
    "Asia Pacific": ["Australia", "Japan", "India", "Singapore"],
    "Latin America": ["Brazil", "Chile", "Peru"],
}
PRODUCTS = {
    "Excavators": [
        ("EX-320 Excavator", 285000),
        ("EX-336 Excavator", 410000),
        ("EX-120 Mini Excavator", 98000),
    ],
    "Wheel Loaders": [
        ("WL-950 Wheel Loader", 345000),
        ("WL-966 Wheel Loader", 420000),
        ("WL-908 Compact Loader", 125000),
    ],
    "Dozers": [("DZ-D6 Dozer", 520000), ("DZ-D8 Dozer", 780000)],
    "Generators": [("GN-500 Generator Set", 145000), ("GN-100 Portable Generator", 38000)],
    "Engines": [("EN-C13 Diesel Engine", 62000), ("EN-C18 Diesel Engine", 88000)],
    "Parts": [
        ("Hydraulic Pump Assembly", 7400),
        ("Track Roller", 950),
        ("Air Filter Kit", 180),
        ("Bucket Teeth Set", 640),
        ("Fuel Injector", 1250),
        ("Final Drive", 15800),
    ],
}
DEALER_PREFIXES = [
    "Summit",
    "Prairie",
    "Coastal",
    "Granite",
    "Pioneer",
    "Atlas",
    "Northern",
    "Delta",
    "Ridge",
    "Harbor",
]
DEALER_SUFFIXES = ["Equipment", "Machinery", "Heavy Industries", "Power Systems"]

SCHEMA = """
CREATE TABLE dealers (
    dealer_id INTEGER PRIMARY KEY,
    dealer_name TEXT NOT NULL,
    region TEXT NOT NULL,
    country TEXT NOT NULL,
    onboarded_date TEXT NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    list_price REAL NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    dealer_id INTEGER NOT NULL REFERENCES dealers(dealer_id),
    order_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('Open', 'Shipped', 'Delivered', 'Cancelled')),
    ship_date TEXT
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL
);
CREATE INDEX idx_orders_dealer ON orders(dealer_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
"""

START, END = date(2024, 1, 1), date(2026, 6, 30)
INACTIVE_DEALERS = 3


def build_database(path: Path, seed: int = 42, n_orders: int = 2500) -> Path:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    dealers = []
    names = [f"{p} {s}" for p in DEALER_PREFIXES for s in DEALER_SUFFIXES]
    rng.shuffle(names)
    for dealer_id, name in enumerate(names[:30], start=1):
        region = rng.choice(list(REGIONS))
        onboarded = START - timedelta(days=rng.randint(100, 2000))
        dealers.append(
            (dealer_id, name, region, rng.choice(REGIONS[region]), onboarded.isoformat())
        )
    conn.executemany("INSERT INTO dealers VALUES (?, ?, ?, ?, ?)", dealers)

    products = []
    for category, items in PRODUCTS.items():
        for name, price in items:
            products.append((len(products) + 1, name, category, float(price)))
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)

    # The last few dealers stop ordering in 2026 so "inactive dealer" questions have answers.
    inactive = {d[0] for d in dealers[-INACTIVE_DEALERS:]}
    span = (END - START).days
    orders, items = [], []
    for order_id in range(1, n_orders + 1):
        dealer_id = rng.choice(dealers)[0]
        order_date = START + timedelta(days=rng.randint(0, span))
        if dealer_id in inactive and order_date.year == 2026:
            order_date = order_date.replace(year=2025)
        age = (END - order_date).days
        status = rng.choices(
            ["Open", "Shipped", "Delivered", "Cancelled"],
            weights=[60, 30, 10, 5] if age < 30 else [2, 8, 82, 8],
        )[0]
        ship_date = None
        if status in ("Shipped", "Delivered"):
            ship_date = (order_date + timedelta(days=rng.randint(2, 21))).isoformat()
        orders.append((order_id, dealer_id, order_date.isoformat(), status, ship_date))

        for product in rng.sample(products, k=rng.choices([1, 2, 3], weights=[60, 30, 10])[0]):
            is_part = product[2] == "Parts"
            quantity = rng.randint(5, 60) if is_part else rng.randint(1, 3)
            discount = rng.uniform(0.0, 0.12)
            items.append(
                (
                    len(items) + 1,
                    order_id,
                    product[0],
                    quantity,
                    round(product[3] * (1 - discount), 2),
                )
            )

    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    conn.commit()
    conn.close()
    return path
