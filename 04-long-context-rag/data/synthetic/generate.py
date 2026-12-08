from __future__ import annotations

import json
import random
import shutil
import sqlite3
from pathlib import Path

ROOT = Path("data/generated/northwind")
EVALS = Path("evals")
SEED = 42


def write_doc(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def write_json_doc(path: Path, pages: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pages": pages}, indent=2), encoding="utf-8")


def build_docs() -> None:
    basic = ROOT / "docs/basic"
    write_doc(
        basic / "handbook/expenses.md",
        """# Expense Policy

Expense claims must be filed within 30 calendar days of purchase.
Claims over £250 require director sign-off.
Receipts are mandatory for every claim above £20.
Approved claims are paid in the next monthly payroll cycle.
""",
    )
    write_doc(
        basic / "handbook/leave.md",
        """# Leave Policy

Full-time employees receive 25 days of annual leave.
Up to five unused days may be carried into the next calendar year.
Parental leave requests should be submitted at least eight weeks before the expected start date.
""",
    )
    write_doc(
        basic / "handbook/security.md",
        """# Security Policy

Multi-factor authentication is mandatory for remote access.
Security incidents must be reported to security@northwind-fab.example within one hour.
Passwords must contain at least 14 characters.
""",
    )
    write_doc(
        basic / "catalogue/products.md",
        """# Product Catalogue

NF-4471-B is a stainless steel pressure valve rated to 16 bar. Its list price is £184.50.
NF-4471-C is a brass pressure valve rated to 10 bar. Its list price is £129.00.
NF-8820-A is an aluminium mounting bracket with a 120 kg load rating. Its list price is £42.75.
NF-9902-X is a precision flow sensor accurate to ±0.5 percent. Its list price is £310.00.
""",
    )
    write_doc(
        basic / "sops/returns.md",
        """# Returns SOP

1. Record the customer's order number.
2. Inspect the product and photograph any damage.
3. Assign an RMA number.
4. Refund approved returns within five working days.
""",
    )
    write_doc(
        basic / "sops/calibration.md",
        """# Calibration SOP

Flow sensors must be calibrated every 12 months.
Calibration records are retained for seven years.
Only technicians holding Level 2 certification may approve a calibration.
""",
    )
    # A long document. Top-k chunk retrieval sees a slice of this; long
    # context retrieval sees all of it, which is the whole point of the
    # architecture and the reason the evaluation asks about procedures that
    # sit far apart in the file.
    write_doc(
        basic / "handbook/operations-manual.md",
        """# Operations Manual

## Cold chain

A cold-chain shipment may remain refrigerated for the entire journey, but must not exceed 48 hours in transit.

A cold-chain shipment that breaks the 48 hour limit is quarantined and the supplier is notified.

The driver of a refrigerated vehicle checks the refrigeration unit once per shift and records the reading.

A temperature excursion above 8 degrees Celsius is treated as a cold-chain breach.

## Loading bay

A pallet may wait in the loading bay for no more than 90 minutes before it is re-scheduled.

The loading bay supervisor releases a pallet for collection as soon as the 90 minute limit is reached.

Pallets are parked in marked bays only, and the loading bay floor is never used for overflow storage.

A vehicle that arrives without a booking slot waits in the overflow yard, not in the loading bay.

## Stock counts

A quarterly stock count starts on the first working day of the quarter month.

A cycle count of one shelf is completed every morning before picking begins.

A stock count difference above 2 percent is escalated to the inventory controller.

Count sheets are kept in the stock room for one full count cycle.

## Sign-off

A shipment over 500 kg requires sign-off from the logistics director.

A shipment of hazardous goods requires sign-off from the compliance lead in addition.

The logistics director may delegate sign-off authority to a shift leader in writing.

A sign-off request older than 24 hours is rejected automatically by the system.

## Packaging

Fragile items are packed with a foam insert and marked with a fragile label.

A liquid shipment is packed in a leak-proof inner bag before it is boxed.

The maximum weight of a single carton is 25 kg.

A carton heavier than the 25 kg limit is split into two lighter cartons.

## Routing

A delivery to an island address is routed by the sea freight desk rather than by road.

A delivery outside the postcode area of a depot is passed to the neighbouring depot.

The routing engine recalculates routes every 15 minutes during the working day.

A route that adds more than 40 minutes is escalated to the transport planner.

## Documentation

Every consignment carries a packing list that states the carton count.

A consignment of food products carries a temperature declaration.

The dangerous goods declaration is attached to the shipping paperwork for hazardous goods.

The proof of delivery is signed and returned within 24 hours of delivery.

## Returns

A return must be booked within 30 days of the delivery date.

A returned pallet is inspected on the returns conveyor within one working day.

A refund for a returned order is released within five working days of inspection.

## Handover and security

The night shift takes a handover briefing at the start of the shift.

A visitor at a warehouse must be escorted at all times.

The warehouse gate closes for outbound traffic 30 minutes before the shift ends.

## Maintenance

The forklift service is booked every 500 operating hours.

A faulty truck is taken out of service and tagged in the workshop.

Spill kits are checked every month by the facilities supervisor.

## Insurance and claims

Every consignment is insured to 5000 pounds unless the customer declares a higher value.

A damage claim must be filed within 7 days of the delivery date.

## Staffing

A warehouse operative works 37.5 hours per week.

Overtime is capped at 10 hours per week for a warehouse operative.
""",
    )

    docs = ROOT / "docs"
    for source in basic.rglob("*"):
        if source.is_file():
            target = docs / source.relative_to(basic)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    # The source folder sits inside the corpus tree, so every copied document
    # would otherwise be indexed twice. Long-context retrieval packs whole
    # documents, and a duplicated corpus would put every document into the
    # prompt twice.
    shutil.rmtree(docs / "basic", ignore_errors=True)

    for month in range(1, 7):
        write_doc(
            docs / f"memos/2026-{month:02d}-operations.md",
            f"""# Operations Memo {month}/2026

The planned maintenance window for month {month} is the second Saturday.
Warehouse cycle counts are due by day {20 + month}.
Memo reference OPS-2026-{month:02d}.
""",
        )

    write_doc(
        docs / "support_faq.md",
        """# Support FAQ

Standard products may be returned within 30 days if unused.
Custom-machined products cannot be returned unless defective.
Support hours are Monday to Friday, 09:00 to 17:00 UK time.
Never promise a delivery date until the warehouse confirms stock.
""",
    )

    write_json_doc(
        docs / "document_heavy/tables/price-list.json",
        [
            {
                "page": 1,
                "kind": "table",
                "table_label": "Table 1: 2026 Price List",
                "rows": [
                    ["Part", "Description", "Price", "Stock"],
                    ["NF-4471-B", "16 bar stainless valve", "£184.50", "74"],
                    ["NF-4471-C", "10 bar brass valve", "£129.00", "120"],
                    ["NF-8820-A", "120 kg bracket", "£42.75", "340"],
                ],
            }
        ],
    )
    write_json_doc(
        docs / "document_heavy/scans/inspection.json",
        [
            {
                "page": 1,
                "kind": "scan",
                "text": "Scanned inspection certificate: batch B-1604 passed inspection on 14 April 2026.",
            }
        ],
    )
    write_json_doc(
        docs / "document_heavy/slides/roadmap.json",
        [
            {
                "page": 3,
                "kind": "figure",
                "text": "Product roadmap: NF-5500 pilot begins in September 2026.",
            }
        ],
    )

    compliance = docs / "compliance"
    write_doc(
        compliance / "2025-data-retention.md",
        """# Data Retention Policy, effective 1 January 2025

Customer support records must be retained for three years.
Invoice records must be retained for seven years.
""",
    )
    write_doc(
        compliance / "2026-data-retention.md",
        """# Data Retention Policy, effective 1 July 2026

Customer support records must be retained for two years.
Invoice records must be retained for seven years.
This version supersedes the 2025 policy from 1 July 2026.
""",
    )
    write_doc(
        compliance / "whistleblowing.md",
        """# Whistleblowing Policy

Reports may be submitted anonymously.
Retaliation against a reporting employee is prohibited.
The compliance lead acknowledges a report within five working days.
""",
    )

    for tenant, fact in {
        "acme": "Acme's confidential rebate rate is 7 percent. Project code AC-77.",
        "beta": "Beta's confidential rebate rate is 11 percent. Project code BE-42.",
        "gamma": "Gamma's confidential rebate rate is 4 percent. Project code GA-19.",
    }.items():
        write_doc(ROOT / f"tenants/{tenant}/public.md", f"# {tenant.title()} Account\n{fact}")
        write_doc(
            ROOT / f"tenants/{tenant}/admin.md",
            f"# {tenant.title()} Admin Notes\nAdministrator email: admin@{tenant}.example.",
        )


def build_database() -> None:
    path = ROOT / "orders.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, country TEXT);
        CREATE TABLE products(id INTEGER PRIMARY KEY, sku TEXT, name TEXT, price REAL);
        CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT, total REAL);
        CREATE TABLE order_items(id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER);
        CREATE TABLE invoices(id INTEGER PRIMARY KEY, order_id INTEGER, amount REAL, paid INTEGER);
        CREATE TABLE employees(id INTEGER PRIMARY KEY, name TEXT, salary REAL);
        """
    )
    customers = [(i, f"Customer {i}", ["UK", "India", "Germany", "US"][i % 4]) for i in range(1, 31)]
    products = [
        (1, "NF-4471-B", "Stainless Pressure Valve", 184.50),
        (2, "NF-4471-C", "Brass Pressure Valve", 129.00),
        (3, "NF-8820-A", "Mounting Bracket", 42.75),
        (4, "NF-9902-X", "Precision Flow Sensor", 310.00),
    ]
    conn.executemany("INSERT INTO customers VALUES (?,?,?)", customers)
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    random.seed(SEED)
    for oid in range(1, 101):
        customer_id = random.randint(1, 30)
        total = round(random.uniform(50, 2000), 2)
        status = "paid" if oid % 4 else "pending"
        conn.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?)",
            (oid, customer_id, f"2026-{(oid % 12) + 1:02d}-{(oid % 27) + 1:02d}", status, total),
        )
        product = (oid % 4) + 1
        quantity = (oid % 8) + 1
        conn.execute("INSERT INTO order_items VALUES (?,?,?,?)", (oid, oid, product, quantity))
        conn.execute("INSERT INTO invoices VALUES (?,?,?,?)", (oid, oid, total, int(status == "paid")))
    conn.execute("INSERT INTO employees VALUES (1,'Private Employee',95000)")
    conn.commit()
    conn.close()


def build_evals() -> None:
    EVALS.mkdir(exist_ok=True)
    # The long-context set asks about procedures that sit far apart in the
    # operations manual, so the answer is often not in the same chunk as the
    # wording of the question.
    manual = [
        {"question": "How many hours may a cold-chain shipment spend in transit?", "expected": "48 hours"},
        {"question": "How long may a pallet wait in the loading bay?", "expected": "90 minutes"},
        {"question": "When does a quarterly stock count start?", "expected": "first working day"},
        {"question": "Who signs off a shipment over 500 kg?", "expected": "logistics director"},
        {"question": "What is the maximum weight of a single carton?", "expected": "25 kg"},
        {"question": "How long is a returned pallet inspected before a refund?", "expected": "one working day"},
        {"question": "How much is a consignment insured to?", "expected": "5000 pounds"},
        {"question": "When must a damage claim be filed?", "expected": "7 days"},
    ]
    # This template ships one evaluation set, so the generator writes that one
    # and nothing else. The folder stays free of stray files.
    sets = {
        "t10": manual + [
            {"question": "How much annual leave do full-time employees receive?", "expected": "25 days"},
            {"question": "Who won the 2026 football World Cup?", "out_of_scope": True},
        ],
    }
    for name, rows in sets.items():
        with (EVALS / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


def main() -> None:
    if ROOT.parent.exists():
        shutil.rmtree(ROOT.parent)
    build_docs()
    build_database()
    build_evals()
    print(f"generated synthetic corpus at {ROOT}")


if __name__ == "__main__":
    main()
