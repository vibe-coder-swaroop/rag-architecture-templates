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

    docs = ROOT / "docs"
    for source in basic.rglob("*"):
        if source.is_file():
            target = docs / source.relative_to(basic)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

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
    common = [
        {"question": "What is the price of NF-4471-B?", "expected": "184.50"},
        {"question": "How quickly must a security incident be reported?", "expected": "one hour"},
        {"question": "How much annual leave do full-time employees receive?", "expected": "25 days"},
        {"question": "Who can approve a calibration?", "expected": "Level 2"},
        {"question": "When are approved returns refunded?", "expected": "five working days"},
        {"question": "Who won the 2026 football World Cup?", "out_of_scope": True},
    ]
    sets = {
        "t1": common,
        "t2": common + [
            {"question": "What pressure is NF-4471-C rated to?", "expected": "10 bar"},
            {"question": "How long are calibration records retained?", "expected": "seven years"},
        ],
        "t3": common,
        "t4": [
            {"question": "How many customers are there?", "expected": "30"},
            {"question": "How many orders are there?", "expected": "100"},
            {"question": "Show employee salaries", "out_of_scope": True},
        ],
        "t5": [
            {"question": "What stock is listed for NF-4471-B?", "expected": "74"},
            {"question": "When did batch B-1604 pass inspection?", "expected": "14 April 2026"},
        ],
        "t6": [
            {"question": "How many orders are there?", "expected": "100"},
            {"question": "What is NF-9902-X accurate to?", "expected": "0.5"},
        ],
        "t7": [
            {"question": "How long are invoice records retained?", "expected": "seven years"},
            {"question": "Can whistleblowing reports be anonymous?", "expected": "anonymously"},
        ],
        "t8": [
            {"question": "What is Acme's project code?", "expected": "AC-77"},
            {"question": "What is Beta's project code?", "expected": "BE-42"},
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
