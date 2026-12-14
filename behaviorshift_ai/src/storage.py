"""SQLite transaction storage with atomic validated batch insertion."""
import sqlite3
from datetime import date


def connect(path=':memory:'):
    db = sqlite3.connect(path)
    db.execute('PRAGMA foreign_keys = ON')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS Customers (customer_id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS Transactions (
            transaction_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL REFERENCES Customers(customer_id),
            purchase_date TEXT NOT NULL,
            amount_cents INTEGER NOT NULL CHECK (amount_cents >= 0),
            status TEXT NOT NULL CHECK (status IN ('completed','cancelled'))
        );
        CREATE INDEX IF NOT EXISTS tx_customer_date ON Transactions(customer_id, purchase_date);
    ''')
    return db


def add_customers(db, ids):
    with db:
        db.executemany('INSERT INTO Customers VALUES (?)', ((i,) for i in ids))


def import_orders(db, rows):
    validated = []
    for order_id, customer_id, purchased, cents, status in rows:
        if not order_id or not customer_id:
            raise ValueError('Missing identifier')
        if date.fromisoformat(purchased).isoformat() != purchased:
            raise ValueError('Date must use YYYY-MM-DD')
        if type(cents) is not int or cents < 0:
            raise ValueError('Amount must be nonnegative integer cents')
        if status not in ('completed', 'cancelled'):
            raise ValueError('Invalid order status')
        validated.append((order_id, customer_id, purchased, cents, status))
    with db:
        db.executemany('INSERT INTO Transactions VALUES (?, ?, ?, ?, ?)', validated)
    return len(validated)
