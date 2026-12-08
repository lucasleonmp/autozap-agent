from copy import deepcopy
from datetime import datetime
from operator import eq, ge, gt, le, lt, ne
import re
from types import SimpleNamespace


def value_at(row, column):
    for name in column.split("."):
        row = (row or {}).get(name)
    return row


def comparable(value):
    if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}T", value):
        return datetime.fromisoformat(value)
    return value


class FakeSupabase:
    def __init__(self, tables=None, fail_table=None, professionals=None):
        self.tables = tables or {}
        self.fail_table = fail_table
        self.professionals = professionals or []
        self.queries = []
        self.writes = []

    def table(self, name):
        return Query(self, name)

    def rpc(self, name, args):
        assert name == "get_bookable_professionals"
        assert args.keys() == {"p_workspace_id"}
        return SimpleNamespace(execute=Query(self, name).execute)


class Query:
    def __init__(self, db, table):
        self.db = db
        self.table = table
        self.filters = {}
        self.predicates = []
        self.sort_columns = []
        self.offset = 0
        self.max_rows = None
        self.one = False
        self.changes = None
        self.new_row = None
        self.deleting = False

    def select(self, _columns):
        return self

    def update(self, changes):
        self.changes = changes
        return self

    def insert(self, row):
        self.new_row = row
        return self

    def delete(self):
        self.deleting = True
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self._compare(column, eq, value)

    def neq(self, column, value):
        return self._compare(column, ne, value)

    def gt(self, column, value):
        return self._compare(column, gt, value)

    def gte(self, column, value):
        return self._compare(column, ge, value)

    def lt(self, column, value):
        return self._compare(column, lt, value)

    def lte(self, column, value):
        return self._compare(column, le, value)

    def _compare(self, column, op, value):
        self.predicates.append(lambda row: value_at(row, column) is not None and
                               op(comparable(value_at(row, column)), comparable(value)))
        return self

    def in_(self, column, values):
        self.predicates.append(lambda row: value_at(row, column) in values)
        return self

    def or_(self, condition):
        def matches(row, expr):
            if expr.startswith("and("):
                return all(matches(row, part) for part in expr[4:-1].split(","))
            column, op, value = expr.split(".", 2)
            actual = value_at(row, column)
            if op == "is":
                assert value == "null"
                return actual is None
            op = {"eq": eq, "neq": ne, "lt": lt, "gt": gt}[op]
            return actual is not None and op(comparable(actual), comparable(value))

        parts = re.split(r",(?![^()]*\))", condition)
        self.predicates.append(lambda row: any(matches(row, part) for part in parts))
        return self

    def order(self, column, desc=False):
        self.sort_columns.append((column, desc))
        return self

    def limit(self, count):
        self.max_rows = count
        return self

    def range(self, first, last):
        self.offset = first
        self.max_rows = last + 1
        return self

    def single(self):
        self.one = True
        return self

    maybe_single = single

    def execute(self):
        self.db.queries.append((self.table, self.filters.copy()))
        if self.table == self.db.fail_table:
            raise RuntimeError("private query data")
        if self.table == "get_bookable_professionals":
            return SimpleNamespace(data=deepcopy(self.db.professionals))
        if self.new_row is not None:
            rows = self.db.tables.setdefault(self.table, [])
            row = {"id": f"new-{len(rows)}", **self.new_row}
            rows.append(deepcopy(row))
            self.db.writes.append((self.table, row))
            return SimpleNamespace(data=[deepcopy(row)])
        rows = [
            row for row in self.db.tables.get(self.table, [])
            if all(test(row) for test in self.predicates)
        ]
        for column, desc in reversed(self.sort_columns):
            rows.sort(key=lambda row: row[column], reverse=desc)
        rows = rows[self.offset:self.max_rows]
        if self.deleting:
            table_rows = self.db.tables.get(self.table, [])
            self.db.tables[self.table] = [row for row in table_rows if row not in rows]
            for row in rows:
                self.db.writes.append((self.table, {"deleted": row["id"]}))
            return SimpleNamespace(data=deepcopy(rows))
        if self.changes is not None:
            for row in rows:
                row.update(deepcopy(self.changes))
                self.db.writes.append((self.table, self.changes))
        result = (rows[0] if rows else None) if self.one else rows
        return SimpleNamespace(data=deepcopy(result))
