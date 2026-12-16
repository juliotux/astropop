# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Lightweight SQLite + Astropy Table store for file collections."""

from __future__ import annotations

import base64
import os
import sqlite3 as sql
import typing as _t

import numpy as np
import numpy.typing as _npt
from astropy.table import Table

from ._typing import PathLike as _PathLike

_ID_KEY = '__id__'
_ROW_KEY = '__astropop_rowid__'
_B32_COL_PREFIX = '__b32__'
_RowIndex = int | np.integer


def _quote_ident(name: str) -> str:
    """Double-quote a SQLite identifier safely."""
    return '"' + name.replace('"', '""') + '"'


def _decode_legacy_col(name: str) -> str:
    """Decode legacy dbastable Base32-prefixed column names."""
    if not name.startswith(_B32_COL_PREFIX):
        return name
    encoded = name[len(_B32_COL_PREFIX):]
    pad = (-len(encoded)) % 8
    return base64.b32decode(encoded + '=' * pad).decode('utf-8')


def _sanitize_sql_value(value: object) -> str | int | float | bytes | bool | None:
    """Convert NumPy scalars to native Python types supported by sqlite3."""
    if value is None or isinstance(value, (bytes, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (str, np.str_)):
        return str(value)
    raise TypeError(f'Unsupported SQLite value type: {type(value)!r}')


def _fix_row_index(index: int, length: int) -> int:
    """Normalize negative row indices and validate bounds."""
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError('Row index out of range.')
    return index


class _SQLiteColumn:
    """Lightweight read-only view of a single SQLite table column."""

    def __init__(self, db: _SQLiteDatabase, table: str, name: str) -> None:
        self._db = db
        self._table = table
        self._name = name

    @property
    def values(self) -> list[_t.Any]:
        """Return all column values in table row order."""
        return [row[0] for row in self._db.select(self._table, columns=[self._name])]

    def __contains__(self, item: object) -> bool:
        """Check membership in the column values."""
        return item in self.values

    def __getitem__(self, item: _RowIndex) -> _t.Any:
        """Return a value at the given row index."""
        return self.values[int(item)]


class _SQLiteTable:
    """SQLite-backed table store supporting dynamic columns and Astropy Table export."""

    def __init__(self, db: _SQLiteDatabase, name: str) -> None:
        self._db = db
        self._name = name

    @property
    def column_names(self) -> list[str]:
        """List user column names in table order."""
        return self._db.column_names(self._name)

    def select(
        self,
        columns: _t.Sequence[str] | None=None,
        where: _t.Mapping[str, object] | None=None,
    ) -> list[tuple[_t.Any, ...]]:
        """Query rows matching exact equality criteria."""
        return self._db.select(self._name, columns=columns, where=where)

    def as_table(self) -> Table:
        """Return a fresh `~astropy.table.Table` copy of the table contents."""
        cols = self.column_names
        if len(self) == 0:
            return Table(names=cols)
        return Table(rows=self.select(), names=cols)

    def add_column(
        self,
        name: str,
        data: _t.Sequence[object] | None=None,
    ) -> None:
        """Add a column to the table, optionally populated with values."""
        self._db.add_column(self._name, name, data=data)

    def add_rows(
        self,
        data: _t.Mapping[str, object],
        add_columns: bool=False,
    ) -> None:
        """Insert a row mapping into the table."""
        self._db.add_rows(self._name, data, add_columns=add_columns)

    def delete_row(self, index: int) -> None:
        """Delete a row by zero-based index."""
        self._db.delete_row(self._name, index)

    def index_of(self, where: _t.Mapping[str, object]) -> int:
        """Return the zero-based row index of the first row matching ``where``."""
        matches = self.select(columns=[_ID_KEY], where=where)
        return int(matches[0][0]) - 1

    def __len__(self) -> int:
        """Return the number of rows in the table."""
        return self._db.count(self._name)

    def __getitem__(self, item: str) -> _SQLiteColumn:
        """Return a column view matching ``item`` case-insensitively."""
        self._db._resolve_column(self._name, item)
        return _SQLiteColumn(self._db, self._name, item)

    def __setitem__(
        self,
        item: str | tuple[str, _RowIndex],
        value: _t.Any,
    ) -> None:
        """Set a full column (creating it if absent) or a single cell."""
        if isinstance(item, tuple):
            if len(item) != 2 or not isinstance(item[0], str) or isinstance(
                item[1], (bool, np.bool_)
            ) or not isinstance(item[1], (int, np.integer)):
                raise KeyError(f'{item}')
            self._db.set_item(self._name, item[0], int(item[1]), value)
            return
        if isinstance(item, str):
            try:
                self._db.set_column(self._name, item, value)
            except KeyError:
                self._db.add_column(self._name, item, data=value)
            return
        raise KeyError(f'{item}')


class _SQLiteDatabase:
    """Minimal SQLite database wrapper for FitsFileGroup."""

    def __init__(self, database: _PathLike=':memory:') -> None:
        self._db_name = ':memory:' if database == ':memory:' else os.fspath(database)
        self._con = sql.connect(self._db_name)

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        con = getattr(self, '_con', None)
        if con is not None:
            con.close()
            self._con = None

    def __del__(self) -> None:
        """Ensure SQLite file descriptors are released on garbage collection."""
        self.close()

    @property
    def table_names(self) -> list[str]:
        """List all user tables in the SQLite database."""
        rows = self._con.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name != 'sqlite_sequence';"
        ).fetchall()
        return [r[0] for r in rows]

    def add_table(
        self,
        table: str,
        columns: _t.Sequence[str] | None=None,
    ) -> None:
        """Create a new table with an internal row key and optional columns."""
        cols_sql = [f'{_quote_ident(_ROW_KEY)} INTEGER PRIMARY KEY AUTOINCREMENT']
        if columns:
            cols_sql.extend(_quote_ident(col) for col in columns)
        stmt = f"CREATE TABLE {_quote_ident(table)} ({', '.join(cols_sql)});"
        self._con.execute(stmt)
        self._con.commit()

    def drop_table(self, table: str) -> None:
        """Drop an existing table."""
        self._con.execute(f"DROP TABLE {_quote_ident(table)};")
        self._con.commit()

    def _raw_columns(self, table: str) -> list[tuple[str, str]]:
        """Return ``(casefolded_decoded_name, raw_sql_name)`` pairs."""
        info = self._con.execute(f"PRAGMA table_info({_quote_ident(table)});").fetchall()
        cols: list[tuple[str, str]] = []
        for row in info:
            raw = row[1]
            if raw in (_ROW_KEY, _ID_KEY):
                continue
            cols.append((_decode_legacy_col(raw).casefold(), raw))
        return cols

    def column_names(self, table: str) -> list[str]:
        """Return decoded lowercased user column names in creation order."""
        return [decoded for decoded, _ in self._raw_columns(table)]

    def _resolve_column(self, table: str, column: str) -> str:
        """Resolve a column name case-insensitively to its SQLite column name."""
        key = column.casefold()
        if key == _ID_KEY:
            return _ID_KEY
        mapping = dict(self._raw_columns(table))
        if key not in mapping:
            raise KeyError(f'Column {column} not found in table {table}.')
        return mapping[key]

    def count(self, table: str) -> int:
        """Return the number of rows in ``table``."""
        return int(
            self._con.execute(f"SELECT COUNT(*) FROM {_quote_ident(table)};").fetchone()[0]
        )

    def _ordered_rowids(self, table: str) -> list[int]:
        """Return internal rowids in insertion order."""
        rows = self._con.execute(
            f"SELECT rowid FROM {_quote_ident(table)} ORDER BY rowid;"
        ).fetchall()
        return [r[0] for r in rows]

    def add_column(
        self,
        table: str,
        column: str,
        data: _t.Sequence[object] | None=None,
    ) -> None:
        """Append a column to ``table`` and optionally populate it."""
        if column.casefold() in dict(self._raw_columns(table)):
            raise ValueError(f'Column "{column}" already exists.')
        nrows = self.count(table)
        if data is not None and len(data) != nrows and nrows != 0:
            raise ValueError('data must have the same length as the table.')
        col_name = column.lower()
        self._con.execute(
            f"ALTER TABLE {_quote_ident(table)} ADD COLUMN {_quote_ident(col_name)};"
        )
        self._con.commit()
        if data is not None:
            self.set_column(table, col_name, data)

    def add_rows(
        self,
        table: str,
        data: _t.Mapping[str, object],
        add_columns: bool=False,
    ) -> None:
        """Insert a single header/metadata mapping row into ``table``."""
        existing = dict(self._raw_columns(table))
        for k in data:
            if k.casefold() not in existing:
                if not add_columns:
                    raise KeyError(f'Column {k} does not exist in table {table}.')
                self.add_column(table, k)
                existing = dict(self._raw_columns(table))

        sql_cols = [_quote_ident(existing[k.casefold()]) for k in data]
        placeholders = ', '.join('?' for _ in data)
        vals = [_sanitize_sql_value(v) for v in data.values()]
        self._con.execute(
            f"INSERT INTO {_quote_ident(table)} ({', '.join(sql_cols)}) "
            f"VALUES ({placeholders});",
            vals,
        )
        self._con.commit()

    def set_column(
        self,
        table: str,
        column: str,
        data: _t.Sequence[object],
    ) -> None:
        """Overwrite every row value in ``column``."""
        raw_col = self._resolve_column(table, column)
        rowids = self._ordered_rowids(table)
        if len(data) != len(rowids):
            raise ValueError('data must have the same length as the table.')
        stmt = (
            f"UPDATE {_quote_ident(table)} SET {_quote_ident(raw_col)} = ? "
            f"WHERE rowid = ?;"
        )
        self._con.executemany(
            stmt,
            [(_sanitize_sql_value(v), rid) for v, rid in zip(data, rowids)],
        )
        self._con.commit()

    def set_item(
        self,
        table: str,
        column: str,
        row: int,
        value: object,
    ) -> None:
        """Update a single cell identified by column name and row index."""
        raw_col = self._resolve_column(table, column)
        rowids = self._ordered_rowids(table)
        idx = _fix_row_index(row, len(rowids))
        self._con.execute(
            f"UPDATE {_quote_ident(table)} SET {_quote_ident(raw_col)} = ? "
            f"WHERE rowid = ?;",
            (_sanitize_sql_value(value), rowids[idx]),
        )
        self._con.commit()

    def delete_row(self, table: str, index: int) -> None:
        """Delete a single row by zero-based index."""
        rowids = self._ordered_rowids(table)
        idx = _fix_row_index(int(index), len(rowids))
        self._con.execute(
            f"DELETE FROM {_quote_ident(table)} WHERE rowid = ?;",
            (rowids[idx],),
        )
        self._con.commit()

    def select(
        self,
        table: str,
        columns: _t.Sequence[str] | None=None,
        where: _t.Mapping[str, object] | None=None,
    ) -> list[tuple[_t.Any, ...]]:
        """Select columns from ``table`` matching exact equality conditions."""
        raw_cols = [raw for _, raw in self._raw_columns(table)]
        if columns is None:
            selected_raw = raw_cols
        else:
            selected_raw = [self._resolve_column(table, c) for c in columns]

        where_clauses: list[str] = []
        args: list[object] = []
        if where:
            for k, v in where.items():
                raw_k = self._resolve_column(table, k)
                sanitized = _sanitize_sql_value(v)
                if sanitized is None:
                    where_clauses.append(f'{_quote_ident(raw_k)} IS NULL')
                else:
                    where_clauses.append(f'{_quote_ident(raw_k)} = ?')
                    args.append(sanitized)

        inner_cols = [f'ROW_NUMBER() OVER (ORDER BY rowid) AS {_quote_ident(_ID_KEY)}']
        inner_cols.extend(_quote_ident(c) for c in raw_cols)
        subquery = f"SELECT {', '.join(inner_cols)} FROM {_quote_ident(table)}"
        outer_cols = ', '.join(_quote_ident(c) for c in selected_raw)
        query = f"SELECT {outer_cols} FROM ({subquery})"
        if where_clauses:
            query += f" WHERE {' AND '.join(where_clauses)}"
        query += f" ORDER BY {_quote_ident(_ID_KEY)};"
        return self._con.execute(query, args).fetchall()

    def copy(
        self,
        indexes: _t.Mapping[str, _t.Sequence[int] | _npt.NDArray] | None=None,
    ) -> _SQLiteDatabase:
        """Copy tables into a new in-memory database, optionally subsetting rows."""
        new_db = _SQLiteDatabase(':memory:')
        idx_map = indexes or {}
        for tbl in self.table_names:
            cols = self.column_names(tbl)
            new_db.add_table(tbl, columns=cols)
            tbl_idx = idx_map.get(tbl)
            if (tbl_idx is not None and len(tbl_idx) == 0) or not cols:
                continue
            rows = self.select(tbl, columns=cols)
            if tbl_idx is not None:
                norm = [_fix_row_index(int(i), len(rows)) for i in np.atleast_1d(tbl_idx)]
                rows = [rows[i] for i in norm]
            if rows:
                qcols = ', '.join(_quote_ident(c) for c in cols)
                placeholders = ', '.join('?' for _ in cols)
                new_db._con.executemany(
                    f"INSERT INTO {_quote_ident(tbl)} ({qcols}) VALUES ({placeholders});",
                    rows,
                )
                new_db._con.commit()
        return new_db

    def __getitem__(self, item: tuple[str, str]) -> _SQLiteColumn:
        """Return a column view for ``(table_name, column_name)``."""
        table, column = item
        self._resolve_column(table, column)
        return _SQLiteColumn(self, table, column)
