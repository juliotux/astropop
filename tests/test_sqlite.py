# Licensed under a 3-clause BSD style license - see LICENSE.rst

import base64
import sqlite3

import numpy as np
import pytest
from astropy.table import Table

from astropop._sqlite import (_ID_KEY, _decode_legacy_col, _fix_row_index, _quote_ident, _sanitize_sql_value,
                              _SQLiteColumn, _SQLiteDatabase, _SQLiteTable)


class TestSQLiteHelpers:

    def test_quote_ident(self):
        assert _quote_ident('simple') == '"simple"'
        assert _quote_ident('space key') == '"space key"'
        assert _quote_ident('col"quote') == '"col""quote"'
        assert _quote_ident('a"; DROP TABLE x; --') == '"a""; DROP TABLE x; --"'

    def test_decode_legacy_col(self):
        assert _decode_legacy_col('object') == 'object'
        encoded = '__b32__' + base64.b32encode(b'date-obs').decode('ascii').rstrip('=')
        assert _decode_legacy_col(encoded) == 'date-obs'

    def test_sanitize_sql_value(self):
        assert _sanitize_sql_value(None) is None
        assert _sanitize_sql_value(b'raw') == b'raw'
        assert _sanitize_sql_value(True) is True
        assert _sanitize_sql_value(np.bool_(False)) is False
        assert type(_sanitize_sql_value(np.int64(7))) is int
        assert _sanitize_sql_value(np.int64(7)) == 7
        assert type(_sanitize_sql_value(np.float32(1.5))) is float
        assert _sanitize_sql_value(np.str_('M67')) == 'M67'
        with pytest.raises(TypeError, match='Unsupported SQLite value type'):
            _sanitize_sql_value([1, 2])

    def test_fix_row_index(self):
        assert _fix_row_index(0, 3) == 0
        assert _fix_row_index(-1, 3) == 2
        with pytest.raises(IndexError, match='Row index out of range'):
            _fix_row_index(-4, 3)
        with pytest.raises(IndexError, match='Row index out of range'):
            _fix_row_index(3, 3)


class TestSQLiteDatabase:

    def test_lifecycle_tables_and_close_idempotent(self, tmp_path):
        db_file = tmp_path / 'meta.db'
        db = _SQLiteDatabase(db_file)
        assert db.table_names == []

        db.add_table('t1')
        db.add_table('t2', columns=['col_a', 'space key', 'col"q'])
        assert db.table_names == ['t1', 't2']
        assert db.column_names('t1') == []
        assert db.column_names('t2') == ['col_a', 'space key', 'col"q']

        db.drop_table('t1')
        assert db.table_names == ['t2']

        # Idempotent close
        db.close()
        db.close()
        with pytest.raises(sqlite3.ProgrammingError, match='closed database'):
            _ = db.table_names

        # Persisted schema survives close/reopen
        reopened = _SQLiteDatabase(db_file)
        assert reopened.table_names == ['t2']
        assert reopened.column_names('t2') == ['col_a', 'space key', 'col"q']
        reopened.close()

    def test_columns_rows_crud_and_case_insensitive_queries(self):
        db = _SQLiteDatabase(':memory:')
        db.add_table('headers')
        db.add_column('headers', 'FILTER')
        db.add_rows('headers', {'FILE': 'a.fits', 'Filter': 'V', 'SPACE KEY': 1, 'EXPTIME': 10.0}, add_columns=True)
        db.add_rows('headers', {'file': 'b.fits', 'filter': None, 'space key': 2, 'exptime': 5.0})
        db.add_rows('headers', {'file': 'c.fits', 'filter': 'R', 'space key': 1, 'exptime': 15.0})

        assert db.column_names('headers') == ['filter', 'file', 'space key', 'exptime']
        assert db.count('headers') == 3

        # Duplicate / length / missing column errors
        with pytest.raises(ValueError, match='already exists'):
            db.add_column('headers', 'filter')
        with pytest.raises(ValueError, match='same length'):
            db.add_column('headers', 'bad', data=[1])
        with pytest.raises(KeyError, match='does not exist'):
            db.add_rows('headers', {'missing': 1}, add_columns=False)
        with pytest.raises(KeyError, match='not found'):
            db.select('headers', where={'nonexistent': 1})

        # Add populated column directly
        db.add_column('headers', 'FLAG', data=[0, 1, 0])
        assert db['headers', 'flag'].values == [0, 1, 0]

        # Set column and single item (including negative row index)
        db.set_column('headers', 'FLAG', [10, 20, 30])
        db.set_item('headers', 'FILTER', -2, 'B')
        assert db['headers', 'filter'][1] == 'B'
        with pytest.raises(ValueError, match='same length'):
            db.set_column('headers', 'FLAG', [1])

        # Select with all columns, explicit columns, _ID_KEY, and where=None
        all_rows = db.select('headers')
        assert len(all_rows) == 3
        v_rows = db.select('headers', columns=[_ID_KEY, 'file'], where={'FILTER': 'B'})
        assert v_rows == [(2, 'b.fits')]

        # Delete middle row and check contiguous _ID_KEY positions
        db.delete_row('headers', 1)
        assert db.select('headers', columns=[_ID_KEY, 'file']) == [(1, 'a.fits'), (2, 'c.fits')]
        # Delete with negative index
        db.delete_row('headers', -1)
        assert db.select('headers', columns=['file']) == [('a.fits', )]

        # Filter by IS NULL
        db.add_rows('headers', {'file': 'd.fits', 'filter': None, 'flag': 9})
        assert db.select('headers', columns=['file'], where={'filter': None}) == [('d.fits', )]
        db.close()

    def test_copy_empty_and_subset_ordering(self):
        db = _SQLiteDatabase(':memory:')
        db.add_table('empty_no_cols')
        db.add_table('empty_with_cols', columns=['a', 'b'])
        db.add_table('items', columns=['name'])
        for name in ('first', 'second', 'third'):
            db.add_rows('items', {'name': name})

        # Full copy preserves empty tables (with/without cols) and non-empty
        # rows
        full_copy = db.copy()
        assert full_copy.column_names('empty_no_cols') == []
        assert full_copy.column_names('empty_with_cols') == ['a', 'b']
        assert full_copy.count('empty_with_cols') == 0
        assert full_copy['items', 'name'].values == ['first', 'second', 'third']
        full_copy.close()

        # Indexed copy preserves reversed, negative, duplicate, and empty
        # subsetting
        sub_copy = db.copy(indexes={'items': [-1, 0, -1], 'empty_with_cols': []})
        assert sub_copy['items', 'name'].values == ['third', 'first', 'third']
        assert sub_copy.count('empty_with_cols') == 0
        sub_copy.close()
        db.close()

    def test_sqlite_table_and_column_views(self):
        db = _SQLiteDatabase(':memory:')
        db.add_table('headers', columns=['file', 'flag'])
        tbl = _SQLiteTable(db, 'headers')

        empty_astropy = tbl.as_table()
        assert isinstance(empty_astropy, Table)
        assert len(empty_astropy) == 0
        assert empty_astropy.colnames == ['file', 'flag']

        tbl.add_rows({'file': 'f1.fits', 'flag': 0})
        tbl.add_rows({'file': 'f2.fits', 'flag': 1})
        assert len(tbl) == 2
        assert tbl.index_of({'file': 'f2.fits'}) == 1

        col = tbl['FILE']
        assert isinstance(col, _SQLiteColumn)
        assert 'f1.fits' in col
        assert 'missing.fits' not in col

        # __setitem__ sets existing column, creates missing column, sets cell
        # tuple
        tbl.add_column('extra', data=[1, 2])
        assert tbl['extra'].values == [1, 2]
        tbl['new_col'] = [10, 20]
        tbl['FLAG', -1] = 99
        tbl['FLAG'] = [5, 6]
        astropy_tbl = tbl.as_table()
        assert list(astropy_tbl['flag']) == [5, 6]
        assert list(astropy_tbl['new_col']) == [10, 20]

        with pytest.raises(KeyError):
            tbl[('flag', True)] = 1
        with pytest.raises(KeyError):
            tbl[1.5] = 1

        tbl.delete_row(0)
        assert tbl['file'].values == ['f2.fits']
        db.close()
