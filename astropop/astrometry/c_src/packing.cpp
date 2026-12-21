/** Direct ordered packing of SciPy ragged hit lists into one int32 array. */
#include "core_math.hpp"

namespace astrometry_core {

namespace {

bool read_target_index(PyObject* value, int32_t& target) {
    PyRef converted;
    if (!PyLong_Check(value)) {
        converted.reset(PyNumber_Long(value));
        if (!converted) return false;
        value = converted.get();
    }
    const long long id = PyLong_AsLongLong(value);
    if (PyErr_Occurred()) return false;
    if (id < INT32_MIN || id > INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "target hit index exceeds int32");
        return false;
    }
    target = static_cast<int32_t>(id);
    return true;
}

}  // namespace

PyObject* py_flatten_hit_pairs_c(PyObject*, PyObject* args) {
    PyObject* input = nullptr;
    long long offset = 0;
    if (!PyArg_ParseTuple(args, "O|L", &input, &offset)) return nullptr;
    PyRef rows(PySequence_Tuple(input));
    if (!rows) return nullptr;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(rows.get());
    if (offset < INT32_MIN || offset > INT32_MAX ||
        (n && n - 1 > INT32_MAX - offset)) {
        PyErr_SetString(PyExc_OverflowError, "source hit index exceeds int32");
        return nullptr;
    }
    // Pin normalized rows while holding the GIL: conversion can execute Python
    // code, and allocation/error exits must retain reference ownership.
    std::vector<PyRef> normalized;
    normalized.reserve(static_cast<size_t>(n));
    npy_intp total = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyRef row(PySequence_Tuple(PySequence_Fast_GET_ITEM(rows.get(), i)));
        if (!row) return nullptr;
        const Py_ssize_t count = PySequence_Fast_GET_SIZE(row.get());
        const npy_intp maximum = NPY_MAX_INTP / static_cast<npy_intp>(2 * sizeof(int32_t));
        if (count > maximum - total) {
            PyErr_SetString(PyExc_OverflowError, "hit array exceeds addressable size");
            return nullptr;
        }
        total += count;
        normalized.push_back(std::move(row));
    }
    npy_intp shape[2] = {total, 2};
    PyRef output(PyArray_SimpleNew(2, shape, NPY_INT32));
    if (!output) return nullptr;
    auto* data = static_cast<int32_t*>(PyArray_DATA(
        reinterpret_cast<PyArrayObject*>(output.get())));
    npy_intp cursor = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* row = normalized[static_cast<size_t>(i)].get();
        for (Py_ssize_t j = 0; j < PySequence_Fast_GET_SIZE(row); ++j) {
            PyObject* value = PySequence_Fast_GET_ITEM(row, j);
            if (!read_target_index(value, data[2 * cursor + 1])) return nullptr;
            data[2 * cursor] = static_cast<int32_t>(offset + i);
            ++cursor;
        }
    }
    return output.release();
}

}  // namespace astrometry_core
