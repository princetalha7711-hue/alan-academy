"""minispark: a small teaching version of PySpark 4.3 in one plain Python file. It is not Spark and shows no real speed.

`import minispark` registers itself as `pyspark`, so normal PySpark code runs: `from pyspark.sql import SparkSession`.
How it is built, top to bottom: errors, types, expressions (class E), functions, SQL parser, RDD engine, logical plan
(class Node), optimiser, physical plan (class P), DataFrame, reading and writing, session. README.md lists what differs from Spark.
"""
import bisect, contextlib, csv, datetime as dt, functools, glob, heapq, io, itertools, json, math, operator, os, random, re, shutil, struct, sys, traceback, types as pytypes, uuid
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, ROUND_DOWN, ROUND_CEILING, ROUND_FLOOR, InvalidOperation, getcontext
getcontext().prec = 80   # more digits than any Spark decimal (38), so results are exact before they are rounded

# ---------------------------------------------------------------- errors: same names and conditions as pyspark.errors
class PySparkException(Exception):
    def __init__(self, message=None, errorClass=None, messageParameters=None):
        super().__init__(message); self._cond = errorClass
        self._message = message
    def getCondition(self): return self._cond
    getErrorClass = getCondition
    def getMessage(self): return self._message
    def getSqlState(self):
        m = re.search(r"SQLSTATE: (\w+)", self._message or ""); return m and m[1]
class AnalysisException(PySparkException): pass
class ParseException(AnalysisException): pass
class IllegalArgumentException(PySparkException): pass
class NumberFormatException(IllegalArgumentException): pass
class ArithmeticException(PySparkException): pass
class ArrayIndexOutOfBoundsException(PySparkException): pass
class DateTimeException(PySparkException): pass
class PythonException(PySparkException): pass
class QueryExecutionException(PySparkException): pass
class SparkRuntimeException(PySparkException): pass
class SparkUpgradeException(PySparkException): pass
class SparkNoSuchElementException(PySparkException): pass
class PySparkValueError(PySparkException, ValueError): pass
class PySparkTypeError(PySparkException, TypeError): pass
class PySparkAttributeError(PySparkException, AttributeError): pass
class PySparkIndexError(PySparkException, IndexError): pass
class PySparkRuntimeError(PySparkException, RuntimeError): pass

def err(cls, cond, msg, state=None): return cls(f"[{cond}] {msg}" + (f" SQLSTATE: {state}" if state else ""), cond)
def todo(what, hint=""):
    return NotImplementedError(f"minispark, the small teaching version of Spark on this page, does not support {what}." + (f" {hint}" if hint else " Real Spark may support it."))
class _Missing(NotImplementedError, AttributeError): pass   # so that hasattr() still works
_Missing.__name__ = _Missing.__qualname__ = "NotImplementedError"
def no_attr(*a): return _Missing(*todo(*a).args)
def mismatch(sub, sql, msg): return err(AnalysisException, "DATATYPE_MISMATCH." + sub, f'Cannot resolve "{sql}" due to data type mismatch: {msg}', "42K09")
def not_type(arg, want, got): return err(PySparkTypeError, "NOT_EXPECTED_TYPE", f"Argument `{arg}` should be {want}, got {type(got).__name__}.")

# ---------------------------------------------------------------- types
class DataType:
    name = "data"
    def simpleString(self): return self.name
    def typeName(self): return {"int": "integer", "bigint": "long", "smallint": "short", "tinyint": "byte"}.get(self.name, self.name)
    def jsonValue(self): return self.typeName()
    def json(self): return json.dumps(self.jsonValue(), separators=(",", ":"), sort_keys=True)
    def __repr__(self): return type(self).__name__ + "()"
    def __eq__(self, o): return type(self) is type(o) and self.__dict__ == o.__dict__
    def __hash__(self): return hash(str(self))
class AtomicType(DataType): pass
class NumericType(AtomicType): pass
class IntegralType(NumericType): pass
class FractionalType(NumericType): pass
class NullType(DataType): name = "void"
class StringType(AtomicType): name = "string"
class BinaryType(AtomicType): name = "binary"
class BooleanType(AtomicType): name = "boolean"
class DateType(AtomicType): name = "date"
class TimestampType(AtomicType): name = "timestamp"
class ByteType(IntegralType): name, bits = "tinyint", 8
class ShortType(IntegralType): name, bits = "smallint", 16
class IntegerType(IntegralType): name, bits = "int", 32
class LongType(IntegralType): name, bits = "bigint", 64
class FloatType(FractionalType): name = "float"
class DoubleType(FractionalType): name = "double"
class IntervalType(DataType): name = "interval"   # internal: only a literal inside date + INTERVAL 1 DAY
class DecimalType(FractionalType):
    def __init__(self, precision=10, scale=0): self.precision, self.scale = precision, scale
    def simpleString(self): return f"decimal({self.precision},{self.scale})"
    jsonValue = simpleString
    def __repr__(self): return f"DecimalType({self.precision},{self.scale})"
class ArrayType(DataType):
    name = "array"
    def __init__(self, elementType, containsNull=True): self.elementType, self.containsNull = elementType, containsNull
    def simpleString(self): return f"array<{self.elementType.simpleString()}>"
    def jsonValue(self): return {"type": "array", "elementType": self.elementType.jsonValue(), "containsNull": self.containsNull}
    def __repr__(self): return f"ArrayType({self.elementType}, {self.containsNull})"
class MapType(DataType):
    name = "map"
    def __init__(self, keyType, valueType, valueContainsNull=True): self.keyType, self.valueType, self.valueContainsNull = keyType, valueType, valueContainsNull
    def simpleString(self): return f"map<{self.keyType.simpleString()},{self.valueType.simpleString()}>"
    def jsonValue(self): return {"type": "map", "keyType": self.keyType.jsonValue(), "valueType": self.valueType.jsonValue(), "valueContainsNull": self.valueContainsNull}
    def __repr__(self): return f"MapType({self.keyType}, {self.valueType}, {self.valueContainsNull})"
class StructField(DataType):
    def __init__(self, name, dataType, nullable=True, metadata=None): self.name, self.dataType, self.nullable, self.metadata = name, dataType, nullable, metadata or {}
    def simpleString(self): return f"{self.name}:{self.dataType.simpleString()}"
    def jsonValue(self): return {"name": self.name, "type": self.dataType.jsonValue(), "nullable": self.nullable, "metadata": self.metadata}
    def __repr__(self): return f"StructField('{self.name}', {self.dataType}, {self.nullable})"
class StructType(DataType):
    name = "struct"
    def __init__(self, fields=None): self.fields = list(fields or [])
    names = property(lambda s: [f.name for f in s.fields])
    def fieldNames(self): return self.names
    def add(self, field, data_type=None, nullable=True, metadata=None):
        self.fields.append(field if isinstance(field, StructField) else StructField(field, as_type(data_type), nullable, metadata)); return self
    def __iter__(self): return iter(self.fields)
    def __len__(self): return len(self.fields)
    def __getitem__(self, k):
        if isinstance(k, str): return next(f for f in self.fields if f.name == k) if k in self.names else self._no(k)
        return StructType(self.fields[k]) if isinstance(k, slice) else self.fields[k]
    def _no(self, k): raise KeyError(f"No StructField named {k}")
    def simpleString(self): return "struct<" + ",".join(f.simpleString() for f in self.fields) + ">"
    def jsonValue(self): return {"type": "struct", "fields": [f.jsonValue() for f in self.fields]}
    def __repr__(self): return "StructType([" + ", ".join(map(repr, self.fields)) + "])"
    def treeString(self): return "root\n" + "".join(_tree(f.name, f.dataType, f"(nullable = {str(f.nullable).lower()})", " |-- ") for f in self.fields)
    def printTreeString(self): print(self.treeString())

def _tree(name, t, note, pre):
    out, deep = f"{pre}{name}: {t.typeName()} {note}\n", pre.replace("-- ", "    ")[:-4] + "    |-- "
    kids = [("element", t.elementType, f"(containsNull = {str(t.containsNull).lower()})")] if isinstance(t, ArrayType) else \
        [("key", t.keyType, ""), ("value", t.valueType, f"(valueContainsNull = {str(t.valueContainsNull).lower()})")] if isinstance(t, MapType) else \
        [(f.name, f.dataType, f"(nullable = {str(f.nullable).lower()})") for f in t.fields] if isinstance(t, StructType) else []
    if isinstance(t, DecimalType): out = f"{pre}{name}: {t.simpleString()} {note}\n"
    return out.replace(" \n", "\n") + "".join(_tree(a, b, c, deep) for a, b, c in kids)

NUL, STR, BOOL, INT, LONG, FLOAT, DOUBLE, DATE, TS, BIN, INTERVAL = NullType(), StringType(), BooleanType(), IntegerType(), LongType(), FloatType(), DoubleType(), DateType(), TimestampType(), BinaryType(), IntervalType()
TYPES = {"string": STR, "str": STR, "boolean": BOOL, "bool": BOOL, "tinyint": ByteType(), "byte": ByteType(), "smallint": ShortType(), "short": ShortType(), "int": INT, "integer": INT,
         "bigint": LONG, "long": LONG, "float": FLOAT, "real": FLOAT, "double": DOUBLE, "date": DATE, "timestamp": TS, "binary": BIN, "void": NUL}
is_num = lambda t: isinstance(t, NumericType)
is_int = lambda t: isinstance(t, IntegralType)
is_dec = lambda t: isinstance(t, DecimalType)
is_flt = lambda t: isinstance(t, (FloatType, DoubleType))

def as_type(t):
    if isinstance(t, DataType): return t
    if isinstance(t, type) and issubclass(t, DataType): return t()
    if isinstance(t, str): return Parser(t).whole_type()
    raise not_type("dataType", "DataType or str", t)

class Row(tuple):
    """One row. Fields by name (row.x, row['x']) or by position (row[0]), like pyspark.sql.Row."""
    def __new__(cls, *args, **kwargs):
        if args and kwargs: raise err(PySparkValueError, "CANNOT_SET_TOGETHER", "args, kwargs should not be set together.")
        r = tuple.__new__(cls, kwargs.values() if kwargs else args)
        if kwargs: r.__fields__ = list(kwargs)
        return r
    def __call__(self, *args):
        if len(args) > len(self): raise err(PySparkValueError, "TOO_MANY_VALUES", f"Expected {len(self)} values for `fields`, got {len(args)}.")
        return mkrow(list(self), args)
    def asDict(self, recursive=False):
        if not hasattr(self, "__fields__"): raise err(PySparkTypeError, "CANNOT_CONVERT_TYPE", "Cannot convert Row into dict.")
        conv = lambda v: v.asDict(True) if isinstance(v, Row) else [conv(x) for x in v] if isinstance(v, list) else {k: conv(x) for k, x in v.items()} if isinstance(v, dict) else v
        return dict(zip(self.__fields__, map(conv, self) if recursive else self))
    def __contains__(self, x): return x in self.__fields__ if hasattr(self, "__fields__") else tuple.__contains__(self, x)
    def __getitem__(self, k):
        if isinstance(k, (int, slice)): return tuple.__getitem__(self, k)
        try: return tuple.__getitem__(self, self.__fields__.index(k))
        except (AttributeError, ValueError): raise PySparkValueError(k)
    def __getattr__(self, k):
        if k.startswith("__"): raise err(PySparkAttributeError, "ATTRIBUTE_NOT_SUPPORTED", f"Attribute `{k}` is not supported.")
        try: return tuple.__getitem__(self, self.__fields__.index(k))
        except (AttributeError, ValueError): raise err(PySparkAttributeError, "ATTRIBUTE_NOT_SUPPORTED", f"Attribute `{k}` is not supported.")
    def __reduce__(self): return (mkrow, (getattr(self, "__fields__", None), tuple(self)))
    def __repr__(self): return "Row(" + ", ".join(f"{k}={v!r}" for k, v in zip(self.__fields__, self)) + ")" if hasattr(self, "__fields__") else "<Row(" + ", ".join(map(repr, self)) + ")>"
def mkrow(names, vals):
    r = tuple.__new__(Row, vals)
    if names is not None: r.__fields__ = names
    return r

# ---------------------------------------------------------------- hashing and random numbers, as Spark does them
M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
signed = lambda x, bits: ((x + (1 << bits - 1)) & ((1 << bits) - 1)) - (1 << bits - 1)
def _mix(h, k):
    k = k * 0xCC9E2D51 & M32; k = (k << 15 | k >> 17) * 0x1B873593 & M32
    h ^= k; h = (h << 13 | h >> 19) & M32
    return h * 5 + 0xE6546B64 & M32
def _fin(h, n):
    h ^= n; h ^= h >> 16; h = h * 0x85EBCA6B & M32; h ^= h >> 13; h = h * 0xC2B2AE35 & M32
    return h ^ h >> 16
def murmur(v, t, h):
    """Spark's Murmur3 hash of one value; h is the seed or the hash of the columns before it."""
    if v is None: return h
    if isinstance(t, (IntegerType, ShortType, ByteType, BooleanType)): return _fin(_mix(h, int(v) & M32), 4)
    if isinstance(t, FloatType): return _fin(_mix(h, struct.unpack("<I", struct.pack("<f", v + 0.0))[0]), 4)
    if isinstance(t, DateType): return _fin(_mix(h, (v - EPOCH.date()).days & M32), 4)
    if isinstance(t, (StringType, BinaryType)):
        b = v.encode() if isinstance(v, str) else bytes(v); n = len(b) & ~3
        for (w,) in struct.iter_unpack("<I", b[:n]): h = _mix(h, w)
        for c in b[n:]: h = _mix(h, signed(c, 8) & M32)
        return _fin(h, len(b))
    if isinstance(t, StructType):
        for x, f in zip(v, t.fields): h = murmur(x, f.dataType, h)
        return h
    if isinstance(t, ArrayType):
        for x in v: h = murmur(x, t.elementType, h)
        return h
    if isinstance(t, LongType): n = v
    elif isinstance(t, DoubleType): n = struct.unpack("<Q", struct.pack("<d", v + 0.0 if v == v else math.nan))[0]
    elif isinstance(t, TimestampType): n = (v - EPOCH) // dt.timedelta(microseconds=1)
    elif is_dec(t):
        n = int(v.scaleb(t.scale))
        if t.precision > 18: return murmur(n.to_bytes((n if n >= 0 else ~n).bit_length() // 8 + 1, "big", signed=True), BIN, h)
    else: raise err(AnalysisException, "DATATYPE_MISMATCH.HASH_MAP_TYPE", 'Input to the function `hash` cannot contain elements of the "MAP" type.', "42K09")
    return _fin(_mix(_mix(h, n & M32), n >> 32 & M32), 8)

class XORShift:
    """Spark's random number generator, so rand(seed), sample(seed) and randomSplit(seed) give Spark's numbers."""
    def __init__(self, seed):
        b = struct.pack(">q", signed(seed, 64)); words = struct.unpack("<2I", b)
        std = lambda h: _fin(functools.reduce(_mix, words, h), 8)
        lo = std(0x3C074A61); self.s, self.g = std(lo) << 32 | lo, None
    def bits(self, n):
        s = self.s; s ^= s << 21 & M64; s ^= s >> 35; s ^= s << 4 & M64; self.s = s
        return s & (1 << n) - 1
    def double(self): return ((self.bits(26) << 27) + self.bits(27)) * 2.0 ** -53
    def below(self, n):
        r = signed(self.bits(31), 32)
        if n & n - 1 == 0: return n * r >> 31
        while r - r % n + n - 1 > 0x7FFFFFFF: r = self.bits(31)
        return r % n
    def gauss(self):
        if self.g is not None: g, self.g = self.g, None; return g
        while True:
            a, b = 2 * self.double() - 1, 2 * self.double() - 1; s = a * a + b * b
            if 0 < s < 1: m = math.sqrt(-2 * math.log(s) / s); self.g = b * m; return a * m

def _siphash13(b):   # CPython's hash of text when PYTHONHASHSEED=0, which Spark sets for its Python workers
    rot = lambda x, n: (x << n | x >> 64 - n) & M64
    v = [0x736F6D6570736575, 0x646F72616E646F6D, 0x6C7967656E657261, 0x7465646279746573]
    def rnd():
        v[0] = v[0] + v[1] & M64; v[2] = v[2] + v[3] & M64; v[1] = rot(v[1], 13) ^ v[0]; v[3] = rot(v[3], 16) ^ v[2]; v[0] = rot(v[0], 32)
        v[2] = v[2] + v[1] & M64; v[0] = v[0] + v[3] & M64; v[1] = rot(v[1], 17) ^ v[2]; v[3] = rot(v[3], 21) ^ v[0]; v[2] = rot(v[2], 32)
    n = len(b); b = b + b"\0" * (7 - n % 8) + bytes([n & 255])
    for (m,) in struct.iter_unpack("<Q", b): v[3] ^= m; rnd(); v[0] ^= m
    v[2] ^= 255; rnd(); rnd(); rnd()
    return signed(v[0] ^ v[1] ^ v[2] ^ v[3], 64)
def portable_hash(x):
    """pyspark's portable_hash with 64-bit results everywhere (the browser's Python has 32-bit hashes)."""
    P = (1 << 61) - 1
    if x is None: return 0
    if isinstance(x, tuple):
        h = 0x345678
        for i in x: h = (h ^ portable_hash(i)) * 1000003 & 0x7FFFFFFFFFFFFFFF
        return h ^ len(x)
    if isinstance(x, str):
        top = ord(max(x)) if x else 0
        return _siphash13(x.encode("latin-1" if top < 256 else "utf-16-le" if top < 65536 else "utf-32-le")) if x else 0
    if isinstance(x, bytes): return _siphash13(x) if x else 0
    if isinstance(x, (int, float)) and x == x and abs(x) != math.inf:
        a, b = x.as_integer_ratio(); h = abs(a) % P * pow(b, -1, P) % P * (-1 if a < 0 else 1)
        return -2 if h == -1 else h
    return hash(x)

# ---------------------------------------------------------------- values: text, casts, comparisons
EPOCH = dt.datetime(1970, 1, 1)
NAN = float("nan")
def f32(x):
    try: return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError: return math.copysign(math.inf, x)
def jfloat(x, single=False):
    """A double as Java prints it: 1.0E7, 1.0E-4, NaN."""
    if x != x: return "NaN"
    if math.isinf(x): return "Infinity" if x > 0 else "-Infinity"
    if x == 0: return "-0.0" if math.copysign(1, x) < 0 else "0.0"
    s = next(s for p in range(1, 10) for s in [f"{x:.{p}g}"] if f32(float(s)) == x) if single else repr(x)
    if 1e-3 <= abs(x) < 1e7: return s if "e" not in s and "." in s else f"{float(s):.1f}"
    sign, digits, exp = Decimal(s).normalize().as_tuple(); d = "".join(map(str, digits))
    return f"{'-' if sign else ''}{d[0]}.{d[1:] or '0'}E{exp + len(d) - 1}"
def ts_text(v):
    s = f"{v.year:04d}-{v.month:02d}-{v.day:02d} {v.hour:02d}:{v.minute:02d}:{v.second:02d}"
    return s + f".{v.microsecond:06d}".rstrip("0") if v.microsecond else s
def text(v, t, null="null"):
    """A value as Spark writes it, in CAST(x AS STRING) and in show()."""
    if v is None: return null
    if isinstance(t, StringType): return v
    if isinstance(t, BooleanType): return "true" if v else "false"
    if is_flt(t): return jfloat(v, isinstance(t, FloatType))
    if isinstance(t, TimestampType): return ts_text(v)
    if isinstance(t, DateType): return f"{v.year:04d}-{v.month:02d}-{v.day:02d}"
    if is_dec(t): return f"{v:f}"
    if isinstance(t, ArrayType): return "[" + ", ".join(text(x, t.elementType, null) for x in v) + "]"
    if isinstance(t, MapType): return "{" + ", ".join(f"{text(k, t.keyType, null)} -> {text(x, t.valueType, null)}" for k, x in v.items()) + "}"
    if isinstance(t, StructType): return "{" + ", ".join(text(x, f.dataType, null) for x, f in zip(v, t.fields)) + "}"
    if isinstance(t, BinaryType): return "[" + " ".join(f"{b:02X}" for b in v) + "]"
    return str(v)

def parse_date(s, stop=False):
    m = re.fullmatch(r"(\d{4,5})(?:-(\d\d?)(?:-(\d\d?)(?:[T ].*)?)?)?", s.strip())
    try: return dt.date(int(m[1]), int(m[2] or 1), int(m[3] or 1))
    except (TypeError, ValueError): return None
def parse_ts(s):
    m = re.fullmatch(r"(\d{4})(?:-(\d\d?)(?:-(\d\d?)(?:[T ](\d\d?):(\d\d?)(?::(\d\d?)(?:\.(\d{0,9}))?)?\s*(Z|UTC|[+-]\d\d:?\d\d)?)?)?)?", s.strip())
    try: v = dt.datetime(int(m[1]), int(m[2] or 1), int(m[3] or 1), int(m[4] or 0), int(m[5] or 0), int(m[6] or 0), int((m[7] or "0").ljust(6, "0")[:6]))
    except (TypeError, ValueError): return None
    if m[8] and m[8][0] in "+-":
        z = m[8].replace(":", ""); v -= dt.timedelta(hours=int(z[1:3]), minutes=int(z[3:])) * (1 if z[0] == "+" else -1)
    return v
def parse_float(s):
    s = s.strip().lower()
    if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?[df]?", s): return float(s.rstrip("df"))
    return {"nan": NAN, "inf": math.inf, "+inf": math.inf, "-inf": -math.inf, "infinity": math.inf, "+infinity": math.inf, "-infinity": -math.inf}.get(s)
def fit(v, t):   # a Decimal rounded to its type, None if it does not fit
    q = v.quantize(Decimal(1).scaleb(-t.scale), ROUND_HALF_UP) + 0   # + 0: no negative zero
    return q if abs(q) < Decimal(10) ** (t.precision - t.scale) else None

def _bad_input(v, a, b, cls=NumberFormatException):
    q = f"'{v}'" if isinstance(a, StringType) else text(v, a) + "D" * is_flt(a)
    return err(cls, "CAST_INVALID_INPUT", f'The value {q} of the type "{a.simpleString().upper()}" cannot be cast to "{b.simpleString().upper()}" because it is malformed. Correct the value as per the syntax, or change its target type. Use `try_cast` to tolerate malformed input and return NULL instead.', "22018")
def _cast_over(v, a, b):
    return err(ArithmeticException, "CAST_OVERFLOW", f'The value {text(v, a)}{"L" * isinstance(a, LongType)}{"D" * isinstance(a, DoubleType)}{"BD" * is_dec(a)} of the type "{a.simpleString().upper()}" cannot be cast to "{b.simpleString().upper()}" due to an overflow. Use `try_cast` to tolerate overflow and return NULL instead.', "22003")
def _range_error(v, t):
    return err(ArithmeticException, "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION", f'The {v:f} rounded half up from {v:f} cannot be represented as Decimal({t.precision}, {t.scale}). If necessary set "spark.sql.ansi.enabled" to "false" to bypass this error, and return NULL instead.', "22003")

def caster(a, b, sql=None):
    """A function that casts a non-null value from type a to type b, with the errors of ANSI mode."""
    if a == b: return lambda v: v
    no = lambda: mismatch("CAST_WITHOUT_SUGGESTION", sql or "CAST", f'cannot cast "{a.simpleString().upper()}" to "{b.simpleString().upper()}".')
    A = lambda *c: isinstance(a, c)
    if A(NullType): return lambda v: None
    if isinstance(b, StringType): return lambda v: v.decode("utf-8", "replace") if A(BinaryType) else text(v, a)
    if isinstance(b, ArrayType) and A(ArrayType):
        f = caster(a.elementType, b.elementType, sql); return lambda v: [None if x is None else f(x) for x in v]
    if isinstance(b, StructType) and A(StructType) and len(a.fields) == len(b.fields):
        fs = [caster(x.dataType, y.dataType, sql) for x, y in zip(a.fields, b.fields)]; names = b.names
        return lambda v: mkrow(names, [None if x is None else f(x) for f, x in zip(fs, v)])
    if isinstance(b, MapType) and A(MapType):
        f, g = caster(a.keyType, b.keyType, sql), caster(a.valueType, b.valueType, sql); return lambda v: {f(k): None if x is None else g(x) for k, x in v.items()}
    if is_int(b):
        lim = 1 << b.bits - 1
        def whole(n, v):
            if not -lim <= n < lim: raise _cast_over(v, a, b)
            return n
        if A(StringType):
            def f(v):
                s = v.strip()
                if not re.fullmatch(r"[+-]?\d+", s) or not -lim <= int(s) < lim: raise _bad_input(v, a, b)
                return int(s)
            return f
        if A(BooleanType): return int
        if is_num(a): return lambda v: whole(int(v), v) if v == v and abs(v) != math.inf else whole(lim, v)
        if A(TimestampType): return lambda v: whole((v - EPOCH) // dt.timedelta(seconds=1), v)
        if A(DateType): raise mismatch("CAST_WITH_FUNC_SUGGESTION", sql or "CAST", f'cannot cast "DATE" to "{b.simpleString().upper()}". To convert values from "DATE" to "{b.simpleString().upper()}", you can use the functions `UNIX_DATE` instead.')
    if is_flt(b):
        r = f32 if isinstance(b, FloatType) else float
        if A(StringType):
            def f(v):
                x = parse_float(v)
                if x is None: raise _bad_input(v, a, b)
                return r(x)
            return f
        if is_num(a) or A(BooleanType): return lambda v: r(v)
        if A(TimestampType): return lambda v: r((v - EPOCH).total_seconds())
    if is_dec(b) and (A(StringType, BooleanType) or is_num(a)):
        def f(v):
            try: d = Decimal(v.strip() if A(StringType) else repr(v) if is_flt(a) else int(v) if A(BooleanType) else v)
            except InvalidOperation: raise _bad_input(v, a, b)
            if not d.is_finite():
                if is_flt(a): return None   # NaN has no decimal
                raise _bad_input(v, a, b)
            q = fit(d, b)
            if q is None: raise _range_error(d, b)
            return q
        return f
    if isinstance(b, BooleanType):
        if is_num(a): return lambda v: v != 0
        if A(StringType):
            def f(v):
                s = v.strip().lower()
                if s in ("t", "true", "y", "yes", "1"): return True
                if s in ("f", "false", "n", "no", "0"): return False
                raise err(SparkRuntimeException, "CAST_INVALID_INPUT", str(_bad_input(v, a, b)).split("] ", 1)[1].split(" SQLSTATE")[0], "22018")
            return f
    if isinstance(b, (DateType, TimestampType)):
        day = isinstance(b, DateType)
        if A(StringType):
            def f(v):
                x = (parse_date if day else parse_ts)(v)
                if x is None: raise _bad_input(v, a, b, DateTimeException)
                return x
            return f
        if A(TimestampType): return lambda v: v.date()
        if A(DateType): return lambda v: dt.datetime(v.year, v.month, v.day)
        if not day and is_num(a): return lambda v: EPOCH + dt.timedelta(microseconds=int(v * 1000000))
        if day and is_num(a): raise mismatch("CAST_WITH_FUNC_SUGGESTION", sql or "CAST", f'cannot cast "{a.simpleString().upper()}" to "DATE". To convert values from "{a.simpleString().upper()}" to "DATE", you can use the functions `DATE_FROM_UNIX_DATE` instead.')
    if isinstance(b, BinaryType) and A(StringType): return str.encode
    raise no()

def lit_type(v):
    """The Spark type of a Python value in F.lit and in SQL text."""
    if v is None: return NUL
    if isinstance(v, bool): return BOOL
    if isinstance(v, int):
        if not -2**63 <= v < 2**63: raise todo("whole numbers larger than a bigint")
        return INT if -2**31 <= v < 2**31 else LONG
    if isinstance(v, float): return DOUBLE
    if isinstance(v, str): return STR
    if isinstance(v, Decimal):
        _, d, e = v.as_tuple(); return DecimalType(max(len(d), -e), max(-e, 0)) if e <= 0 else DecimalType(len(d) + e, 0)
    if isinstance(v, dt.datetime): return TS
    if isinstance(v, dt.date): return DATE
    if isinstance(v, (bytes, bytearray)): return BIN
    raise err(PySparkTypeError, "UNSUPPORTED_LITERAL", f"Literal for '{v}' of {type(v)} is not supported.")

def skey(t):
    """A function that turns a non-null value into something that Python orders as Spark does (NaN is the largest number)."""
    if is_flt(t): return lambda v: (1, 0.0) if v != v else (0, v)
    if isinstance(t, ArrayType): f = skey(t.elementType); return lambda v: [(0, 0) if x is None else (1, f(x)) for x in v]
    if isinstance(t, StructType): fs = [skey(f.dataType) for f in t.fields]; return lambda v: [(0, 0) if x is None else (1, f(x)) for f, x in zip(fs, v)]
    if isinstance(t, MapType): raise mismatch("INVALID_ORDERING_TYPE", "map", 'The operator does not support ordering on type "MAP".')
    return lambda v: v
def norm(t):   # a hashable form for grouping: NaN equals NaN, -0.0 equals 0.0
    if is_flt(t): return lambda v: v if v is None else NAN if v != v else v + 0.0
    if isinstance(t, (ArrayType, StructType)):
        fs = [norm(f.dataType) for f in t.fields] if isinstance(t, StructType) else itertools.repeat(norm(t.elementType))
        return lambda v: v if v is None else tuple(f(x) for f, x in zip(fs, v))
    if isinstance(t, MapType): raise err(AnalysisException, "GROUP_EXPRESSION_TYPE_IS_NOT_ORDERABLE", 'Grouping expression of the type "MAP" is not supported.', "42822")
    return None

# ---------------------------------------------------------------- expressions
_ids = itertools.count(1)
class Attr:
    """One column of one table in a plan. Two columns with the same name have different ids."""
    __slots__ = ("name", "dt", "null", "id", "qual")
    def __init__(self, name, dt, null=True, id=None, qual=None): self.name, self.dt, self.null, self.id, self.qual = name, dt, null, id or next(_ids), qual
    def copy(self, **kw): return Attr(**{**{k: getattr(self, k) for k in Attr.__slots__}, **kw})
    def __str__(self): return f"{self.name}#{self.id}{'L' * isinstance(self.dt, LongType)}"

class E:
    """An expression. op: lit col attr star alias cast fn agg win sort case udf gen. dt (type), null (can it be NULL) and fn
    (the Python function) are set by resolve()."""
    __slots__ = ("op", "kids", "val", "dt", "null", "fn", "strict")
    def __init__(self, op, kids=(), val=None, dt=None, null=True, fn=None, strict=True):
        self.op, self.kids, self.val, self.dt, self.null, self.fn, self.strict = op, list(kids), val, dt, null, fn, strict
    def copy(self, **kw): return E(**{**{k: getattr(self, k) for k in E.__slots__}, **kw})
    def map(self, f):   # f from the leaves up
        return f(self.copy(kids=[k.map(f) for k in self.kids]) if self.kids else self)
    def walk(self):
        yield self
        for k in self.kids: yield from k.walk()
    def has(self, *ops): return any(x.op in ops for x in self.walk())
    def refs(self): return {x.val.id for x in self.walk() if x.op == "attr"}
    def key(self): return (self.op, self.val.id if self.op == "attr" else repr(self.val), self.op == "lit" and str(self.dt), tuple(k.key() for k in self.kids))
A = lambda attr: E("attr", val=attr, dt=attr.dt, null=attr.null)
lit = lambda v, t=None: E("lit", val=v, dt=t or lit_type(v), null=v is None)
fn = lambda name, *kids: E("fn", kids, name)
ifix = {"=": "=", "<=>": "<=>", "<": "<", "<=": "<=", ">": ">", ">=": ">=", "+": "+", "-": "-", "*": "*", "/": "/", "%": "%", "div": "div", "and": "AND", "or": "OR", "&": "&", "|": "|", "^": "^"}

class Shown(str): """The name of an expression that minispark builds from others, such as nvl(a, b)."""
def shown(name, e): return E("alias", [e], Shown(name), e.dt, e.null)
def bound(x): return "UNBOUNDED" if x is None else "CURRENT ROW" if x == 0 else f"{x} FOLLOWING"
def nm(e, ids=False):
    """The text of an expression: as a column name (ids=False) or as in a plan, with column ids (ids=True)."""
    k = [nm(x, ids) for x in e.kids]; v = e.val; op = e.op
    if op == "lit":
        if v is None: return "null" if ids else "NULL"
        if isinstance(e.dt, IntervalType): return v[3]
        s = text(v, e.dt)
        return s if ids or not isinstance(e.dt, (DateType, TimestampType)) else f"{e.dt.name.upper()} '{s}'"
    if op == "attr": return str(v) if ids else v.name
    if op == "col": return v.replace("`", "")
    if op == "star": return "*"
    if op == "alias": return f"{k[0]} AS {v}" if not isinstance(v, Shown) else k[0] if ids else v
    if op == "cast":
        if ids: return f"cast({k[0]} as {v[0].simpleString()})"
        return k[0] if v[1] == "auto" else f"{'TRY_' * (v[1] == 'try')}CAST({k[0]} AS {v[0].simpleString().upper()})"
    if op == "sort": return f"{k[0]} {'ASC' if v[0] else 'DESC'} NULLS {'FIRST' if v[1] else 'LAST'}"
    if op == "case":
        s = "CASE" + "".join(f" WHEN {a} THEN {b}" for a, b in zip(k[::2], k[1::2])) + (f" ELSE {k[-1]}" if len(k) % 2 else "") + " END"
        return s if not v else f"(IF({k[0]}, {k[1]}, {k[2]}))" if not ids else f"if ({k[0]}) {k[1]} else {k[2]}"
    if op == "agg":
        name, distinct, filt = v; f = f" FILTER (WHERE {k.pop()})" if filt else ""
        if ids: return f"{name}({'distinct ' * distinct}{', '.join(k)}{', 0, 0, true' * (name == 'collect_list')}){f}"
        if name in FIRSTS: k = k[:1]
        return f"{name}({'DISTINCT ' * distinct}{', '.join(k)}){f}"
    if op == "win":
        np, no, (kind, lo, hi) = v; f, p, o = k[0], k[1:1 + np], k[1 + np:]
        if ids:
            b = lambda x, w: f"unbounded{w}$()" if x is None else "currentrow$()" if x == 0 else str(x)
            f = f.replace("(ORDER)", "(" + ", ".join(nm(x.kids[0], True) for x in e.kids[1 + np:]) + ")")
            return f"{f} windowspecdefinition({', '.join(p + o)}{', ' * bool(p or o)}specifiedwindowframe({'RowFrame' if kind == 'ROWS' else 'RangeFrame'}, {b(lo, 'preceding')}, {b(hi, 'following')}))"
        spec = " ".join(["PARTITION BY " + ", ".join(p)] * bool(p) + ["ORDER BY " + ", ".join(o)] * bool(o) + [f"{kind} BETWEEN {bound(lo)}{' PRECEDING' * (lo is None)} AND {bound(hi)}{' FOLLOWING' * (hi is None)}"])
        return f"{f} OVER ({spec})"
    if op in ("udf", "gen"): return f"{v[0] if op == 'udf' else v}({', '.join(k)})"
    if v in ifix and len(k) == 2: return f"({k[0]} {ifix[v]} {k[1]})"
    if v == "not": return f"NOT {k[0]}" if ids else f"(NOT {k[0]})"
    if v == "isnull" and not ids: return f"({k[0]} IS NULL)"
    if v == "isnotnull" and not ids: return f"({k[0]} IS NOT NULL)"
    if v == "in": return f"{k[0]} IN ({','.join(k[1:])})" if ids else f"({k[0]} IN ({', '.join(k[1:])}))"
    if v == "like" and len(k) == 2: return f"{k[0]} LIKE {k[1]}"
    if v == "[]": return f"{k[0]}[{k[1]}]"
    if v == ".": return f"{k[0]}.{e.kids[1].val}"
    if v == "~": return f"~{k[0]}"
    if v in ("+time", "-time"): return f"{k[0]} {v[0]} {k[1]}"
    if v == "between": return f"between({nm(e.kids[0].kids[0], ids)}, {nm(e.kids[0].kids[1], ids)}, {nm(e.kids[1].kids[1], ids)})"
    if v == "log1": return f"LOG(E(), {k[0]})"
    if v == "-" and len(k) == 1: return f"(- {k[0]})"
    if ids and v in ("rank", "dense_rank", "percent_rank"): return f"{v}(ORDER)"
    return f"{CAMEL.get(v, v) if ids else v.upper() if v in LOUD else v}({', '.join(k)})"
def out_name(e):
    if e.op == "alias": return e.val
    if e.op == "attr": return e.val.name
    if e.op == "cast" and e.kids[0].op == "attr" or e.op == "cast" and e.val[1] == "auto": return out_name(e.kids[0])
    return nm(e)

LOUD = set("rlike exp log10 log2 log1p expm1 ceil floor signum sqrt cbrt sin cos tan asin acos atan atan2 sinh cosh tanh degrees radians spark_partition_id hypot power percent_rank rank dense_rank regexp_like".split())   # Spark writes these in capitals
CAMEL = {"startswith": "StartsWith", "endswith": "EndsWith", "contains": "Contains"}
conjuncts = lambda e: conjuncts(e.kids[0]) + conjuncts(e.kids[1]) if e.op == "fn" and e.val == "and" else [e]
def all_of(es): return functools.reduce(lambda a, b: E("fn", [a, b], "and", BOOL, a.null or b.null, None, False), es)

def split_name(s):
    if not re.fullmatch(r"(`[^`]+`|[^.`]+)(\.(`[^`]+`|[^.`]+))*", s): raise err(AnalysisException, "INVALID_ATTRIBUTE_NAME_SYNTAX", f"Syntax error in the attribute name: {s}. Check that backticks appear in pairs, a quoted string is a complete name part and use a backtick only inside quoted name parts.", "42601")
    return [p.strip("`") for p in re.findall(r"`[^`]+`|[^.`]+", s)]
def no_column(name, attrs, cond="UNRESOLVED_COLUMN"):
    q = ".".join(f"`{p}`" for p in split_name(name)); import difflib
    if not attrs: return err(AnalysisException, cond + ".WITHOUT_SUGGESTION", f"A column, variable, or function parameter with name {q} cannot be resolved.", "42703")
    near = sorted(attrs, key=lambda a: -difflib.SequenceMatcher(None, a.name.lower(), name.lower()).ratio())
    return err(AnalysisException, cond + ".WITH_SUGGESTION", f"A column, variable, or function parameter with name {q} cannot be resolved. Did you mean one of the following? [{', '.join(f'`{a.name}`' for a in near[:5])}].", "42703")
def lookup(name, attrs):
    p = split_name(name); low = [x.lower() for x in p]
    hit = [a for a in attrs if len(p) > 1 and a.qual and a.qual.lower() == low[0] and a.name.lower() == low[1]]; rest = p[2:]
    if not hit: hit, rest = [a for a in attrs if a.name.lower() == low[0]], p[1:]
    if len({a.id for a in hit}) > 1 or len(hit) > 1:
        raise err(AnalysisException, "AMBIGUOUS_REFERENCE", f"Reference {'.'.join(f'`{x}`' for x in p)} is ambiguous, could be: [{', '.join('.'.join(f'`{x}`' for x in [a.qual, a.name] if x) for a in hit)}].", "42704")
    if not hit: raise no_column(name, attrs)
    e = A(hit[0].copy(name=p[-1 - len(rest)]))
    for r in rest: e = resolve_fn(fn(".", e, lit(r)))
    return e

def resolve(e, attrs, amb=()):
    """Find the columns, check the types and put in the casts that Spark adds. Errors come now, before any data is read."""
    if e.op == "col": return lookup(e.val, attrs)
    if e.op == "attr":
        if e.val.id in amb and e.strict: raise AnalysisException(f"Column {e.val} are ambiguous. It's probably because you joined several Datasets together, and some of these Datasets are the same. This column points to one of the Datasets but Spark is unable to figure out which one. Please alias the Datasets with different names before joining them, for example df.alias('a').join(df.alias('b'), ...), and name the columns 'a.id' and 'b.id'.", "_LEGACY_ERROR_TEMP_1182")
        for a in attrs:
            if a.id == e.val.id: return A(a.copy(name=e.val.name))
        if any(a.name == e.val.name for a in attrs):
            raise err(AnalysisException, "MISSING_ATTRIBUTES.RESOLVED_ATTRIBUTE_APPEAR_IN_OPERATION", f'Resolved attribute(s) "{e.val.name}" missing from {", ".join(a.name for a in attrs)}. Attribute(s) with the same name appear in the operation: "{e.val.name}". Please check if the right attribute(s) are used.', "XX000")
        raise err(AnalysisException, "MISSING_ATTRIBUTES.RESOLVED_ATTRIBUTE_MISSING_FROM_INPUT", f'Resolved attribute(s) "{e.val.name}" missing from {", ".join(a.name for a in attrs)}.', "XX000")
    if e.op == "lit": return e
    if e.op == "star": raise err(AnalysisException, "INVALID_USAGE_OF_STAR_OR_REGEX", "Invalid usage of '*' in expression.", "42000")
    if e.op == "win" and e.kids[0].op == "agg":   # sum(...) OVER: here the sum is a window function, and its argument may be an aggregate
        f = e.kids[0]; e = e.copy(kids=[resolve_agg(f.copy(kids=[resolve(k, attrs, amb) for k in f.kids]), True)] + [resolve(k, attrs, amb) for k in e.kids[1:]]); return resolve_win(e)
    kids = [resolve(k, attrs, amb) for k in e.kids]; e = e.copy(kids=kids); k = kids[0] if kids else None
    if e.op in ("alias", "sort"): return e.copy(dt=k.dt, null=k.null)
    if e.op == "cast": return cast(k, e.val[0], e.val[1])
    if e.op == "case": return resolve_case(e)
    if e.op == "agg": return resolve_agg(e)
    if e.op == "win": return resolve_win(e)
    if e.op == "udf": return e.copy(dt=e.val[2], null=True)
    if e.op == "gen": return e
    return resolve_fn(e)

def cast(e, t, mode="auto"):
    if e.dt == t and mode == "auto": return e
    r = E("cast", [e], (t, mode), t, e.null)
    if e.op == "lit" and e.val is None and mode == "auto": return lit(None, t)
    r.fn = caster(e.dt, t, nm(r.copy(val=(t, "user"))))
    if mode == "try":
        f = r.fn; r.null = True
        def g(v):
            try: return f(v)
            except (NumberFormatException, ArithmeticException, DateTimeException, SparkRuntimeException): return None
        r.fn = g
    a = e.dt   # when can a cast give NULL? the same rules as Spark
    if mode == "try" or isinstance(a, StringType) and not isinstance(t, (StringType, BinaryType)) or isinstance(a, FractionalType) and is_int(t) or is_dec(t) and a != t and not ((is_int(a) or is_dec(a)) and dec_of(a).precision - dec_of(a).scale + (dec_of(a).scale > t.scale) <= t.precision - t.scale): r.null = True
    return r

def widest(a, b):
    """The common type of two types in ANSI mode, or None."""
    if a == b or isinstance(b, NullType): return a
    if isinstance(a, NullType): return b
    if is_num(a) and is_num(b):
        if is_dec(a) or is_dec(b):
            if is_flt(a) or is_flt(b): return DOUBLE
            a, b = dec_of(a), dec_of(b); s = max(a.scale, b.scale); return DecimalType(min(38, max(a.precision - a.scale, b.precision - b.scale) + s), s)
        if FLOAT in (a, b) and DOUBLE not in (a, b): return DOUBLE   # ANSI: a whole number and a float give a double
        order = [TYPES[x] for x in ("tinyint", "smallint", "int", "bigint", "float", "double")]; return max(a, b, key=order.index)
    if isinstance(b, StringType): a, b = b, a
    if isinstance(a, StringType) and isinstance(b, AtomicType): return LONG if is_int(b) else DOUBLE if is_num(b) else b
    if {type(a), type(b)} == {DateType, TimestampType}: return TS
    if isinstance(a, ArrayType) and isinstance(b, ArrayType):
        t = widest(a.elementType, b.elementType); return t and ArrayType(t, a.containsNull or b.containsNull)
    if isinstance(a, MapType) and isinstance(b, MapType):
        t, u = widest(a.keyType, b.keyType), widest(a.valueType, b.valueType); return t and u and MapType(t, u, a.valueContainsNull or b.valueContainsNull)
    if isinstance(a, StructType) and isinstance(b, StructType) and [n.lower() for n in a.names] == [n.lower() for n in b.names]:
        ts = [widest(x.dataType, y.dataType) for x, y in zip(a, b)]
        return StructType([StructField(x.name, t, x.nullable or y.nullable) for x, y, t in zip(a, b, ts)]) if all(ts) else None
def dec_of(t): return t if is_dec(t) else DecimalType({8: 3, 16: 5, 32: 10, 64: 20}[t.bits], 0)
def same_type(es, sql, sub="DATA_DIFF_TYPES"):
    t = functools.reduce(lambda a, b: a and widest(a, b), [e.dt for e in es])
    if t is None:
        types = ", ".join(f'"{e.dt.simpleString().upper()}"' for e in es)
        raise mismatch("BINARY_OP_DIFF_TYPES" if sub != "DATA_DIFF_TYPES" else sub, sql, f"the left and right operands of the binary operator have incompatible types ({types})." if sub != "DATA_DIFF_TYPES" else f"Input to `{sql.split('(')[0].split(' ')[0].lower()}` should all be the same type, but it's [{types}].")
    return [cast(e, t) for e in es]

def compiled(e, idx, pid=0):
    """Turn a resolved expression into a Python function of one row. idx: column id -> position; pid: partition number."""
    op = e.op
    if op == "lit": v = e.val; return lambda r: v
    if op == "attr": return operator.itemgetter(idx[e.val.id])
    if op in ("alias", "sort"): return compiled(e.kids[0], idx, pid)
    k = [compiled(x, idx, pid) for x in e.kids]
    if op == "case":
        pairs, last = list(zip(k[::2], k[1::2])), k[-1] if len(k) % 2 else lambda r: None
        def f(r):
            for c, v in pairs:
                if c(r): return v(r)
            return last(r)
        return f
    if op == "udf":
        fun, conv = e.val[1], udf_result(e.dt)
        def f(r):
            args = [g(r) for g in k]
            with python_errors():
                v = fun(*args)
                try: return conv(v)
                except PySparkException as x: raise ValueError(f"the UDF returned {v!r}: {x}") from None
        return f
    g = e.fn
    if op == "fn" and e.val in ("and", "between"):
        a, b = k
        def f(r):
            x = a(r)
            if x is False: return False
            y = b(r)
            return False if y is False else None if x is None or y is None else True
        return f
    if op == "fn" and e.val == "or":
        a, b = k
        def f(r):
            x = a(r)
            if x: return True
            y = b(r)
            return True if y else None if x is None or y is None else False
        return f
    if op == "fn" and e.val == "coalesce":
        return lambda r: next((v for f in k for v in [f(r)] if v is not None), None)
    if op == "fn" and e.val == "nanvl":
        a, b = k
        def f(r): x = a(r); return b(r) if x is not None and x != x else x
        return f
    if op == "fn" and e.val in PER_PARTITION:
        g = PER_PARTITION[e.val](pid, *[x.val for x in e.kids]); return lambda r: g()
    if not e.strict: return lambda r: g(*[f(r) for f in k])
    if len(k) == 1:
        a = k[0]
        def f(r):
            x = a(r); return None if x is None else g(x)
        return f
    if len(k) == 2:
        a, b = k
        if op == "fn" and e.val in ("/", "%", "div", "pmod", "try_divide", "try_mod"):   # Spark looks at the divisor first
            def f(r):
                y = b(r)
                if y is None: return None
                x = a(r); return None if x is None else g(x, y)
            return f
        def f(r):
            x = a(r)
            if x is None: return None
            y = b(r); return None if y is None else g(x, y)
        return f
    def f(r):
        v = [h(r) for h in k]; return None if None in v else g(*v)
    if any(isinstance(x.dt, (ArrayType, StructType, MapType)) for x in e.kids):   # "in" would compare whole arrays
        def f(r):
            v = [h(r) for h in k]; return None if any(x is None for x in v) else g(*v)
    return f
def mk_row(exprs, attrs, pid=0):
    idx = {a.id: i for i, a in reversed(list(enumerate(attrs)))}; fs = [compiled(e, idx, pid) for e in exprs]
    if len(fs) == 1: f = fs[0]; return lambda r: (f(r),)
    if all(e.op == "attr" for e in exprs) and fs: return operator.itemgetter(*[idx[e.val.id] for e in exprs])
    return lambda r: tuple([f(r) for f in fs])

@contextlib.contextmanager
def python_errors():
    try: yield
    except (PySparkException, NotImplementedError): raise
    except Exception as x: raise PythonException("[PYTHON_EXCEPTION] An exception was thrown from the Python worker:\n" + "".join(traceback.format_exception(type(x), x, x.__traceback__.tb_next if x.__traceback__ else None)), "PYTHON_EXCEPTION") from None
def udf_result(t):
    """What Spark 4.3 (Arrow) makes of the value that a UDF returns."""
    def bad(v): raise TypeError(f"the UDF returned {v!r} ({type(v).__name__}), but its return type is {t.simpleString()}")
    if isinstance(t, StringType): return lambda v: v if v is None or isinstance(v, str) else str(v).lower() if isinstance(v, bool) else str(v)
    if is_num(t) or isinstance(t, BooleanType):
        f = caster(STR, t)
        def g(v):
            if v is None or isinstance(t, BooleanType) and isinstance(v, bool): return v
            if hasattr(v, "item"): v = v.item()
            if isinstance(v, bool): return bad(v)
            if isinstance(t, BooleanType) and isinstance(v, (int, float)): return v != 0
            if is_int(t) and isinstance(v, (int, float)):
                n = int(v); return n if abs(n) < 1 << t.bits - 1 else bad(v)
            if is_dec(t): return fit(v, t) if isinstance(v, (Decimal, int)) and fit(Decimal(v), t) is not None else bad(v)
            if isinstance(v, (int, float)) and is_flt(t): return caster(DOUBLE, t)(float(v))
            return f(v) if isinstance(v, str) else bad(v)
        return g
    if isinstance(t, TimestampType): return lambda v: v if v is None or isinstance(v, dt.datetime) else bad(v)
    if isinstance(t, DateType): return lambda v: v if v is None else v.date() if isinstance(v, dt.datetime) else v if isinstance(v, dt.date) else bad(v)
    if isinstance(t, ArrayType): f = udf_result(t.elementType); return lambda v: v if v is None else [f(x) for x in v] if isinstance(v, (list, tuple, set)) or hasattr(v, "tolist") else bad(v)
    if isinstance(t, MapType): f, h = udf_result(t.keyType), udf_result(t.valueType); return lambda v: v if v is None else {f(a): h(b) for a, b in v.items()} if isinstance(v, dict) else bad(v)
    if isinstance(t, StructType):
        fs = [udf_result(f.dataType) for f in t.fields]
        def g(v):
            if v is None: return None
            if isinstance(v, dict): v = [v.get(n) for n in t.names]
            if not isinstance(v, (tuple, list)) or len(v) != len(fs): return bad(v)
            return mkrow(t.names, [f(x) for f, x in zip(fs, v)])
        return g
    return lambda v: v if v is None or isinstance(v, (bytes, bytearray)) else bad(v)

# ---------------------------------------------------------------- the functions: F.name(...) and SQL name(...) share this table
FUNCS, SIGS = {}, {}
def F_(sig, args, ret, impl=None, null=None, strict=True, fac=False):
    """sig: Python signature, see params() for the marks $ # *. args: one letter per argument
    (s i l d b D T n=number a=any A=array M=map ==same type, * repeats the last). fac: impl(types, result type) makes the function."""
    name = sig[:sig.index("(")]; SIGS[name] = sig; FUNCS[name] = (args, ret, impl, null, strict, fac)
WANT = {"s": STR, "i": INT, "j": INT, "l": LONG, "d": DOUBLE, "b": BOOL, "D": DATE, "T": TS}
def coerce(k, c, sql, i):
    t = k.dt; w = WANT.get(c)
    bad = lambda want: mismatch("UNEXPECTED_INPUT_TYPE", sql, f'The {["first", "second", "third", "fourth", "fifth"][min(i, 4)]} parameter requires the "{want}" type, however "{nm(k)}" has the type "{t.simpleString().upper()}".')
    if c == "n" and isinstance(t, NullType): return cast(k, DOUBLE)
    if c in "a=" or isinstance(t, NullType) and not w and c not in "SCA": return k
    if c == "Q": return cast(k, ArrayType(STR, t.containsNull)) if isinstance(t, ArrayType) else throw(bad("ARRAY"))
    if c == "Z": return k if isinstance(t, (ArrayType, MapType, NullType)) else throw(bad('ARRAY" or "MAP'))
    if c == "C" and isinstance(t, ArrayType): return k
    if c in "SC": return k if isinstance(t, ArrayType) else cast(k, STR)
    if c == "n": return k if is_num(t) else cast(k, DOUBLE) if isinstance(t, StringType) else throw(bad("NUMERIC"))
    if c == "A" and isinstance(t, NullType): return lit(None, ArrayType(NUL))
    if c == "A": return k if isinstance(t, ArrayType) else throw(bad("ARRAY"))
    if c == "M": return k if isinstance(t, MapType) else throw(bad("MAP"))
    ok = isinstance(t, (NullType, StringType)) or t == w or c == "s" and isinstance(t, AtomicType) or c == "d" and is_num(t) or c == "l" and is_int(t) or c == "i" and is_num(t) or c == "j" and is_int(t) and t.bits <= 32 or c == "D" and t == TS or c == "T" and t == DATE
    return cast(k, w) if ok else throw(bad(w.simpleString().upper()))
def throw(x): raise x

def no_function(name):
    import difflib; near = difflib.get_close_matches(name, SIGS, 3)
    return todo(f"the function {name}()", f"Did you mean {' or '.join(near)}?" if near else "Check the spelling. Only the common functions are here.")
def resolve_fn(e):
    k, name = e.kids, e.val
    if name in OPS: return OPS[name](e, *k)
    if name not in FUNCS: raise no_function(name)
    args, ret, impl, null, strict, fac = FUNCS[name]; ps = params(name)
    need = sum(1 for p in ps if p[2] is REQUIRED)
    if len(k) < need or len(k) > len(ps) and args[-1:] != "*":
        n = str(need) if need == len(ps) else f"[{need}, {len(ps)}]"
        raise err(AnalysisException, "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", f"The `{name}` requires {n} parameters but the actual number is {len(k)}. Please, refer to 'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix.", "42605")
    k = k + [lit(p[2]) for p in ps[len(k):] if p[2] is not REQUIRED and p[2] is not HIDDEN and args[-1:] != "*"]
    sql = f"{name}({', '.join(map(nm, k))})"
    codes = args[:-1] + args[-2:-1] * len(k) if args[-1:] == "*" else args
    k = [coerce(x, c, sql, i) for i, (x, c) in enumerate(zip(k, codes))]
    if "C" in args and any(isinstance(x.dt, ArrayType) for x in k): k = same_type(k, sql)
    if "=" in args:
        at = [i for i in range(len(k)) if codes[i] == "="]
        for i, x in zip(at, same_type([k[i] for i in at], sql) if at else []): k[i] = x
    ts = [x.dt for x in k]; r = ret(ts) if callable(ret) else ret
    f = impl(ts, r) if fac else impl
    return e.copy(kids=k, dt=r, null=any(x.null for x in k) if null is None else null(k) if callable(null) else null, fn=f, strict=strict)
REQUIRED, HIDDEN = object(), object()
@functools.lru_cache(None)
def params(name):
    """[(parameter, mark, default)] from the signature text: $ takes a plain value, # takes a number or a column name, * takes many."""
    out = []
    for p in filter(None, re.split(r", (?![^(]*\))", SIGS[name][len(name) + 1:-1])):
        n, _, d = p.partition("="); out.append((n.strip("$*#"), p[0] if p[0] in "$#*" else "", eval(d, {"H": HIDDEN}) if d else HIDDEN if p[0] == "*" else REQUIRED))
    return out

# operators: they need the types before the function is known
def overflow(hint): return err(ArithmeticException, "ARITHMETIC_OVERFLOW", f"overflow. Use '{hint}' to tolerate overflow and return NULL instead. If necessary set \"spark.sql.ansi.enabled\" to \"false\" to bypass this error.", "22003")
def zero(name, hint): return err(ArithmeticException, name, f"{'Division' if name[0] == 'D' else 'Remainder'} by zero. Use `{hint}` to tolerate divisor being 0 and return NULL instead. If necessary set \"spark.sql.ansi.enabled\" to \"false\" to bypass this error.", "22012")
def dec_type(op, a, b):
    p1, s1, p2, s2 = a.precision, a.scale, b.precision, b.scale
    if op in "+-": s = max(s1, s2); p = max(p1 - s1, p2 - s2) + s + 1
    elif op == "*": p, s = p1 + p2 + 1, s1 + s2
    elif op == "/": s = max(6, s1 + p2 + 1); p = p1 - s1 + s2 + s
    else: s = max(s1, s2); p = min(p1 - s1, p2 - s2) + s
    if p > 38: whole = p - s; s = max(38 - whole, min(s, 6)); p = 38
    return DecimalType(p, s)
def java_mod(a, b): return math.fmod(a, b) if isinstance(a, float) else a - b * (abs(a) // abs(b)) * (1 if (a < 0) == (b < 0) else -1) if not isinstance(a, Decimal) else a % b
def arith(op):
    pmod = lambda a, b: (lambda r: java_mod(r + b, b) if r < 0 else r)(java_mod(a, b))
    py = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "%": java_mod, "pmod": pmod}[op]; op = "%" if op == "pmod" else op; hint = {"+": "try_add", "-": "try_subtract", "*": "try_multiply", "/": "try_divide", "%": "try_mod"}[op]
    def res(e, a, b=None):
        if b is None: return negate(e, a)
        sql = nm(e)
        for x, y in ((a, b), (b, a)):   # date + interval, date + n, date - n
            if isinstance(y.dt, IntervalType) and op in "+-" and (x is a or op == "+"):
                m, d, s = [v if op == "+" else -v for v in y.val[:3]]; x = cast(x, TS) if isinstance(x.dt, (StringType, NullType)) else x
                if not isinstance(x.dt, (DateType, TimestampType)): break
                x2 = cast(x, TS) if s and x.dt == DATE else x
                if d and not m and not s and x2.dt == DATE: n = E("fn", [y], "extractansiintervaldays", INT, False, lambda v: d); n = n if op == "+" else E("fn", [n], "-", INT, False, lambda v: v); return resolve_fn(fn("date_add", x2, lit(d))).copy(kids=[x2, n])
                return e.copy(val=op + "time", kids=[x2, y] if x is a else [y, x2], dt=x2.dt, null=x.null, fn=(lambda p, q: add_time(p, m, d, s)) if x is a else (lambda q, p: add_time(p, m, d, s)))
            if x.dt == DATE and is_int(y.dt) and op in "+-" and (x is a or op == "+"): return resolve_fn(fn("date_add" if op == "+" else "date_sub", x, y))
        if DATE in (a.dt, b.dt) or TS in (a.dt, b.dt):
            if op == "-" and {type(a.dt), type(b.dt)} <= {DateType, TimestampType, StringType}: raise todo("a column of intervals (date minus date)", "Use F.datediff(end, start) for days.")
        for i, x in enumerate((a, b)):
            if not (is_num(x.dt) or isinstance(x.dt, (StringType, NullType))): raise mismatch("BINARY_OP_DIFF_TYPES" if a.dt != b.dt else "BINARY_OP_WRONG_TYPE", sql, f'the left and right operands of the binary operator have incompatible types ("{a.dt.simpleString().upper()}" and "{b.dt.simpleString().upper()}").' if a.dt != b.dt else f'the binary operator requires the input type "NUMERIC", not "{x.dt.simpleString().upper()}".')
        s = [x for x in (a, b) if isinstance(x.dt, StringType)]
        if len(s) == 2: raise mismatch("BINARY_OP_WRONG_TYPE", sql, 'the binary operator requires the input type "NUMERIC", not "STRING".')
        if s:
            o = b if a in s else a; t = DOUBLE if op == "/" or not is_int(o.dt) else LONG
            a, b = [cast(x, t) if x in s or not is_num(x.dt) else x for x in (a, b)]
        if op == "/" and not is_dec(a.dt) and not is_dec(b.dt) or is_flt(a.dt) or is_flt(b.dt) :
            t = FLOAT if op != "/" and a.dt == b.dt == FLOAT else DOUBLE; a, b = cast(a, t), cast(b, t)
        elif is_dec(a.dt) or is_dec(b.dt):
            a, b = [cast(x, lit_dec(x)) if x.op == "lit" and is_int(x.dt) else cast(x, dec_of(x.dt)) if is_num(x.dt) else x for x in (a, b)]
            if NUL in (a.dt, b.dt): a, b = cast(a, b.dt if a.dt == NUL else a.dt), cast(b, a.dt if b.dt == NUL else b.dt)
            t = dec_type(op, a.dt, b.dt)
        else: t = widest(a.dt, b.dt); t = DOUBLE if t == NUL else t; a, b = cast(a, t), cast(b, t)
        if is_dec(t):
            def f(x, y):
                if op in "/%" and not y: raise zero("DIVIDE_BY_ZERO" if op == "/" else "REMAINDER_BY_ZERO", hint)
                v = py(x, y); q = fit(v, t)
                if q is None: raise _range_error(v, t)
                return q
        elif is_int(t):
            lim = 1 << t.bits - 1
            def f(x, y):
                if op == "%" and not y: raise zero("REMAINDER_BY_ZERO", hint)
                v = py(x, y)
                if -lim <= v < lim: return v
                if t.bits < 32: raise err(ArithmeticException, "BINARY_ARITHMETIC_OVERFLOW", f"{x}{'S' if t.bits == 16 else ''} {op} {y} caused overflow. Use '{hint}' to ignore overflow problem and return NULL.", "22003")
                raise overflow(hint)
        else:
            r = f32 if t == FLOAT else (lambda v: v)
            def f(x, y):
                if op in "/%" and y == 0: raise zero("DIVIDE_BY_ZERO" if op == "/" else "REMAINDER_BY_ZERO", hint)
                try: return r(py(x, y))
                except OverflowError: return math.copysign(math.inf, x)
                except ValueError: return NAN
        return e.copy(kids=[a, b], dt=t, null=a.null or b.null or op in "/%", fn=f)
    return res
def lit_dec(x): return DecimalType(max(1, len(str(abs(x.val)))), 0)
def add_time(v, months, days, secs):
    if months:
        n = v.year * 12 + v.month - 1 + months; y, m = divmod(n, 12); v = v.replace(year=y, month=m + 1, day=min(v.day, month_days(y, m + 1)))
    return v + dt.timedelta(days=days) + (dt.timedelta(seconds=secs) if secs else dt.timedelta())
def month_days(y, m): return (dt.date(y + m // 12, m % 12 + 1, 1) - dt.timedelta(days=1)).day
def int_div(e, a, b):
    a, b = [cast(x, LONG) if isinstance(x.dt, StringType) else x for x in (a, b)]
    if not is_num(a.dt) or not is_num(b.dt) or is_flt(a.dt) or is_flt(b.dt): raise mismatch("BINARY_OP_WRONG_TYPE", nm(e), f'the binary operator requires the input type ("DECIMAL" or "BIGINT"), not "{a.dt.simpleString().upper()}".')
    if not (is_dec(a.dt) or is_dec(b.dt)): a, b = cast(a, LONG), cast(b, LONG)
    def f(x, y):
        if not y: raise zero("DIVIDE_BY_ZERO", "try_divide")
        v = int(abs(x) // abs(y)) * (1 if (x < 0) == (y < 0) else -1)
        if v >= 1 << 63: raise overflow("try_divide")
        return v
    return e.copy(kids=[a, b], dt=LONG, null=True, fn=f)
def compare(op):
    py = {"=": operator.eq, "<=>": operator.eq, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}[op]
    def res(e, a, b):
        for x, y, down in ((a, b, op in (">", "<=")), (b, a, op in ("<", ">="))):   # Spark compares id > 1.5 as id > 1
            if op in ("<", "<=", ">", ">=") and is_int(x.dt) and y.op == "lit" and is_dec(y.dt) and y.val is not None and abs(y.val) < 2**63: y = lit(math.floor(y.val) if down else math.ceil(y.val), LONG); a, b = (x, y) if x is a else (y, x); break
            if is_dec(x.dt) and y.op == "lit" and is_int(y.dt): y = cast(y, lit_dec(y)); a, b = (x, y) if x is a else (y, x); break
        a, b = same_type([a, b], nm(e), "BINARY"); t = a.dt; e = e.copy(kids=[a, b])
        if isinstance(t, MapType): raise mismatch("INVALID_ORDERING_TYPE", nm(e), f'The `{op}` does not support ordering on type "{t.simpleString().upper()}".')
        f = py
        if is_flt(t) or isinstance(t, (ArrayType, StructType)): g = skey(t); f = lambda x, y: py(g(x), g(y))
        if op == "<=>": h = f; return e.copy(kids=[a, b], dt=BOOL, null=False, strict=False, fn=lambda x, y: x is y if x is None or y is None else h(x, y))
        return e.copy(kids=[a, b], dt=BOOL, null=a.null or b.null, fn=f)
    return res
def logic(e, *k):
    k = [cast(x, BOOL) if x.dt == NUL else x for x in k]
    for x in k:
        if x.dt != BOOL:
            if e.val == "not": raise mismatch("UNEXPECTED_INPUT_TYPE", nm(e), f'The first parameter requires the "BOOLEAN" type, however "{nm(x)}" has the type "{x.dt.simpleString().upper()}".')
            if len({str(y.dt.simpleString()) for y in k}) > 1 and BOOL in (k[0].dt, k[1].dt): raise mismatch("BINARY_OP_DIFF_TYPES", nm(e), f'the left and right operands of the binary operator have incompatible types ("{k[0].dt.simpleString().upper()}" and "{k[1].dt.simpleString().upper()}").')
            raise mismatch("BINARY_OP_WRONG_TYPE", nm(e), f'the binary operator requires the input type "BOOLEAN", not "{x.dt.simpleString().upper()}".')
    return e.copy(kids=k, dt=BOOL, null=any(x.null for x in k), fn=operator.not_)
def is_in(e, *k):
    k = same_type(k, nm(e)); g = skey(k[0].dt); known = [g(x.val) for x in k[1:] if x.op == "lit" and x.val is not None] if all(x.op == "lit" for x in k[1:]) else None; hole = any(x.op == "lit" and x.val is None for x in k)
    def f(v, *rest):
        if v is None: return None
        if known is not None: return True if g(v) in known else None if hole else False
        return True if any(x is not None and g(x) == g(v) for x in rest) else None if None in rest else False
    return e.copy(kids=k, dt=BOOL, null=any(x.null for x in k), fn=f, strict=False)
def item_null(a, i, n):   # can a[i] be NULL? Spark knows it only for array(...) with a plain number
    return a.kids[n].null if a.op == "fn" and a.val == "array" and i.op == "lit" and i.val is not None and 0 <= n < len(a.kids) else True
def get_item(e, a, i):
    if isinstance(a.dt, MapType): i = cast(i, a.dt.keyType); return e.copy(kids=[a, i], dt=a.dt.valueType, null=True, fn=lambda m, x: m.get(x))
    if isinstance(a.dt, StructType) and i.op == "lit": return get_field(e.copy(val="."), a, i)
    if not isinstance(a.dt, ArrayType): raise err(AnalysisException, "INVALID_EXTRACT_BASE_FIELD_TYPE", f'Can\'t extract a value from "{nm(a)}". Need a complex type [STRUCT, ARRAY, MAP] but got "{a.dt.simpleString().upper()}".', "42000")
    def f(x, n):
        if 0 <= n < len(x): return x[n]
        raise err(ArrayIndexOutOfBoundsException, "INVALID_ARRAY_INDEX", f"The index {n} is out of bounds. The array has {len(x)} elements. Use the SQL function `get()` to tolerate accessing element at invalid index and return NULL instead.", "22003")
    return e.copy(kids=[a, cast(i, INT) if isinstance(i.dt, StringType) else i], dt=a.dt.elementType, null=item_null(a, i, i.val if i.op == "lit" and is_int(i.dt) else -1), fn=f)
def get_field(e, a, n):
    t = a.dt; name = n.val
    if isinstance(t, MapType): return get_item(e.copy(val="[]"), a, n)
    if isinstance(t, ArrayType) and isinstance(t.elementType, StructType): raise todo("a field of an array of structs", "Use explode first.")
    if not isinstance(t, StructType): raise err(AnalysisException, "INVALID_EXTRACT_BASE_FIELD_TYPE", f'Can\'t extract a value from "{nm(a)}". Need a complex type [STRUCT, ARRAY, MAP] but got "{t.simpleString().upper()}".', "42000")
    at = [i for i, f in enumerate(t.fields) if f.name.lower() == str(name).lower()]
    if not at: raise err(AnalysisException, "FIELD_NOT_FOUND", f"No such struct field `{name}` in {', '.join(f'`{x}`' for x in t.names)}.", "42704")
    i = at[0]; return e.copy(kids=[a, lit(t.fields[i].name)], dt=t.fields[i].dataType, null=a.null or t.fields[i].nullable, fn=lambda v, _: v[i])
def between(e, a, lo, hi):   # kept as one step for its name; the plan shows both halves
    k = [resolve_fn(fn(">=", a, lo)), resolve_fn(fn("<=", a, hi))]; return e.copy(kids=k, dt=BOOL, null=k[0].null or k[1].null)
def negate(e, a):
    a = cast(a, DOUBLE) if isinstance(a.dt, (StringType, NullType)) else a
    if not is_num(a.dt): raise mismatch("UNEXPECTED_INPUT_TYPE", nm(e), f'The first parameter requires the ("NUMERIC" or "INTERVAL") type, however "{nm(a)}" has the type "{a.dt.simpleString().upper()}".')
    lim = is_int(a.dt) and -(1 << a.dt.bits - 1)
    return e.copy(kids=[a], dt=a.dt, null=a.null, fn=lambda v: throw(overflow("try_subtract")) if lim and v == lim else -v)
def bits(op):
    py = {"&": operator.and_, "|": operator.or_, "^": operator.xor}[op]
    def res(e, a, b):
        a, b = same_type([a, b], nm(e), "BINARY")
        if not is_int(a.dt): raise mismatch("BINARY_OP_WRONG_TYPE", nm(e), f'the binary operator requires the input type "INTEGRAL", not "{a.dt.simpleString().upper()}".')
        return e.copy(kids=[a, b], dt=a.dt, null=a.null or b.null, fn=py)
    return res
def not_equal(e, a, b): return logic(fn("not", None), OPS["="](fn("=", a, b), a, b))
def test_null(e, a): return e.copy(dt=BOOL, null=False, strict=False, fn=(lambda v: v is None) if e.val == "isnull" else (lambda v: v is not None))
def rewrite(f): return lambda e, *k: f(*k)
def renamed(f): return lambda e, *k: shown(nm(e), f(*k))
def R(name, *k): return resolve_fn(fn(name, *k))
def if_(c, a, b): return resolve_case(E("case", [c, a, b], "if"))
def resolve_case(e):
    kids = [cast(e.kids[0], BOOL) if e.val == "if" and e.kids[0].dt == NUL else e.kids[0]] + e.kids[1:]
    for c in kids[:len(kids) // 2 * 2:2]:
        if c.dt != BOOL: raise mismatch("UNEXPECTED_INPUT_TYPE", nm(e), f'The first parameter requires the "BOOLEAN" type, however "{nm(c)}" has the type "{c.dt.simpleString().upper()}".')
    vals = same_type(kids[1::2] + kids[-1:] * (len(kids) % 2), nm(e)); n = len(kids) // 2; kids = list(kids); kids[1::2] = vals[:n]
    if len(vals) > n: kids[-1] = vals[-1]
    return e.copy(kids=kids, dt=vals[0].dt, null=len(vals) == n or any(v.null for v in vals))
OPS = {**{o: arith(o) for o in "+-*/%"}, **{o: compare(o) for o in ("=", "<=>", "<", "<=", ">", ">=")}, **{o: bits(o) for o in "&|^"}, "div": int_div, "and": logic, "or": logic, "not": logic, "!=": not_equal,
       "in": is_in, "between": between, "[]": get_item, ".": get_field, "negative": negate, "isnull": test_null, "isnotnull": test_null, "||": rewrite(lambda a, b: R("concat", a, b))}

# -------- text
def F1(names, args, ret, impl, **kw):   # several one-column functions at once
    for n in names.split(): F_(f"{n}(col)", args, ret, impl, **kw)
F1("upper ucase", "s", STR, str.upper); F1("lower lcase", "s", STR, str.lower); F1("length char_length character_length", "s", INT, len); F1("reverse", "a", lambda t: t[0], lambda v: v[::-1])
F1("ascii", "s", INT, lambda s: ord(s[0]) if s else 0)
def initcap(s): return " ".join(w[:1].upper() + w[1:].lower() for w in s.split(" "))
F1("initcap", "s", STR, initcap)
for _n, _f in (("trim", str.strip), ("ltrim", str.lstrip), ("rtrim", str.rstrip)): F_(f"{_n}(col, trim=H)", "ss", STR, (lambda f: lambda s, c=" ": f(s, c))(_f))
def substring(s, pos, n):
    if n <= 0: return ""
    a = pos - 1 if pos > 0 else len(s) + pos if pos < 0 else 0
    return s[max(a, 0):max(a + n, 0)]
F_("substring(str, #pos, #len=2147483647)", "sii", STR, substring); F_("substr(str, pos, len=2147483647)", "sii", STR, substring)
F_("left(str, len)", "si", STR, lambda s, n: s[:max(n, 0)]); F_("right(str, len)", "si", STR, lambda s, n: s[-n:] if n > 0 else "")
F_("concat(*cols)", "C*", lambda ts: ts[0] if ts and isinstance(ts[0], ArrayType) else STR, lambda ts, r: (lambda *v: "".join(v)) if r == STR else (lambda *v: sum(v, [])), fac=True)
F_("concat_ws($sep, *cols)", "sS*", STR, lambda s, *v: None if s is None else s.join(x for y in v if y is not None for x in (y if isinstance(y, list) else [y]) if x is not None), strict=False, null=lambda k: k[0].null)
def pad(s, n, p, left):
    if n <= len(s): return s[:max(n, 0)]
    f = (p * n)[:n - len(s)] if p else ""; return f + s if left else s + f
F_("lpad(col, $len, $pad=' ')", "sis", STR, lambda s, n, p: pad(s, n, p, True)); F_("rpad(col, $len, $pad=' ')", "sis", STR, lambda s, n, p: pad(s, n, p, False))
F_("repeat(col, #n)", "si", STR, lambda s, n: s * n); F_("replace(src, search, replace='')", "sss", STR, lambda s, a, b: s.replace(a, b) if a else s)
F_("translate(srcCol, $matching, $replace)", "sss", STR, lambda s, a, b: s.translate({ord(c): b[i] if i < len(b) else None for i, c in reversed(list(enumerate(a)))}))
F_("instr(str, $substr)", "ss", INT, lambda s, x: s.find(x) + 1); F_("locate($substr, str, $pos=1)", "ssi", INT, lambda x, s, p: s.find(x, p - 1) + 1 if p > 0 else 0)
F_("startswith(str, prefix)", "ss", BOOL, str.startswith); F_("endswith(str, suffix)", "ss", BOOL, str.endswith); F_("contains(left, right)", "ss", BOOL, lambda s, x: x in s)
@functools.lru_cache(256)
def regex(p, flags=0):
    if re.search(r"\\p\{|\\P\{|\[\[:|&&|[*+?}]\+", p): raise todo(f"the regular expression {p!r}", r"Java classes such as \p{L} are missing here; write [A-Za-z] or \w.")
    try: return re.compile(p, re.A | flags)
    except re.error as x: raise err(SparkRuntimeException, "INVALID_PARAMETER_VALUE.PATTERN", f"The value of parameter(s) `regexp` is invalid: expects a regular expression, but got '{p}' ({x}).", "22023")
def java_repl(r):
    if re.search(r"\$\{|\\", r): raise todo(f"the replacement text {r!r}", "Use $1, $2 for groups.")
    return lambda m: re.sub(r"\$(\d)", lambda g: m[int(g[1])] or "", r)
F_("regexp_replace(string, $pattern, $replacement, $position=1)", "sssi", STR, lambda s, p, r, at: s[:at - 1] + regex(p).sub(java_repl(r), s[at - 1:]))
def regexp_extract(s, p, i=1):
    m = regex(p).search(s)
    if i > regex(p).groups or i < 0: raise err(SparkRuntimeException, "INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX", f"The value of parameter(s) `idx` in `regexp_extract` is invalid: Expects group index between 0 and {regex(p).groups}, but got {i}.", "22023")
    return (m[i] or "") if m else ""
F_("regexp_extract(str, $pattern, $idx=1)", "ssi", STR, regexp_extract)
F_("regexp_extract_all(str, $regexp, $idx=1)", "ssi", ArrayType(STR), lambda s, p, i: [m[i] or "" for m in regex(p).finditer(s)])
for _n in ("rlike", "regexp", "regexp_like"): F_(f"{_n}(str, regexp)", "ss", BOOL, lambda s, p: bool(regex(p).search(s)))
@functools.lru_cache(256)
def like(p, esc, flags=0):
    out, i = "", 0
    while i < len(p):
        c = p[i]
        if c == esc:
            i += 1
            if i >= len(p) or p[i] not in ("_", "%", esc): raise err(AnalysisException, "INVALID_FORMAT.ESC_IN_THE_MIDDLE" if i < len(p) else "INVALID_FORMAT.ESC_AT_THE_END", f"The format is invalid: '{p}'. The escape character is not allowed there.", "42601")
            out += re.escape(p[i])
        else: out += ".*" if c == "%" else "." if c == "_" else re.escape(c)
        i += 1
    return re.compile(out, re.S | flags)
F_("like(str, pattern, escapeChar=H)", "sss", BOOL, lambda s, p, e="\\": bool(like(p, e).fullmatch(s))); F_("ilike(str, pattern, escapeChar=H)", "sss", BOOL, lambda s, p, e="\\": bool(like(p, e, re.I).fullmatch(s)))
def split(s, p, n):
    if not p:
        if n > 0: raise todo("split() with an empty pattern and a limit")
        return list(s) or [""]
    out, at = [], 0
    for m in regex(p).finditer(s):
        if m.end() == 0: continue
        if n > 0 and len(out) == n - 1: break
        out.append(s[at:m.start()]); at = m.end()
    return out + [s[at:]]
F_("split(str, $pattern, $limit=-1)", "ssi", ArrayType(STR, False), split)
F_("split_part(src, delimiter, partNum)", "ssi", STR, lambda s, d, n: throw(err(ArrayIndexOutOfBoundsException, "INVALID_INDEX_OF_ZERO", "The index 0 is invalid. An index shall be either < 0 or > 0 (the first element has index 1).", "22003")) if n == 0 else (lambda p: p[n - 1 if n > 0 else n] if -len(p) <= n <= len(p) else "")(s.split(d) if d else [s]), null=True)
def format_number(v, d):
    if isinstance(v, float) and v != v: return "NaN"
    return f"{Decimal(repr(v) if isinstance(v, float) else v).quantize(Decimal(1).scaleb(-d), ROUND_HALF_EVEN):,f}" if d >= 0 else None
F_("format_number(col, $d)", "ni", STR, format_number, null=True)
def format_string(f, *v):
    if re.search(r"%[^%\w.+\-, 0#]|%\d+\$", f): raise todo(f"the format {f!r}")
    parts = re.split(r"(%[-+0 #,]*\d*(?:\.\d+)?[a-zA-Z%])", f); out, it = "", iter(v)
    for p in parts:
        if not p.startswith("%") or len(p) < 2: out += p; continue
        if p[-1] in "%n": out += "%" if p[-1] == "%" else "\n"; continue
        x = next(it, REQUIRED)
        if x is REQUIRED: raise err(IllegalArgumentException, None, f"Format specifier '{p}'")
        if p[-1] == "s": x = text(x, lit_type(x)) if not isinstance(x, (list, dict, tuple)) else throw(todo("arrays in format_string"))
        if x is None:
            m = re.fullmatch(r"%(-?)[+0 #,]*(\d*)(?:\.(\d+))?[a-zA-Z]", p); x = "null"[:int(m[3])] if m[3] else "null"; out += x.ljust(int(m[2] or 0)) if m[1] else x.rjust(int(m[2] or 0)); continue
        if p[-1] == "f" and isinstance(x, float): x = Decimal(repr(x)).quantize(Decimal(1).scaleb(-int((re.search(r"\.(\d+)", p) or [0, 6])[1])), ROUND_HALF_UP)
        if p[-1] in "dxX" and not isinstance(x, int) or p[-1] == "f" and isinstance(x, int): raise err(IllegalArgumentException, None, f"{p[-1]} != {type(x).__name__}")
        out += "{:{}}".format(x, "<" * ("-" in p) + "+" * ("+" in p) + p[1:].replace("-", "").replace("+", "")) if "," in p else p % x
    return out
F_("format_string($format, *cols)", "sa*", STR, lambda f, *v: None if f is None else format_string(f, *v), strict=False, null=lambda k: k[0].null); FUNCS["printf"], SIGS["printf"] = FUNCS["format_string"], "printf($format, *cols)"
def _hash(name): import hashlib; return lambda b: getattr(hashlib, name)(b.encode() if isinstance(b, str) else b).hexdigest()
F1("md5", "s", STR, _hash("md5")); F1("sha1 sha", "s", STR, _hash("sha1"))
F_("sha2(col, $numBits)", "si", STR, lambda s, n: _hash({0: "sha256", 224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}[n])(s) if n in (0, 224, 256, 384, 512) else None, null=True)
def levenshtein(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1): old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]
F_("levenshtein(left, right)", "ss", INT, levenshtein)

# -------- numbers
F1("abs", "n", lambda t: t[0], lambda ts, r: lambda v: throw(overflow("try_abs")) if is_int(r) and v == -(1 << r.bits - 1) else abs(v), fac=True)
def rounding(mode):
    def ret(ts):
        t = ts[0]; return t
    def impl(ts, r):
        def f(v, d):
            if isinstance(v, float):
                if v != v or math.isinf(v): return v
                x = float(Decimal(repr(v)).quantize(Decimal(1).scaleb(-d), mode) + 0); return f32(x) if r == FLOAT else x
            if d >= 0: return v
            x = int(Decimal(v).quantize(Decimal(1).scaleb(-d), mode))
            if abs(x) >= 1 << r.bits - 1: raise overflow("try_add")
            return x
        return f
    return ret, impl
F_("round(col, $scale=0)", "ni", *rounding(ROUND_HALF_UP), fac=True); F_("bround(col, $scale=0)", "ni", *rounding(ROUND_HALF_EVEN), fac=True)
def round_dec(e, a, d=None):
    d = d or lit(0); mode = ROUND_HALF_UP if e.val == "round" else ROUND_HALF_EVEN
    if not is_dec(a.dt):
        r = resolve_std(fn(e.val, a, d)); r.null = True; return r
    if d.op != "lit": raise todo("a column as the scale of round()")
    s = min(a.dt.scale, d.val); t = DecimalType(a.dt.precision - a.dt.scale + max(s, 0) + 1, max(s, 0)); q = Decimal(1).scaleb(-d.val)
    return e.copy(kids=[a, d], dt=t, null=True, fn=lambda v, _: v.quantize(q, mode).quantize(Decimal(1).scaleb(-t.scale)) if d.val < a.dt.scale else v)
def resolve_std(e): o = OPS.pop(e.val); r = resolve_fn(e); OPS[e.val] = o; return r
OPS["round"] = OPS["bround"] = round_dec
def whole(name, mode):
    def res(e, a, scale=None):
        if scale is not None: raise todo(f"{name}() with a scale", "Use F.round(col, scale).")
        if isinstance(a.dt, (StringType, NullType)): a = cast(a, DOUBLE)
        if not is_num(a.dt): raise mismatch("UNEXPECTED_INPUT_TYPE", nm(e), f'The first parameter requires the ("DOUBLE" or "DECIMAL" or "BIGINT") type, however "{nm(a)}" has the type "{a.dt.simpleString().upper()}".')
        t = DecimalType(a.dt.precision - a.dt.scale + (1 if a.dt.scale else 0), 0) if is_dec(a.dt) else LONG; v_type = a.dt
        if is_int(a.dt): a = cast(a, LONG)
        def f(v):
            if isinstance(v, int): return v
            if v != v: return 0
            if isinstance(v, float) and not -2.0 ** 63 <= v < 2.0 ** 63: raise err(ArithmeticException, "ARITHMETIC_OVERFLOW", 'overflow. If necessary set "spark.sql.ansi.enabled" to "false" to bypass this error.', "22003")
            n = Decimal(v).to_integral_value(mode); return n if is_dec(t) else int(n)
        return e.copy(kids=[a], dt=t, null=a.null or is_dec(t) or isinstance(v_type, FractionalType), fn=f, val=name)
    return res
OPS["ceil"] = whole("ceil", ROUND_CEILING); OPS["ceiling"] = whole("ceiling", ROUND_CEILING); OPS["floor"] = whole("floor", ROUND_FLOOR); SIGS["ceil"] = "ceil(col, $scale=H)"; SIGS["ceiling"] = "ceiling(col, $scale=H)"; SIGS["floor"] = "floor(col, $scale=H)"
def real(f):
    def g(*v):
        try: return f(*v)
        except OverflowError: return math.inf
        except (ValueError, ZeroDivisionError): return NAN
    return g
F1("sqrt", "d", DOUBLE, real(math.sqrt), null=True); F1("exp", "d", DOUBLE, real(math.exp), null=True); F1("cbrt", "d", DOUBLE, lambda v: (lambda c, n: float(n) if n ** 3 == v else c)(math.cbrt(v), round(math.cbrt(v)) if abs(v) < 1e300 else 0), null=True)
for _n in "sin cos tan asin acos atan sinh cosh tanh radians degrees expm1".split(): F1(_n, "d", DOUBLE, real(getattr(math, _n)), null=True)
F_("atan2(#col1, #col2)", "dd", DOUBLE, math.atan2); F_("hypot(#col1, #col2)", "dd", DOUBLE, math.hypot)
def logs(f): return lambda v: None if v <= 0 else NAN if v != v else f(v)
F1("ln", "d", DOUBLE, logs(math.log), null=True); F1("log10", "d", DOUBLE, logs(math.log10), null=True); F1("log2", "d", DOUBLE, logs(lambda v: math.log(v) / math.log(2)), null=True); F1("log1p", "d", DOUBLE, lambda v: None if v <= -1 else math.log1p(v), null=True)
F_("LOG(base, col)", "dd", DOUBLE, lambda b, v: None if v <= 0 or b <= 0 else math.log(v) / math.log(b), null=True)
F1("log1", "d", DOUBLE, logs(math.log), null=True); OPS["log"] = lambda e, a, b=None: R("ln", a) if b is None else R("LOG", a, b); SIGS["log"] = "log(#arg1, arg2=H)"
def power(a, b):
    try: return math.pow(a, b)
    except OverflowError: return math.copysign(math.inf, a) if a < 0 and b % 2 == 1 else math.inf
    except ValueError: return math.inf if a == 0 else NAN
for _n in ("pow", "power"): F_(f"{_n}(#col1, #col2)", "dd", DOUBLE, power)
F1("signum sign", "d", DOUBLE, lambda v: v if v != v else math.copysign(1.0, v) if v else v, null=True); F1("isnan", "a", BOOL, lambda v: v is not None and v != v, strict=False, null=False)
F_("nanvl(col1, col2)", "dd", DOUBLE)   # compiled() runs it
OPS["pmod"] = arith("pmod"); SIGS["pmod"] = "pmod(#dividend, #divisor)"
F_("mod(dividend, divisor)", "nn", None); OPS["mod"] = renamed(lambda a, b: R("%", a, b))
F1("bin", "l", STR, lambda v: f"{v & M64 if v < 0 else v:b}"); F1("hex", "l", STR, lambda v: f"{v & M64:X}")
def extreme(best): return lambda ts, r: (lambda key: lambda *v: best((x for x in v if x is not None), key=key, default=None))(skey(r))
F_("greatest(*cols)", "=*", lambda t: t[0], extreme(max), fac=True, strict=False, null=lambda k: all(x.null for x in k)); F_("least(*cols)", "=*", lambda t: t[0], extreme(min), fac=True, strict=False, null=lambda k: all(x.null for x in k))
def trying(op):
    def res(e, a, b):
        x = resolve_fn(fn(op, a, b)); f = x.fn
        def g(*v):
            try: return f(*v)
            except ArithmeticException: return None
        return x.copy(val=e.val, fn=g, null=True)
    return res
for _n, _o in (("try_add", "+"), ("try_subtract", "-"), ("try_multiply", "*"), ("try_divide", "/"), ("try_mod", "%")): OPS[_n] = trying(_o); SIGS[_n] = f"{_n}(left, right)"
def hashing(ts, r): return lambda *v: signed(functools.reduce(lambda h, p: murmur(p[0], p[1], h), zip(v, ts), 42), 32)
F_("hash(*cols)", "a*", INT, hashing, fac=True, strict=False, null=False)
_c = lambda f: lambda *a: (lambda g: lambda: f(g))(XORShift(a[1] + a[0]))
PER_PARTITION = {"rand": _c(XORShift.double), "randn": _c(XORShift.gauss), "spark_partition_id": lambda pid: lambda: pid, "monotonically_increasing_id": lambda pid: (lambda c: lambda: next(c))(itertools.count(pid << 33))}
F_("rand($seed)", "l", DOUBLE, null=False); F_("randn($seed)", "l", DOUBLE, null=False); F_("spark_partition_id()", "", INT, null=False); F_("monotonically_increasing_id()", "", LONG, null=False)

# -------- NULL and conditions
F_("coalesce(*cols)", "=*", lambda t: t[0], None, null=lambda k: all(x.null for x in k))
OPS["nullif"] = renamed(lambda a, b: if_(R("=", a, b), lit(None, a.dt), a)); SIGS["nullif"] = "nullif(col1, col2)"
for _n in ("ifnull", "nvl"): OPS[_n] = renamed(lambda a, b: R("coalesce", a, b)); SIGS[_n] = f"{_n}(col1, col2)"
OPS["nvl2"] = renamed(lambda a, b, c: if_(resolve_fn(fn("isnotnull", a)), b, c)); SIGS["nvl2"] = "nvl2(col1, col2, col3)"
SIGS["isnull"] = "isnull(col)"; SIGS["isnotnull"] = "isnotnull(col)"; SIGS["negative"] = "negative(col)"; SIGS["equal_null"] = "equal_null(col1, col2)"; OPS["equal_null"] = renamed(lambda a, b: R("<=>", a, b))
OPS["if"] = rewrite(if_); OPS["extract"] = lambda e, x, u: shown(f"extract({u.val} FROM {nm(x)})", R({"dow": "dayofweek", "week": "weekofyear", "doy": "dayofyear"}.get(u.val, u.val), x)); SIGS["extract"] = "extract(source, $field)"

# -------- dates and times
MONTHS, DAYS = "January February March April May June July August September October November December".split(), "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
@functools.lru_cache(256)
def pattern(p):   # Java date pattern -> [(letter, count) or text]
    out = []
    for m in re.finditer(r"'((?:[^']|'')*)'|(([A-Za-z])\3*)|[^A-Za-z']+", p):
        l = m[2]
        if l:
            if l[0] not in "yMdHhmsSaEDuQqL" or l in ("EEEEE", "MMMMM") or l[0] in "qLuQ" and len(l) > 2 or len(l) > 9: raise todo(f"the date pattern {p!r} (letter {l[0]!r})", "Use letters such as yyyy MM dd HH mm ss.") if l[0] not in "YwWuec" else err(SparkUpgradeException, "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION", f"You may get a different result due to the upgrading to Spark >= 3.0: the letter {l[0]!r} in the pattern {p!r} is not supported; use yyyy for the year.", "42K0B")
            out.append((l[0], len(l)))
        else: out.append("'" if m[0] == "''" else m[0] if m[1] is None else m[1].replace("''", "'"))
    return out
def date_format(v, p):
    if not isinstance(v, dt.datetime): v = dt.datetime(v.year, v.month, v.day)
    part = {"y": lambda n: f"{v.year % 100:02d}" if n == 2 else str(v.year).zfill(n), "M": lambda n: MONTHS[v.month - 1][:3 if n == 3 else None] if n > 2 else str(v.month).zfill(n), "L": lambda n: str(v.month).zfill(n), "d": lambda n: str(v.day).zfill(n), "H": lambda n: str(v.hour).zfill(n), "h": lambda n: str(v.hour % 12 or 12).zfill(n),
            "m": lambda n: str(v.minute).zfill(n), "s": lambda n: str(v.second).zfill(n), "S": lambda n: f"{v.microsecond:06d}000"[:n], "a": lambda n: "AM" if v.hour < 12 else "PM", "E": lambda n: DAYS[v.weekday()][:3 if n < 4 else None], "D": lambda n: str(v.timetuple().tm_yday).zfill(n), "Q": lambda n: str((v.month + 2) // 3).zfill(n), "q": lambda n: str((v.month + 2) // 3).zfill(n)}
    return "".join(x if isinstance(x, str) else part[x[0]](x[1]) if x[0] in part else throw(todo(f"the date letter {x[0]!r}")) for x in pattern(p))
@functools.lru_cache(256)
def date_regex(p):
    out, names = "", []
    for x in pattern(p):
        if isinstance(x, str): out += re.escape(x); continue
        l, n = x; names.append(l + ("3" if l == "M" and n == 3 else "4" if l == "M" and n > 3 else "2" if l == "y" and n == 2 else ""))
        if l not in "yMdHhmsSaE": raise todo(f"reading a date with the letter {l!r}")
        out += "(" + ("|".join(m[:3 if n == 3 else None] for m in MONTHS) if l == "M" and n > 2 else "|".join(d[:3 if n < 4 else None] for d in DAYS) if l == "E" else "AM|PM|am|pm" if l == "a" else r"\d{1,2}" if n == 1 and l != "y" else r"\d{4,6}" if l == "y" and n in (1, 4) else rf"\d{{{n}}}") + ")"
    return re.compile(out), names
def read_time(s, p):
    rx, names = date_regex(p); m = rx.fullmatch(s); bad = err(DateTimeException, "CANNOT_PARSE_TIMESTAMP", f"Text '{s}' could not be parsed with the pattern '{p}'. Use `try_to_timestamp` to tolerate invalid input string and return NULL instead.", "22007")
    if not m: raise bad
    g = dict(zip(names, m.groups())); mon = int(g["M"]) if "M" in g else [x[:3] for x in MONTHS].index(g["M3"]) + 1 if "M3" in g else MONTHS.index(g["M4"]) + 1 if "M4" in g else 1
    h = int(g.get("H", 0)) if "h" not in g else int(g["h"]) % 12 + 12 * (g.get("a", "AM").upper() == "PM")
    try: v = dt.datetime(int(g["y"]) if "y" in g else 2000 + int(g["y2"]) if "y2" in g else 1970, mon, int(g.get("d", 1)), h, int(g.get("m", 0)), int(g.get("s", 0)), int(g.get("S", "0").ljust(6, "0")[:6]))
    except ValueError: raise bad from None
    if "E" in g and DAYS[v.weekday()][:3] != g["E"][:3]: raise bad
    return v
def attempt(f):
    def g(*v):
        try: return f(*v)
        except DateTimeException: return None
    return g
def to_time(name, t):
    def res(e, a, f=None):
        if name.startswith("try_") and f is None: c = cast(a, t, "try"); return e.copy(kids=[a], dt=t, null=True, fn=c.fn)
        if t == DATE and is_num(a.dt): a = cast(a, STR)
        if f is None or a.dt in (DATE, TS): c = cast(a, t); return e.copy(dt=t, null=c.null, fn=c.fn or (lambda v: v), kids=[a]) if f is None else e.copy(dt=t, null=a.null or f.null, kids=[a, f], fn=lambda v, _: c.fn(v) if c.fn else v)
        if a.dt not in (STR, NUL): raise mismatch("UNEXPECTED_INPUT_TYPE", nm(e), f'The first parameter requires the ("STRING" or "DATE" or "TIMESTAMP") type, however "{nm(a)}" has the type "{a.dt.simpleString().upper()}".')
        g = (lambda v, p: read_time(v, p).date()) if t == DATE else read_time
        return e.copy(kids=[cast(a, STR), f], dt=t, null=name.startswith("try_") or a.null or f.null, fn=attempt(g) if name.startswith("try_") else g)
    OPS[name] = res; SIGS[name] = f"{name}(col, $format=H)"
for _n, _t in (("to_date", DATE), ("to_timestamp", TS), ("try_to_timestamp", TS), ("try_to_date", DATE)): to_time(_n, _t)
NOW = lambda: dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
F_("current_date()", "", DATE, null=False); F_("current_timestamp()", "", TS, null=False); OPS["now"] = OPS["current_timestamp"] = lambda e: e.copy(dt=TS, null=False, fn=NOW, strict=False); SIGS["now"] = "now()"; OPS["current_date"] = OPS["curdate"] = lambda e: e.copy(val="current_date", dt=DATE, null=False, fn=lambda: NOW().date(), strict=False)
F_("date_format(date, $format)", "Ts", STR, date_format)
F1("year", "D", INT, lambda v: v.year); F1("month", "D", INT, lambda v: v.month); F1("day dayofmonth", "D", INT, lambda v: v.day); F1("quarter", "D", INT, lambda v: (v.month + 2) // 3); F1("dayofweek", "D", INT, lambda v: v.isoweekday() % 7 + 1); F1("weekday", "D", INT, lambda v: v.weekday())
F1("dayofyear", "D", INT, lambda v: v.timetuple().tm_yday); F1("weekofyear", "D", INT, lambda v: v.isocalendar()[1]); F1("hour", "T", INT, lambda v: v.hour); F1("minute", "T", INT, lambda v: v.minute); F1("second", "T", INT, lambda v: v.second)
F1("last_day", "D", DATE, lambda v: v.replace(day=month_days(v.year, v.month))); F1("dayname", "D", STR, lambda v: DAYS[v.weekday()][:3]); F1("monthname", "D", STR, lambda v: MONTHS[v.month - 1][:3])
F_("date_add(start, #days)", "Dj", DATE, lambda v, n: v + dt.timedelta(days=n)); OPS["dateadd"] = rewrite(lambda a, b: R("date_add", a, b)); SIGS["dateadd"] = "dateadd(start, #days)"
F_("date_sub(start, #days)", "Dj", DATE, lambda v, n: v - dt.timedelta(days=n)); F_("datediff(end, start)", "DD", INT, lambda a, b: (a - b).days); F_("date_diff(end, start)", "DD", INT, lambda a, b: (a - b).days)
F_("add_months(start, #months)", "Di", DATE, lambda v, n: add_time(v, n, 0, 0))
def months_between(a, b, off=True):
    m = (a.year - b.year) * 12 + a.month - b.month; la, lb = month_days(a.year, a.month), month_days(b.year, b.month)
    if a.day == b.day or a.day == la and b.day == lb: return float(m)
    sec = lambda v: v.hour * 3600 + v.minute * 60 + v.second
    x = m + ((a.day - b.day) * 86400 + sec(a) - sec(b)) / (31 * 86400); return float(Decimal(repr(x)).quantize(Decimal("1e-8"), ROUND_HALF_UP)) if off else x
F_("months_between(date1, date2, $roundOff=True)", "TTb", DOUBLE, months_between)
def date_trunc(u, v):
    u = u.lower(); day = v.replace(hour=0, minute=0, second=0, microsecond=0)
    if u in ("year", "yyyy", "yy"): return day.replace(month=1, day=1)
    if u == "quarter": return day.replace(month=(v.month - 1) // 3 * 3 + 1, day=1)
    if u in ("month", "mon", "mm"): return day.replace(day=1)
    if u == "week": return day - dt.timedelta(days=v.weekday())
    return {"day": day, "dd": day, "hour": v.replace(minute=0, second=0, microsecond=0), "minute": v.replace(second=0, microsecond=0), "second": v.replace(microsecond=0), "millisecond": v.replace(microsecond=v.microsecond // 1000 * 1000), "microsecond": v}.get(u)
F_("date_trunc($format, timestamp)", "sT", TS, date_trunc, null=True)
F_("trunc(date, $format)", "Ds", DATE, lambda v, u: (lambda x: x and x.date())(date_trunc(u, dt.datetime(v.year, v.month, v.day))) if u.lower() in ("year", "yyyy", "yy", "quarter", "month", "mon", "mm", "week") else None, null=True)
F_("next_day(date, $dayOfWeek)", "Ds", DATE, lambda v, d: (lambda n: v + dt.timedelta(days=(n - v.weekday() - 1) % 7 + 1))(next((i for i, x in enumerate(DAYS) if d.lower() in (x.lower(), x[:3].lower(), x[:2].lower())), None) if any(d.lower() in (x.lower(), x[:3].lower(), x[:2].lower()) for x in DAYS) else throw(err(IllegalArgumentException, "ILLEGAL_DAY_OF_WEEK", f"Illegal input for day of week: {d}.", "22009"))), null=True)
def make_date(y, m, d):
    try: return dt.date(y, m, d)
    except ValueError: raise err(DateTimeException, "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION", f"Invalid value for {'MonthOfYear (valid values 1 - 12): ' + str(m) if not 1 <= m <= 12 else 'DayOfMonth: ' + str(d)}.", "22023")
F_("make_date(year, month, day)", "iii", DATE, make_date)
def unix_ts(e, a=None, f=None):
    if a is None: raise todo("unix_timestamp() without a column", "Use unix_timestamp(current_timestamp()).")
    f = f or lit("yyyy-MM-dd HH:mm:ss"); sec = lambda v: (v - EPOCH) // dt.timedelta(seconds=1)
    if a.dt in (DATE, TS): return e.copy(kids=[cast(a, TS), f], dt=LONG, null=a.null, fn=lambda v, _: sec(v))
    return e.copy(kids=[cast(a, STR), f], dt=LONG, null=a.null, fn=lambda v, p: sec(read_time(v, p)))
OPS["unix_timestamp"] = unix_ts; SIGS["unix_timestamp"] = "unix_timestamp(timestamp=H, $format='yyyy-MM-dd HH:mm:ss')"
F_("from_unixtime(timestamp, $format='yyyy-MM-dd HH:mm:ss')", "ls", STR, lambda n, p: date_format(EPOCH + dt.timedelta(seconds=n), p), null=True); F1("timestamp_seconds", "n", TS, lambda n: EPOCH + dt.timedelta(microseconds=int(n * 1000000)))

# -------- arrays, maps, structs
some_null = lambda k: any(x.null for x in k)
SIGS["grouping_id"] = "grouping_id(*cols)"; SIGS["grouping"] = "grouping(col)"   # aggregate() puts the real value in
OPS["typeof"] = lambda e, a: e.copy(dt=STR, null=False, fn=lambda v: a.dt.simpleString(), strict=False); SIGS["typeof"] = "typeof(col)"
OPS["grouping_id"] = lambda e, *k: e.copy(dt=LONG, null=False); OPS["grouping"] = lambda e, a: e.copy(dt=TYPES["tinyint"], null=False)
def array_of(e, *k):
    k = same_type(k, nm(e)) if k else []; return e.copy(kids=k, dt=ArrayType(k[0].dt if k else NUL, some_null(k)), null=False, fn=lambda *v: list(v), strict=False)
OPS["array"] = array_of; SIGS["array"] = "array(*cols)"
def struct_of(e, *k):
    names = [out_name(x) if x.op in ("attr", "alias") else x.kids[1].val if x.op == "fn" and x.val == "." else f"col{i}" for i, x in enumerate(k, 1)]
    return e.copy(dt=StructType([StructField(n, x.dt, x.null) for n, x in zip(names, k)]), null=False, fn=lambda *v: mkrow(names, v), strict=False)
OPS["struct"] = struct_of; SIGS["struct"] = "struct(*cols)"
def named_struct(e, *k): r = struct_of(e, *[E("alias", [v], n.val, v.dt, v.null) for n, v in zip(k[::2], k[1::2])]); return r.copy(kids=k, fn=lambda *v: mkrow(r.dt.names, v[1::2]))
OPS["named_struct"] = named_struct; SIGS["named_struct"] = "named_struct(*cols)"
def map_of(e, *k):
    a, b = (same_type(k[::2], nm(e)), same_type(k[1::2], nm(e))) if k else ([], [])
    def f(*v):
        if None in v[::2]: raise err(SparkRuntimeException, "NULL_MAP_KEY", "Cannot use null as map key.", "2200E")
        if len(set(v[::2])) < len(v) // 2: raise err(SparkRuntimeException, "DUPLICATED_MAP_KEY", "Duplicate map key was found, please check the input data.", "23505")
        return dict(zip(v[::2], v[1::2]))
    return e.copy(kids=[x for p in zip(a, b) for x in p], dt=MapType(a[0].dt if a else NUL, b[0].dt if b else NUL, some_null(b)), null=False, fn=f, strict=False)
OPS["map"] = map_of; OPS["create_map"] = lambda e, *k: map_of(e.copy(val="map"), *k); SIGS["create_map"] = "create_map(*cols)"
F1("size cardinality", "Z", INT, len); el = lambda ts: ts[0].elementType
F_("array_contains(col, $value)", "Aa", BOOL, lambda a, v: True if v in a else None if None in a else False, null=lambda k: some_null(k) or k[0].dt.containsNull)
F1("array_distinct", "A", lambda t: t[0], lambda a: list(dict.fromkeys(a)) if not a or not isinstance(a[0], (list, dict)) else throw(todo("array_distinct on nested arrays")))
def sort_array(a, asc, key): n = [x for x in a if x is None]; s = sorted((x for x in a if x is not None), key=key, reverse=not asc); return n + s if asc else s + n
F_("sort_array(col, $asc=True)", "Ab", lambda t: t[0], lambda ts, r: (lambda k: lambda a, asc: sort_array(a, asc, k))(skey(r.elementType)), fac=True)
F_("array_sort(col)", "A", lambda t: t[0], lambda ts, r: (lambda k: lambda a: sort_array(a, True, k)[a.count(None):] + [None] * a.count(None))(skey(r.elementType)), fac=True)
for _n, _f in (("array_max", max), ("array_min", min)): F1(_n, "A", el, (lambda f: lambda ts, r: lambda a: f((x for x in a if x is not None), key=skey(r), default=None))(_f), fac=True, null=True)
F_("array_join(col, $delimiter, $null_replacement=H)", "Qss", STR, lambda a, d, n=None: d.join(n if x is None else x for x in a if x is not None or n is not None))
def element_at(name, safe):
    def res(e, a, i):
        if isinstance(a.dt, MapType): i = cast(i, a.dt.keyType); return e.copy(kids=[a, i], dt=a.dt.valueType, null=True, fn=lambda m, x: m.get(x))
        def f(x, n):
            if n == 0: raise err(SparkRuntimeException, "INVALID_INDEX_OF_ZERO", "The index 0 is invalid. An index shall be either < 0 or > 0 (the first element has index 1).", "22003")
            if abs(n) <= len(x): return x[n - 1 if n > 0 else n]
            if safe: return None
            raise err(ArrayIndexOutOfBoundsException, "INVALID_ARRAY_INDEX_IN_ELEMENT_AT", f"The index {n} is out of bounds. The array has {len(x)} elements. Use `try_element_at` to tolerate accessing element at invalid index and return NULL instead.", "22003")
        a = coerce(a, "A", nm(e), 0); return e.copy(kids=[a, i], dt=a.dt.elementType, null=True if safe else item_null(a, i, (i.val - 1 if i.val > 0 else len(a.kids) + i.val) if i.op == "lit" and i.val else -1), fn=f)
    OPS[name] = res; SIGS[name] = f"{name}(col, $extraction)"
element_at("element_at", False); element_at("try_element_at", True)
F_("get(col, #index)", "Ai", el, lambda a, i: a[i] if 0 <= i < len(a) else None, null=True)
def slice_(a, s, n):
    if s == 0: raise err(SparkRuntimeException, "INVALID_PARAMETER_VALUE.START", "The value of parameter(s) `start` in `slice` is invalid: Expects a positive or a negative value for `start`, but got 0.", "22023")
    s = s - 1 if s > 0 else len(a) + s; return a[s:s + n] if s >= 0 else []
F_("slice(x, #start, #length)", "Aii", lambda t: t[0], slice_)
F1("flatten", "A", el, lambda a: None if None in a else sum(a, [])); F1("map_keys", "M", lambda t: ArrayType(t[0].keyType), list); F1("map_values", "M", lambda t: ArrayType(t[0].valueType), lambda m: list(m.values()))
F_("array_union(col1, col2)", "==", lambda t: t[0], lambda a, b: list(dict.fromkeys(a + b))); F_("array_intersect(col1, col2)", "==", lambda t: t[0], lambda a, b: [x for x in dict.fromkeys(a) if x in b]); F_("array_except(col1, col2)", "==", lambda t: t[0], lambda a, b: [x for x in dict.fromkeys(a) if x not in b])
F_("array_position(col, $value)", "Aa", LONG, lambda a, v: a.index(v) + 1 if v in a else 0); F_("array_remove(col, $element)", "Aa", lambda t: t[0], lambda a, v: [x for x in a if x != v])
def sequence(a, b, s=None):
    s = s if s is not None else 1 if b >= a else -1
    if s == 0 or (b - a) * s < 0: raise err(SparkRuntimeException, None, f"Illegal sequence boundaries: {a} to {b} by {s}")
    return list(range(a, b + (1 if s > 0 else -1), s))
def seq(e, a, b, s=None):
    if a.dt in (DATE, TS):
        if s is None: return shown(nm(e), seq(e, a, b, E("lit", val=(0, 1, 0, "INTERVAL '1' DAY"), dt=INTERVAL, null=False)))
        if s.op != "lit" or s.dt != INTERVAL: raise todo("this step in sequence()", "Use INTERVAL 1 DAY or INTERVAL 1 MONTH in F.expr.")
        m, d, c = s.val[:3]
        def f(x, y, _):
            out, i = [], 0
            while add_time(x, m * i, d * i, c * i) <= y: out.append(add_time(x, m * i, d * i, c * i)); i += 1
            return out
        if min(m, d, c) < 0 or not (m or d or c): raise todo("a negative step in sequence()")
        return e.copy(kids=[a, cast(b, a.dt), s], dt=ArrayType(a.dt, False), null=a.null or b.null, fn=f)
    k = same_type([a, b] + [s] * (s is not None), nm(e)); return e.copy(kids=k, dt=ArrayType(k[0].dt, False), null=some_null(k), fn=sequence)
OPS["sequence"] = seq; SIGS["sequence"] = "sequence(start, stop, step=H)"
GEN = ("explode", "explode_outer", "posexplode", "posexplode_outer")
for _n in GEN: SIGS[_n] = f"{_n}(col)"

# -------- aggregates: (argument codes, result type, start, add(buffer, *values), merge(a, b), finish(buffer))
def plus(t):
    def f(a, b):
        v = a + b
        if is_int(t) and not -2**63 <= v < 2**63: raise overflow("try_sum")
        if is_dec(t) and fit(v, t) is None: raise _range_error(v, t)
        return v
    return f
def none_first(f): return lambda a, b: b if a is None else a if b is None else f(a, b)
sum_type = lambda t: DecimalType(min(38, t.precision + 10), t.scale) if is_dec(t) else LONG if is_int(t) else DOUBLE
def avg_type(t): return DecimalType(min(38, t.precision + 4), min(38, t.scale + 4)) if is_dec(t) else DOUBLE
def moments(a, b):   # merge (n, mean, m2), as Spark's CentralMomentAgg
    n = a[0] + b[0]; d = b[1] - a[1]; dn = d / n if n else 0.0
    return (n, a[1] + dn * b[0], a[2] + b[2] + d * dn * a[0] * b[0])
def moments_add(a, x): n = a[0] + 1.0; d = x - a[1]; dn = d / n; m = a[1] + dn; return (n, m, a[2] + d * (d - dn))
def spread(f): return ("d", DOUBLE, lambda: (0.0, 0.0, 0.0), moments_add, moments, f)
class Sketch:
    """Spark's summary of many numbers for approximate quantiles: a list of (value, g, delta), exact while the allowed error is below one row."""
    def __init__(self, s, n, rel): self.s, self.n, self.rel = s, n, rel
    @staticmethod
    def of(vals, rel):   # ponytail: one buffer; Spark starts a new one every 50,000 rows
        v = sorted(vals); s = [(x, 1, 0 if i in (0, len(v) - 1) else math.floor(2 * rel * (i + 1))) for i, x in enumerate(v)]; return Sketch(s, len(s), rel).small()
    def small(self):
        s, limit_ = self.s, 2 * self.rel * self.n
        if not s: return self
        out, head = [], s[-1]
        for x in reversed(s[1:-1]):
            if x[1] + head[1] + head[2] < limit_: head = (head[0], head[1] + x[1], head[2])
            else: out.append(head); head = x
        out.append(head)
        if len(s) > 1 and s[0][0] <= head[0]: out.append(s[0])
        self.s = out[::-1]; return self
    def merge(self, o):
        if not self.n or not o.n: return self if self.n else o
        a, b, i, j, out = self.s, o.s, 0, 0, []; da, db = math.floor(2 * o.rel * o.n), math.floor(2 * self.rel * self.n)
        while i < len(a) and j < len(b):
            if a[i][0] < b[j][0]: v, g, d = a[i]; i += 1; out.append((v, g, d + (da if j else 0)))
            else: v, g, d = b[j]; j += 1; out.append((v, g, d + (db if i else 0)))
        return Sketch(out + a[i:] + b[j:], self.n + o.n, max(self.rel, o.rel)).small()
    def at(self, p):
        s = self.s
        if not s: return None
        if p <= self.rel or len(s) == 1: return s[0][0]
        if p >= 1 - self.rel: return s[-1][0]
        err_, rank, low = max(g + d for _, g, d in s) // 2, math.ceil(p * self.n), 0
        for v, g, d in s[:-1]:
            low += g
            if low + d - err_ <= rank <= low + err_: return v
        return s[-1][0]
def exact_pct(v, p):
    v = sorted(v)
    if not v: return None
    pos = (len(v) - 1) * p; lo, hi = math.floor(pos), math.ceil(pos)
    return float(v[lo]) if lo == hi or v[lo] == v[hi] else (hi - pos) * v[lo] + (pos - lo) * v[hi]
add_list = lambda b, x: b + [x]   # new lists, because a partition may be computed twice
def push(b, x): b.append(x); return b
def extend(a, b): a.extend(b); return a
def aggs(name, k):
    """The parts of one aggregate for these resolved arguments; None if the name is not an aggregate."""
    t = k[0].dt if k else NUL; sk = lambda i=0: skey(k[i].dt)
    same = lambda v: v
    if name == "count": return "a" * len(k), LONG, lambda: 0, lambda b, *v: b + 1, operator.add, same
    if name in ("sum", "avg", "mean"):
        t = DOUBLE if t in (STR, NUL) else t; r = sum_type(t); f = plus(r)
        if name == "sum": return "n", r, lambda: None, none_first(f), none_first(f), same
        def fin(b):
            if not b[1]: return None
            return b[0] / b[1] if not is_dec(t) else fit(b[0] / b[1], avg_type(t))
        add = plus(sum_type(t) if is_dec(t) else DOUBLE); z = Decimal(0) if is_dec(t) else 0.0
        return "n", avg_type(t), lambda: (z, 0), lambda b, x: (add(b[0], x), b[1] + 1), lambda a, b: (add(a[0], b[0]), a[1] + b[1]), fin
    if name in ("max", "min"):
        g = sk(); pick = (lambda a, b: b if g(b) > g(a) else a) if name == "max" else (lambda a, b: b if g(b) < g(a) else a)
        return "a", t, lambda: None, none_first(pick), none_first(pick), same
    if name in ("max_by", "min_by"):
        g = sk(1); better = operator.gt if name == "max_by" else operator.lt
        pick = lambda a, b: b if a is None else a if b is None else b if not better(g(a[1]), g(b[1])) else a
        return "aa", t, lambda: None, lambda b, x, o: b if o is None else pick(b, (x, o)), pick, lambda b: b and b[0]
    if name in (*FIRSTS, "any_value"):
        skip = len(k) > 1 and k[1].val is True
        if name.startswith("last"): f = lambda a, b: b if b is not None else a; return "aa"[:len(k)], t, lambda: None, lambda b, x, *_: b if skip and x is None else (x,), f, lambda b: b and b[0]
        f = lambda a, b: a if a is not None else b
        return "aa"[:len(k)], t, lambda: None, lambda b, x, *_: b if b is not None or skip and x is None else (x,), f, lambda b: b and b[0]
    if name in ("collect_list", "array_agg"): return "a", ArrayType(t, False), list, push, extend, same
    if name == "collect_set":
        g = norm(t) or same; return "a", ArrayType(t, False), dict, lambda b, x: (b.setdefault(g(x), x), b)[1], lambda a, b: {**b, **a}, lambda b: list(b.values())
    if name in ("stddev", "stddev_samp", "std"): return spread(lambda b: None if b[0] < 2 else math.sqrt(b[2] / (b[0] - 1)))
    if name in ("variance", "var_samp"): return spread(lambda b: None if b[0] < 2 else b[2] / (b[0] - 1))
    if name == "stddev_pop": return spread(lambda b: None if not b[0] else math.sqrt(b[2] / b[0]))
    if name == "var_pop": return spread(lambda b: None if not b[0] else b[2] / b[0])
    if name in ("corr", "covar_samp", "covar_pop"):
        def add(b, x, y):
            n, mx, my, c, vx, vy = b; n += 1.0; dx, dy = x - mx, y - my; dxn, dyn = dx / n, dy / n; mx += dxn; my += dyn
            return (n, mx, my, c + dx * (y - my), vx + dx * (x - mx), vy + dy * (y - my))
        def mer(a, b):
            n = a[0] + b[0]; dx, dy = b[1] - a[1], b[2] - a[2]; dxn, dyn = (dx / n, dy / n) if n else (0.0, 0.0)
            return (n, a[1] + dxn * b[0], a[2] + dyn * b[0], a[3] + b[3] + dx * dyn * a[0] * b[0], a[4] + b[4] + dx * dxn * a[0] * b[0], a[5] + b[5] + dy * dyn * a[0] * b[0])
        fin = {"corr": lambda b: None if b[0] < 2 else b[3] / math.sqrt(b[4] * b[5]) if b[4] * b[5] else NAN if b[4] * b[5] != 0 else None, "covar_samp": lambda b: None if b[0] < 2 else b[3] / (b[0] - 1), "covar_pop": lambda b: b[3] / b[0] if b[0] else None}[name]
        return "dd", DOUBLE, lambda: (0.0,) * 6, add, mer, fin
    if name in ("percentile_approx", "approx_percentile"):
        ps = k[1].val if k[1].op == "lit" else [x.val if x.op == "lit" else x.kids[0].val for x in k[1].kids]; acc = k[2].val; many = isinstance(ps, list)
        ps = [float(p) for p in (ps if many else [ps])]
        sk_ = lambda b: b if isinstance(b, Sketch) else Sketch.of(b, 1 / acc)
        def fin(b): b = sk_(b); return None if not b.n else [b.at(p) for p in ps] if many else b.at(ps[0])
        return "naa", ArrayType(t, False) if many else t, list, lambda b, x, *_: push(b, x), lambda a, b: sk_(a).merge(sk_(b)), fin
    if name in ("percentile", "median"):
        p = float(k[1].val) if name == "percentile" else 0.5; return "daa"[:len(k)], DOUBLE, list, lambda b, x, *_: push(b, x), extend, lambda b: exact_pct(b, p)
    if name in ("bool_and", "every", "bool_or", "any", "some"): f = none_first(operator.and_ if name in ("bool_and", "every") else operator.or_); return "b", BOOL, lambda: None, f, f, same
    if name == "count_if": return "b", LONG, lambda: 0, lambda b, x: b + bool(x), operator.add, same
    if name == "pivotfirst": v = k[2].val; return "aaa", k[1].dt, lambda: None, lambda b, p, x, _: b if b is not None or p != v or x is None else x, lambda a, b: a if a is not None else b, same
AGG_SIGS = {n: f"{n}({s})" for ns, s in {"sum avg mean max min collect_list collect_set array_agg stddev stddev_samp stddev_pop variance var_samp var_pop bool_and bool_or every some any median count_if any_value std": "col",
    "count": "*cols", "first last": "col, $ignorenulls=False", "first_value last_value": "col, $ignoreNulls=False", "max_by min_by": "col, ord", "corr covar_samp covar_pop": "col1, col2", "percentile_approx approx_percentile": "col, $percentage, $accuracy=10000", "percentile": "col, $percentage, $frequency=1"}.items() for n in ns.split()}
SIGS.update(AGG_SIGS); FIRSTS = ("first", "last", "first_value", "last_value"); KEEP_NULLS = {*FIRSTS, "first", "last", "any_value", "max_by", "min_by", "count_if", "pivotfirst"}
SAME = {"array_agg": "collect_list", "countDistinct": "count_distinct", "approxCountDistinct": "approx_count_distinct"}
def resolve_agg(e, inner=False):
    name, distinct, filt = e.val; k = e.kids[:-1] if filt else e.kids; tail = [cast(e.kids[-1], BOOL)] if filt else []
    if not inner and any(x.has("agg") for x in e.kids): raise err(AnalysisException, "NESTED_AGGREGATE_FUNCTION", "It is not allowed to use an aggregate function in the argument of another aggregate function. Please use the inner aggregate function in a sub-query.", "42607")
    if any(x.has("win") for x in e.kids): raise todo("a window function inside an aggregate", "Compute the window column first with withColumn.")
    if name in AGG_SIGS and name != "count": k = k + [lit(p[2]) for p in params(name)[len(k):] if p[2] is not REQUIRED]
    if not k or name in AGG_SIGS and name != "count" and len(k) != len(params(name)): raise err(AnalysisException, "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", f"The `{name}` requires {len(params(name))} parameters but the actual number is {len(k)}.", "42605")
    sql = f"{name}({', '.join(map(nm, k))})"
    codes = aggs(name, [cast(x, DOUBLE) if x.dt == STR and name in ("sum", "avg", "mean", "percentile_approx") else x for x in k])[0]; k = [coerce(x, c, sql, i) for i, (x, c) in enumerate(zip(k, codes))]
    if name in ("max", "min"): skey(k[0].dt)
    return e.copy(kids=k + tail, dt=aggs(name, k)[1], null=name not in ("count", "collect_list", "collect_set", "array_agg", "count_if"))

# -------- window functions
WIN_SIGS = {"row_number": "row_number()", "rank": "rank()", "dense_rank": "dense_rank()", "percent_rank": "percent_rank()", "cume_dist": "cume_dist()", "ntile": "ntile($n)", "lag": "lag(col, $offset=1, $default=None)", "lead": "lead(col, $offset=1, $default=None)", "nth_value": "nth_value(col, $offset)"}
SIGS.update(WIN_SIGS)
def resolve_win(e):
    np, no, frame = e.val; f = e.kids[0]; name = f.val if f.op == "fn" else None
    if f.op != "agg" and name not in WIN_SIGS: raise err(AnalysisException, "UNSUPPORTED_EXPR_FOR_WINDOW", f'Expression "{nm(f)}" not supported within a window function.', "42P20")
    if f.op == "agg" and f.val[1]: raise err(AnalysisException, "DISTINCT_WINDOW_FUNCTION_UNSUPPORTED", f'Distinct window functions are not supported: "{nm(e)}".', "0A000")
    if name in ("row_number", "rank", "dense_rank", "percent_rank", "cume_dist", "ntile", "lag", "lead"):
        if not no: raise err(AnalysisException, "WINDOW_FUNCTION_FRAME_NOT_ORDERED", f"Window function {nm(f)} requires window to be ordered, please add ORDER BY clause. For example SELECT {nm(f)}(value_expr) OVER (PARTITION BY window_partition ORDER BY window_ordering) from table.")
        want = ("ROWS", -f.kids[1].val, -f.kids[1].val) if name == "lag" else ("ROWS", f.kids[1].val, f.kids[1].val) if name == "lead" else ("RANGE" if name == "cume_dist" else "ROWS", None, 0)
        if frame and frame != want: raise err(AnalysisException, "WINDOW_FUNCTION_AND_FRAME_MISMATCH", f'"{nm(f)}" function can only be evaluated in an ordered row-based window frame with a single offset: "{bound(frame[1])}".' if name in ("lag", "lead") else f"Window Frame must match the required frame for {name}.", "42K0E")
        frame = want
    elif not frame: frame = ("RANGE", None, 0) if no else ("ROWS", None, None)
    if frame[0] == "RANGE" and any(x not in (None, 0) for x in frame[1:]):
        if no != 1: raise mismatch("RANGE_FRAME_MULTI_ORDER" if no else "RANGE_FRAME_WITHOUT_ORDER", nm(e), "A range window frame with value boundaries needs exactly one order by expression.")
        if not is_num(e.kids[-1].dt): raise mismatch("RANGE_FRAME_INVALID_TYPE", nm(e), f'The data type "{e.kids[-1].dt.simpleString().upper()}" used in the order specification does not support the data type "BIGINT" which is used in the range frame.')
    t = {"row_number": INT, "rank": INT, "dense_rank": INT, "ntile": INT, "percent_rank": DOUBLE, "cume_dist": DOUBLE}.get(name) or f.dt or f.kids[0].dt
    if name in ("lag", "lead") and f.kids[2].val is not None: f = f.copy(kids=f.kids[:2] + [cast(f.kids[2], t)])
    null = f.null if f.op == "agg" else name in ("lag", "lead") and (f.kids[2].val is None or f.kids[0].null) or name == "nth_value"
    return e.copy(kids=[f] + e.kids[1:], val=(np, no, frame), dt=t, null=null)
def _win_fn(e, *k):
    k = list(k) + [lit(p[2]) for p in params(e.val)[len(k):] if p[2] is not REQUIRED]
    return e.copy(kids=k, dt=k[0].dt if e.val in ("lag", "lead", "nth_value") else INT, null=False)
for _n in WIN_SIGS: OPS[_n] = _win_fn

def window_values(e, rows, idx, order, pid):
    """The value of one window function for every row of one group; rows are already sorted. order: (row -> key) for ties."""
    f = e.kids[0]; n = len(rows); _, no, (kind, lo, hi) = e.val; name = f.val if f.op == "fn" else None
    get = [compiled(k, idx, pid) for k in f.kids]
    if name == "row_number": return list(range(1, n + 1))
    if name == "ntile":
        b = f.kids[0].val; q, r = divmod(n, b); return [i // (q + 1) + 1 if i < r * (q + 1) else r + (i - r * (q + 1)) // max(q, 1) + 1 for i in range(n)]
    if name in ("lag", "lead"):
        k = f.kids[1].val * (-1 if name == "lag" else 1); v = [get[0](r) for r in rows]; return [v[i + k] if 0 <= i + k < n else get[2](rows[i]) for i in range(n)]
    keys = [order(r) for r in rows]; start = [0] * n; end = [n] * n; dense = [1] * n   # start and end of the rows that tie with each row
    for i in range(1, n): start[i] = start[i - 1] if keys[i] == keys[i - 1] else i; dense[i] = dense[i - 1] + (start[i] == i)
    for i in range(n - 2, -1, -1): end[i] = end[i + 1] if keys[i] == keys[i + 1] else i + 1
    if name == "rank": return [s + 1 for s in start]
    if name == "dense_rank": return dense
    if name == "percent_rank": return [s / (n - 1) if n > 1 else 0.0 for s in start]
    if name == "cume_dist": return [x / n for x in end]
    if kind == "ROWS": span = [(0 if lo is None else max(0, min(n, i + lo)), n if hi is None else max(0, min(n, i + hi + 1))) for i in range(n)]
    elif lo in (None, 0) and hi in (None, 0): span = [(0 if lo is None else start[i], n if hi is None else end[i]) for i in range(n)]
    else:
        s = e.kids[-1]; g = compiled(s, idx, pid); sg = 1 if s.val[0] else -1; v = [g(r) for r in rows]; v = [None if x is None else sg * x for x in v]
        some = [i for i in range(n) if v[i] is not None]; a, z = (some[0], some[-1] + 1) if some else (0, 0); w = v[a:z]   # rows with NULL tie only with each other
        span = [((0 if lo is None else start[i]), (n if hi is None else end[i])) if v[i] is None else (0 if lo is None else a + bisect.bisect_left(w, v[i] + lo), n if hi is None else a + bisect.bisect_right(w, v[i] + hi)) for i in range(n)]
    if name == "nth_value": return [get[0](rows[a + f.kids[1].val - 1]) if a + f.kids[1].val <= z else None for a, z in span]
    if f.op != "agg": raise todo(f"{name} in a window")
    zero_, step, _, fin = agg_run(f, idx, pid); out, at, b = [], (0, 0), zero_()
    for a, z in span:
        z = max(a, z)
        if a != at[0] or z < at[1]: at, b = (a, a), zero_()   # the frame moved its start: count again from there
        for r in rows[at[1]:z]: b = step(b, r)
        at = (a, max(z, a)); v = fin(b); out.append(list(v) if isinstance(v, list) else v)
    return out
def agg_run(e, idx, pid=0):
    """start(), step(buffer, row), merge and finish of one resolved aggregate expression."""
    name, distinct, filt = e.val; args = e.kids[:-1] if filt else e.kids; _, _, zero_, add, merge, fin = aggs(name, args)
    if distinct:   # the buffer keeps the different values; used when several columns are counted at once
        ns = [norm(a.dt) or (lambda v: v) for a in args]; once = add, zero_, fin
        zero_, merge = dict, lambda a, b: {**a, **b}; add = lambda b, *v: (b.setdefault(tuple([g(x) for g, x in zip(ns, v)])), b)[1]
        fin = lambda b: once[2](functools.reduce(lambda x, v: once[0](x, *v), b, once[1]()))
    get = [compiled(a, idx, pid) for a in args]; ok = compiled(e.kids[-1], idx, pid) if filt else None; keep = name in KEEP_NULLS
    def step(b, r):
        if ok and not ok(r): return b
        v = [g(r) for g in get]
        return add(b, *v) if keep or not any(x is None for x in v) else b
    return zero_, step, merge, fin

# ---------------------------------------------------------------- SQL text -> expressions and plans
TOKEN = re.compile(r"""\s+|--[^\n]*|/\*.*?\*/|(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?:BD|[LlDdFfSsYy](?![A-Za-z_0-9]))?(?![A-Za-z_]))|(?P<str>[rR]?'(?:[^'\\]|\\.|'')*'|[rR]?"(?:[^"\\]|\\.|"")*")|(?P<id>[A-Za-z_][A-Za-z_0-9]*|\d+[A-Za-z_]\w*|`[^`]+`)|(?P<op><=>|<>|!=|>=|<=|==|\|\||::|->|[-+*/%()<>=,.\[\]&|^~:;!])""", re.S)
RESERVED = set("select from where group having order limit offset join on using union intersect except inner left right full cross semi anti natural when then else end and or not as by with lateral window distinct between in like rlike is null case desc asc sort cluster distribute".split())
BINARY = [{"or": "or"}, {"and": "and"}, None, {"=": "=", "==": "=", "<=>": "<=>", "<>": "!=", "!=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}, {"|": "|"}, {"^": "^"}, {"&": "&"}, {"+": "+", "-": "-", "||": "||"}, {"*": "*", "/": "/", "%": "%", "div": "div"}]
class Parser:
    def __init__(self, sql, spark=None):
        self.sql, self.spark, self.i, self.toks, at = sql, spark, 0, [], 0
        while at < len(sql):
            m = TOKEN.match(sql, at)
            if not m: raise self.bad(at, sql[at])
            if m.lastgroup: self.toks.append((m.lastgroup, m[0], at))
            at = m.end()
        self.toks.append(("end", "", len(sql)))
    def bad(self, at=None, what=None):
        kind, t, pos = self.toks[self.i] if at is None else ("", what, at); line = self.sql.count("\n", 0, pos) + 1; col = pos - (self.sql.rfind("\n", 0, pos) + 1)
        if t == "->": return todo("functions with x -> ... in SQL")
        near = "end of input" if kind == "end" else f"'{t}'"
        return ParseException(f"\n[PARSE_SYNTAX_ERROR] Syntax error at or near {near}. SQLSTATE: 42601 (line {line}, pos {col})\n\n== SQL ==\n{self.sql}\n{'-' * col}^^^\n", "PARSE_SYNTAX_ERROR")
    def peek(self, *words, ahead=0):
        k, t, _ = self.toks[min(self.i + ahead, len(self.toks) - 1)]; return k in ("id", "op") and t.lower() in words
    def take(self, *words):
        if self.peek(*words): self.i += 1; return self.toks[self.i - 1][1].lower()
    def need(self, *words):
        for w in words:
            if not self.take(w): raise self.bad()
    def ident(self, strict=False):
        k, t, _ = self.toks[self.i]
        if k != "id" or strict and t.lower() in RESERVED: raise self.bad()
        self.i += 1; return t.strip("`")
    def listof(self, f):
        out = [f()]
        while self.take(","): out.append(f())
        return out
    def end(self):
        self.take(";")
        if self.toks[self.i][0] != "end": raise self.bad()
    # types
    def type(self):
        n = self.ident().lower()
        if n in ("decimal", "dec", "numeric"):
            p = (10, 0)
            if self.take("("): p = tuple(int(x) for x in self.listof(self.number)); self.need(")")
            return DecimalType(*p)
        if n in ("varchar", "char"): self.need("("); self.number(); self.need(")"); raise todo(f"the type {n}", "Use STRING.")
        if n == "array": self.need("<"); t = self.type(); self.need(">"); return ArrayType(t)
        if n == "map": self.need("<"); a = self.type(); self.need(","); b = self.type(); self.need(">"); return MapType(a, b)
        if n == "struct":
            self.need("<"); t = StructType([] if self.peek(">") else self.listof(self.field)); self.need(">"); return t
        if n not in TYPES: raise ParseException(f"\n[UNSUPPORTED_DATATYPE] Unsupported data type \"{n.upper()}\". SQLSTATE: 0A000", "UNSUPPORTED_DATATYPE")
        return TYPES[n]
    def number(self): k, t, _ = self.toks[self.i]; self.i += 1; return t if k == "num" else throw(self.bad())
    def field(self):
        n = self.ident(); self.take(":"); t = self.type(); null = True
        if self.take("not"): self.need("null"); null = False
        if self.take("comment"): self.i += 1
        return StructField(n, t, null)
    def whole_type(self):
        if len(self.toks) == 2 or self.peek("<", "(", ahead=1) and self.peek("array", "map", "struct", "decimal", "dec", "numeric"): t = self.type()
        else: t = StructType(self.listof(self.field))
        self.end(); return t
    # expressions, weakest operator first
    def expr(self, level=0):
        if level == 2: return fn("not", self.expr(2)) if self.take("not", "!") else self.expr(3)
        if level == len(BINARY): return self.unary()
        a = self.expr(level + 1)
        while True:
            if level == 3 and (x := self.predicate(a)): a = x; continue
            o = self.take(*BINARY[level])
            if not o: return a
            a = fn(BINARY[level][o], a, self.expr(level + 1))
    def predicate(self, a):
        at = self.i
        if self.take("is"):
            no = self.take("not")
            if self.take("null"): return fn("isnotnull" if no else "isnull", a)
            if self.take("distinct"): self.need("from"); x = fn("<=>", a, self.expr(4)); return x if no else fn("not", x)
            v = self.take("true", "false") or throw(self.bad()); x = fn("<=>", a, lit(v == "true")); return fn("not", x) if no else x
        no = self.take("not"); w = self.take("between", "in", "like", "ilike", "rlike", "regexp")
        if not w: self.i = at; return None
        if w == "between": lo = self.expr(4); self.need("and"); x = fn("between", a, lo, self.expr(4))
        elif w == "in":
            self.need("(")
            if self.peek("select", "with"): raise todo("IN (SELECT ...)", "Use a LEFT SEMI JOIN, which does the same.")
            x = fn("in", a, *self.listof(self.expr)); self.need(")")
        else:
            x = fn({"regexp": "rlike"}.get(w, w), a, self.expr(4))
            if self.take("escape"): x.kids.append(self.expr(4))
        return fn("not", x) if no else x
    def unary(self):
        if self.take("-"):
            x = self.unary(); return lit(-x.val, x.dt) if x.op == "lit" and is_num(x.dt) and x.val != 2**31 else lit(-2**31) if x.op == "lit" and x.val == 2**31 else fn("-", x)
        if self.take("+"): return self.unary()
        if self.take("~"): return fn("~", self.unary())
        x = self.atom()
        while True:
            if self.take("["): x = fn("[]", x, self.expr()); self.need("]")
            elif self.take("::"): x = E("cast", [x], (self.type(), "user"))
            elif self.peek(".") and x.op in ("col", "fn") and self.toks[self.i + 1][0] == "id": self.i += 1; n = self.ident(); x = E("col", val=f"{x.val}.`{n}`") if x.op == "col" else fn(".", x, lit(n))
            else: return x
    def string(self):
        k, t, _ = self.toks[self.i]
        if k != "str": raise self.bad()
        self.i += 1
        if t[0] in "rR": return t[2:-1]
        return re.sub(r"\\(u[0-9a-fA-F]{4}|.)", lambda m: {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "b": "\b", "%": "\\%", "_": "\\_"}.get(m[1], chr(int(m[1][1:], 16)) if len(m[1]) > 1 else m[1]), t[1:-1], flags=re.S)
    def atom(self):
        k, t, _ = self.toks[self.i]; low = t.lower()
        if k == "num":
            self.i += 1; m = re.fullmatch(r"(.*?)(BD|[LDFSYldfsy]?)", t); s, suffix = m[1], m[2].upper()
            if suffix == "L": return lit(int(s), LONG)
            if suffix in ("S", "Y"): return lit(int(s), TYPES["smallint" if suffix == "S" else "tinyint"])
            if suffix == "F": return lit(f32(float(s)), FLOAT)
            if suffix == "D" or "e" in s.lower() and suffix != "BD": return lit(float(s))
            return lit(int(s)) if s.isdigit() and not suffix else lit(Decimal(s))
        if k == "str": 
            s = self.string()
            while self.toks[self.i][0] == "str": s += self.string()
            return lit(s)
        if self.take("("):
            if self.peek("select", "with"): raise todo("a subquery inside an expression", "Compute the value first, or use a join.")
            xs = self.listof(self.named); self.need(")"); return xs[0] if len(xs) == 1 else fn("struct", *xs)
        if self.take("*"): return E("star")
        if k != "id": raise self.bad()
        if t[0] == "`": self.i += 1; return E("col", val=t)
        nxt = self.toks[self.i + 1]
        if low in ("date", "timestamp") and nxt[0] == "str":
            self.i += 1; s = self.string(); v = (parse_date if low == "date" else parse_ts)(s)
            if v is None: raise ParseException(f"\n[INVALID_TYPED_LITERAL] The value of the typed literal \"{low.upper()}\" is invalid: '{s}'. SQLSTATE: 42604", "INVALID_TYPED_LITERAL")
            return lit(v)
        if low == "interval": self.i += 1; return self.interval()
        if low in ("true", "false", "null"): self.i += 1; return lit({"true": True, "false": False, "null": None}[low])
        if low == "case":
            self.i += 1; base = None if self.peek("when") else self.expr(); k = []
            while self.take("when"): c = self.expr(); self.need("then"); k += [c if base is None else fn("=", base, c), self.expr()]
            if not k: raise self.bad()
            if self.take("else"): k.append(self.expr())
            self.need("end"); return E("case", k)
        if low in ("cast", "try_cast") and nxt[1] == "(":
            self.i += 2; x = self.expr(); self.need("as"); ty = self.type(); self.need(")"); return E("cast", [x], (ty, "user" if low == "cast" else "try"))
        if low == "extract" and nxt[1] == "(": self.i += 2; u = self.ident().lower(); self.need("from"); x = self.expr(); self.need(")"); return fn("extract", x, lit(u))
        if low in ("current_date", "current_timestamp") and nxt[1] != "(": self.i += 1; return fn(low)
        if nxt[1] == "(" and (low not in RESERVED or low in ("left", "right", "like", "rlike", "ilike")): self.i += 2; return self.call("log1" if low == "log" and not self.two_args() else low)
        if low in RESERVED: raise self.bad()
        self.i += 1
        if self.peek(".") and self.toks[self.i + 1][1] == "*": self.i += 2; return E("star", val=t)
        return E("col", val=t)
    def two_args(self):   # log(x) and log(base, x) have different names in Spark
        deep, i = 1, self.i
        while deep and i < len(self.toks):
            t = self.toks[i][1]; deep += (t in "([") - (t in ")]") if t else 0; i += 1
            if t == "," and deep == 1: return True
        return False
    def interval(self):
        m = d = s = 0; seen = []
        while self.toks[self.i][0] in ("num", "str") or self.peek("-") and self.toks[self.i + 1][0] == "num":
            neg = self.take("-"); v = float(self.string() if self.toks[self.i][0] == "str" else self.number()) * (-1 if neg else 1)
            u = self.ident().lower().rstrip("s"); n = int(v)
            if u not in ("year", "month", "week", "day", "hour", "minute", "second") or n != v: raise todo(f"INTERVAL {v} {u}")
            m += {"year": 12, "month": 1}.get(u, 0) * n; d += {"week": 7, "day": 1}.get(u, 0) * n; s += {"hour": 3600, "minute": 60, "second": 1}.get(u, 0) * n; seen.append(f"INTERVAL '{n * 7 if u == 'week' else format(n, '02d') if u in ('hour', 'minute', 'second') else n}' {'DAY' if u == 'week' else u.upper()}")
        if not seen: raise self.bad()
        if len(seen) > 1: raise todo("an INTERVAL with several units", "Add them one after the other.")
        return E("lit", val=(m, d, s, seen[0]), dt=INTERVAL, null=False)
    def call(self, name):
        if name in ("explode", "explode_outer", "posexplode", "posexplode_outer"): x = E("gen", [self.expr()], name); self.need(")"); return x
        distinct = bool(self.take("distinct")); k = [] if self.peek(")") else self.listof(self.named); self.need(")")
        if name == "count" and len(k) == 1 and k[0].op == "star" and not k[0].val and not distinct: k = [lit(1)]
        udf = self.spark and self.spark._udfs.get(name)
        if udf: x = udf(*map(Column, k)).e
        else: x = make_call(name, k, distinct)
        if name == "if": x = E("case", k, "if")
        ign = self.take("ignore", "respect")
        if ign: self.need("nulls"); x.kids = x.kids[:1] + [lit(ign == "ignore")] if x.op == "agg" else throw(todo("IGNORE NULLS here"))
        if x.op == "agg" and self.take("filter"): self.need("(", "where"); x.kids.append(self.expr()); x.val = (*x.val[:2], True); self.need(")")
        if self.take("over"):
            if not self.take("("): w = self.ident(); return E("win", [x], w)
            x = self.window(x); self.need(")")
        return x
    def window(self, f):
        p, o, fr = [], [], None
        if self.take("partition", "distribute"): self.need("by"); p = self.listof(self.expr)
        if self.take("order", "sort"): self.need("by"); o = self.listof(self.order)
        kind = self.take("rows", "range")
        if kind:
            b = self.take("between"); lo = self.bound(); hi = 0
            if b: self.need("and"); hi = self.bound()
            fr = (kind.upper(), None if lo in (None, "end") else lo, None if hi in (None, "end") else hi)
        return E("win", [f] + p + o, (len(p), len(o), fr))
    def bound(self):
        if self.take("current"): self.need("row"); return 0
        if self.take("unbounded"): return None if self.take("preceding", "following") else throw(self.bad())
        x = self.expr(4); n = x.val if x.op == "lit" and x.dt != INTERVAL else throw(todo("this window frame", "Use whole numbers.")); return -n if self.take("preceding") else (self.need("following"), n)[1]
    def order(self):
        x = self.expr(); asc = self.take("asc", "desc") != "desc"; first = asc
        if self.take("nulls"): first = (self.take("first", "last") or throw(self.bad())) == "first"
        return E("sort", [x], (asc, first))
    def name_here(self): k, t, _ = self.toks[self.i]; return k == "id" and (t.lower() not in RESERVED or self.toks[self.i + 1][0] == "end")   # Spark takes even FROM as a name at the very end
    def named(self):
        x = self.expr()
        if self.take("as"):
            if self.take("("): n = self.listof(self.ident); self.need(")"); return E("alias", [x], n)
            return E("alias", [x], self.ident())
        k, t, _ = self.toks[self.i]
        return E("alias", [x], self.ident()) if self.name_here() else x
    # queries. The text is read twice: with dry=True only the grammar is checked, so a typing error is reported before a wrong name
    dry = False
    def do(self, f, *a, **k): return None if self.dry else f(*a, **k)
    def query(self):
        saved = dict(self.ctes) if hasattr(self, "ctes") else {}; self.ctes = dict(saved)
        if self.take("with"):
            if self.peek("recursive"): raise todo("WITH RECURSIVE")
            def cte():
                n = self.ident(); cols = None
                if self.take("("): cols = self.listof(self.ident); self.need(")")
                self.need("as", "("); q = self.query(); self.need(")"); self.ctes[n.lower()] = self.do(rename, q, cols) if cols else q
            self.listof(cte)
        node = self.term()
        while (w := self.take("union", "intersect", "except", "minus")):
            every = self.take("all"); self.take("distinct"); b = self.term()
            if w != "union" and every: raise todo(w.upper() + " ALL")
            node = self.do(union, [node, b]) if w == "union" else self.do(set_op, node, b, w == "intersect")
            if w == "union" and not every: node = self.do(distinct, node)
        if self.take("order"):
            self.need("by"); os = self.listof(self.order); node = self.do(lambda: sort_node(node, [o.copy(kids=[self.ordinal(o.kids[0], node.out)]) for o in os], getattr(node, "sel", None)))
        if self.peek("sort", "cluster", "distribute"): raise todo(self.toks[self.i][1].upper() + " BY in SQL", "Use df.repartition and df.sortWithinPartitions.")
        lim = self.expr() if self.take("limit") else None
        if self.take("offset"): raise todo("OFFSET")
        if lim is not None and not (lim.op == "col" and lim.val.lower() == "all"): node = self.do(limit, node, lim.val if lim.op == "lit" else throw(self.bad()))
        self.ctes = saved; return node
    def ordinal(self, x, out):
        if x.op == "lit" and isinstance(x.val, int):
            if not 1 <= x.val <= len(out): raise err(AnalysisException, "ORDER_BY_POS_OUT_OF_RANGE", f"ORDER BY position {x.val} is not in select list (valid range is [1, {len(out)}]).", "42805")
            return A(out[x.val - 1])
        return x
    def term(self):
        if self.take("("): q = self.query(); self.need(")"); return q
        if self.take("values"):
            rows = self.listof(self.expr); rows = [r.kids if r.op == "fn" and r.val == "struct" else [r] for r in rows]; 
            if self.dry: return None
            vals = [[resolve(x, []) for x in r] for r in rows]
            cols = [same_type([r[i] for r in vals], "VALUES") for i in range(len(vals[0]))]; data = list(zip(*[[compiled(x, {})(()) for x in c] for c in cols]))
            return scan(data, StructType([StructField(f"col{i}", c[0].dt, any(x.null for x in c)) for i, c in enumerate(cols, 1)]), "local")
        self.need("select")
        if self.take("/"): raise self.bad()
        dis = self.take("distinct"); self.take("all"); cols = self.listof(self.named); node = self.relation() if self.take("from") else self.do(scan, [()], StructType([]), "one")
        if self.take("where"): node = self.do(filter_node, node, self.expr())
        keys = sets = None
        if self.take("group"):
            self.need("by")
            if self.take("all"): raise todo("GROUP BY ALL")
            if self.take("grouping"): raise todo("GROUPING SETS", "Use ROLLUP or CUBE.")
            w = self.take("rollup", "cube"); br = bool(w) and (self.need("("), True)[1]; keys = self.listof(self.expr)
            if br: self.need(")")
            if self.take("with"): w = self.take("rollup", "cube") or throw(self.bad())
            sets = w
            def key(x):
                if x.op == "lit" and isinstance(x.val, int):
                    if not 1 <= x.val <= len(cols): raise err(AnalysisException, "GROUP_BY_POS_OUT_OF_RANGE", f"GROUP BY position {x.val} is not in select list (valid range is [1, {len(cols)}]).", "42805")
                    x = cols[x.val - 1]; x = x.kids[0] if x.op == "alias" else x
                    if x.has("agg", "win"): raise err(AnalysisException, "GROUP_BY_POS_AGGREGATE", "GROUP BY refers to an expression that contains an aggregate function. Aggregate functions are not allowed in GROUP BY.", "42903")
                    return x
                if x.op == "col" and not any(a.name.lower() == split_name(x.val)[-1].lower() for a in node.out):
                    for c in cols:
                        if c.op == "alias" and c.val == x.val.strip("`"): return c.kids[0]
                return x
            keys = keys if self.dry else [key(x) for x in keys]
        having = self.expr() if self.take("having") else None; names = {}
        if self.take("window"): self.listof(lambda: (n := self.ident(), self.need("as", "("), names.update({n: self.window(lit(1))}), self.need(")")))
        if self.peek("qualify"): raise todo("QUALIFY", "Filter in an outer query.")
        if self.dry: return None
        if names or any(x.op == "win" and isinstance(x.val, str) for c in cols for x in c.walk()):
            cols = [c.map(lambda x: names[x.val].copy(kids=x.kids + names[x.val].kids[1:]) if x.op == "win" and isinstance(x.val, str) and x.val in names else x if x.op != "win" or not isinstance(x.val, str) else throw(err(AnalysisException, "MISSING_WINDOW_SPECIFICATION", f"Window specification is not defined in the WINDOW clause for `{x.val}`.", "42P20"))) for c in cols]
        out = select(node, cols, keys=keys, sets=sets, having=having)
        if dis: return distinct(out)
        out.sel = dict(node=node, cols=cols, keys=keys, sets=sets, having=having); return out
    def relation(self):
        node = self.table()
        while True:
            if self.take(","): node = self.do(join, node, self.table(), "cross"); continue
            if self.take("lateral"):
                self.need("view"); outer = self.take("outer"); f = self.ident().lower(); self.need("("); g = self.call(f); t = self.ident(True); cols = self.listof(self.ident) if self.take("as") else None
                if outer and not g.val.endswith("_outer"): g = g.copy(val=g.val + "_outer")
                node = self.do(lambda n: generate(n, resolve(g, n.out, n.amb), cols, t), node); continue
            if self.peek("natural"): raise todo("NATURAL JOIN", "Name the columns with USING.")
            at = self.i; how = self.take("inner", "left", "right", "full", "cross", "semi", "anti") or "inner"
            if how == "left" and self.peek("semi", "anti"): how = self.take("semi", "anti")
            self.take("outer")
            if not self.take("join"): self.i = at; return node
            other = self.table(); on = None
            if self.take("on"): on = self.expr()
            elif self.take("using"): self.need("("); on = self.listof(self.ident); self.need(")")
            node = self.do(join, node, other, how, on)
    def table(self):
        if self.take("("): node = self.relation() if not self.peek("select", "with", "values", "(") else self.query(); self.need(")"); name = None
        elif self.peek("values"): node, name = self.term(), None
        elif self.peek("range") and self.toks[self.i + 1][1] == "(":
            self.i += 2; k = self.listof(self.expr); self.need(")"); node, name = self.do(lambda: self.spark.range(*[resolve(x, []).val for x in k])._node), None
        else:
            name = self.ident(True)
            while self.take("."): name = self.ident()
            if not self.dry: node = self.known_table(name)
            else: node = None
        self.take("as")
        if self.name_here(): name = self.ident(); cols = self.listof(self.ident) if self.take("(") else None; node = self.do(rename, node, cols) if cols and (self.need(")"), 1) else node
        return self.do(alias, node, name) if name else node
    def known_table(self, name):
        node = self.ctes.get(name.lower()) or self.spark._views.get(name.lower())
        if node is None: raise err(AnalysisException, "TABLE_OR_VIEW_NOT_FOUND", f"The table or view `{name}` cannot be found. Verify the spelling and correctness of the schema and catalog.\nIn minispark a table is a view: call df.createOrReplaceTempView('{name}') first.", "42P01")
        return renew(node)   # every use of a table gets columns of its own, so self joins work
def make_call(name, k, distinct=False):
    """name(k...) as an expression: an aggregate, a window function or a normal function."""
    name = SAME.get(name, name)
    if name in ("count_distinct", "sum_distinct"): name, distinct = name[:-9], True
    if name in ("approx_count_distinct",): raise todo("approx_count_distinct", "Use count(DISTINCT col); with small data it is exact and fast.")
    if name in TYPES and len(k) == 1 and name not in FUNCS: return E("cast", k, (TYPES[name], "auto"))
    if name in AGG_SIGS: return E("agg", k, (name, distinct, False))
    if distinct: raise err(AnalysisException, "INVALID_SQL_SYNTAX.FUNCTION_WITH_UNSUPPORTED_SYNTAX", f"Invalid SQL syntax: The function `{name}` does not support DISTINCT.", "42000")
    if name not in SIGS and name not in ("if", "map", "curdate"): raise no_function(name)
    return fn(name, *k)

# ---------------------------------------------------------------- the engine: RDDs, stages and tasks
class RDD:
    """A list of partitions that is computed only when an action needs it. DataFrames run on RDDs of tuples."""
    def __init__(self, ctx, parents, compute, n=None, label="PythonRDD", split=None, aqe=None):
        self.ctx, self.parents, self.compute, self.label = ctx, parents, compute, label
        self._n = n if n is not None else (lambda: parents[0].n)     # number of partitions; a function when it is known later
        self.split, self.aqe = split, aqe                            # for a shuffle: split(partition number, rows) -> (target, row) pairs
        self.before = self.blocks = self.groups = None                             # what a shuffle wrote; which targets each partition reads
        self.store = None; self.is_cached = False; self.id = next(ctx._rdd_ids); self._name = None; self.table = None   # table: the cached DataFrame that this RDD reads
        if split: self.compute = self._fetch
    @property
    def n(self): return len(self.groups) if self.groups is not None else self._n() if callable(self._n) else self._n
    def _fetch(self, i):
        for one in self.blocks:   # one map task after the other, as Spark fetches them
            for t in self.groups[i] if self.groups is not None else [i]: yield from one[t]
    def iterator(self, i):
        if self.store is None: return self.compute(i)
        if i not in self.store: self.store[i] = list(self.compute(i))
        return iter(self.store[i])
    def _full(self): return self.store is not None and len(self.store) == self.n

    # running
    def _tables(self): return [self.table] if self.table else [] if self.split else [t for p in self.parents for t in p._tables()]
    def _shuffles(self):
        """The shuffles that this stage reads, in groups whose partitions can be merged together."""
        if self.split: return [[self]]
        if self.store is not None and self.blocks is None and self.store and self._full(): return []
        groups = [g for p in self.parents for g in p._shuffles()]
        return groups if self.label == "UnionRDD" else [sum(groups, [])] if groups else []
    def _ready(self, job=None):
        """Run every shuffle that this RDD needs. With adaptive execution each shuffle is a job of its own, as in Spark."""
        for t in self._tables():   # with adaptive execution a cached DataFrame is filled by a job of its own
            if not t._full(): t._run(lambda it: sum(1 for _ in it))
        for g in self._shuffles():
            for s in g:
                if s.blocks is not None: continue
                if s.before: s._n = s.before()
                p = s.parents[0]; mine = self.ctx._job() if s.aqe is not None or job is None else job
                p._ready(mine); out = [[[] for _ in range(s._n)] for _ in range(p.n)]; rows = 0
                for i in range(p.n):
                    for t, r in s.split(i, p.iterator(i)): out[i][t].append(r); rows += 1
                mine.append({"tasks": p.n, "shuffled": rows}); s.blocks = out
            if all(s.aqe for s in g) and g[0].groups is None and len({s._n for s in g}) == 1:
                merged = merge_small([sum(row_bytes(r) for s in g for one in s.blocks for r in one[t]) for t in range(g[0]._n)], self.ctx.defaultParallelism)
                for s in g: s.groups = merged
    def _run(self, f=list, parts=None):
        with python_errors():
            job = []; self._ready(job); parts = range(self.n) if parts is None else [p for p in parts if p < self.n]; self.ctx._log["jobs"].append(job)
            out = [f(self.iterator(i)) for i in parts]; job.append({"tasks": len(parts), "shuffled": 0}); return out
    def getNumPartitions(self):
        if any(s.aqe or s.before for g in self._shuffles() for s in g):
            with self.ctx._action("getNumPartitions"): self._ready()
        return self.n
    def _map(self, f, label="PythonRDD"): return RDD(self.ctx, [self], lambda i: f(i, self.iterator(i)), label=label)

    # transformations
    def mapPartitionsWithIndex(self, f, preservesPartitioning=False): return self._map(f)
    def mapPartitions(self, f, preservesPartitioning=False): return self._map(lambda i, it: f(it))
    def map(self, f, preservesPartitioning=False): return self._map(lambda i, it: map(f, it))
    def filter(self, f): return self._map(lambda i, it: filter(f, it))
    def flatMap(self, f, preservesPartitioning=False): return self._map(lambda i, it: itertools.chain.from_iterable(map(f, it)))
    def mapValues(self, f): return self.map(lambda kv: (kv[0], f(kv[1])))
    def flatMapValues(self, f): return self.flatMap(lambda kv: ((kv[0], x) for x in f(kv[1])))
    def keyBy(self, f): return self.map(lambda x: (f(x), x))
    def keys(self): return self.map(lambda x: x[0])
    def values(self): return self.map(lambda x: x[1])
    def glom(self): return self._map(lambda i, it: iter([list(it)]))
    def union(self, other):
        a, b = self, other
        def compute(i): return a.iterator(i) if i < a.n else b.iterator(i - a.n)
        return RDD(self.ctx, [a, b], compute, lambda: a.n + b.n, "UnionRDD")
    __add__ = union
    def cartesian(self, other):
        a, b = self, other; return RDD(self.ctx, [a, b], lambda i: ((x, y) for x in a.iterator(i // b.n) for y in b.iterator(i % b.n)), lambda: a.n * b.n, "CartesianRDD")
    def zip(self, other):
        a, b = self, other
        def compute(i):
            x, y = list(a.iterator(i)), list(b.iterator(i))
            if len(x) != len(y): raise err(PySparkValueError, "DIFFERENT_LENGTH", "Can only zip with RDD which has the same number of elements in each partition")
            return iter(zip(x, y))
        if a.getNumPartitions() != b.getNumPartitions(): raise err(PySparkValueError, "VALUE_OUT_OF_BOUNDS", "Can only zip with RDD which has the same number of partitions.")
        return RDD(self.ctx, [a, b], compute)
    def zipWithIndex(self):
        starts = [0]
        if self.getNumPartitions() > 1:
            with self.ctx._action("zipWithIndex (to count the rows of each partition)"): starts = [0, *itertools.accumulate(self._run(lambda it: sum(1 for _ in it))[:-1])]
        return self._map(lambda i, it: zip(it, itertools.count(starts[i])))
    def _shuffle(self, n, split, label="ShuffledRDD", aqe=None): return RDD(self.ctx, [self], None, n, label, split, aqe)
    def _reducers(self): return self.ctx.defaultParallelism if "spark.default.parallelism" in self.ctx._conf else self.getNumPartitions()
    def partitionBy(self, numPartitions=None, partitionFunc=portable_hash):
        n = numPartitions or self._reducers()
        def split(i, it):
            buckets = {}
            for kv in it: buckets.setdefault(partitionFunc(kv[0]) % n, []).append(kv)
            return ((t, kv) for t, kvs in buckets.items() for kv in kvs)
        return self._shuffle(n, split)
    def combineByKey(self, createCombiner, mergeValue, mergeCombiners, numPartitions=None, partitionFunc=portable_hash):
        def local(it):
            d = {}
            for k, v in it: d[k] = mergeValue(d[k], v) if k in d else createCombiner(v)
            return iter(d.items())
        def final(it):
            d = {}
            for k, v in it: d[k] = mergeCombiners(d[k], v) if k in d else v
            return iter(d.items())
        return self.mapPartitions(local).partitionBy(numPartitions or self._reducers(), partitionFunc).mapPartitions(final)
    def reduceByKey(self, func, numPartitions=None, partitionFunc=portable_hash): return self.combineByKey(lambda v: v, func, func, numPartitions, partitionFunc)
    def aggregateByKey(self, zeroValue, seqFunc, combFunc, numPartitions=None, partitionFunc=portable_hash):
        import copy; return self.combineByKey(lambda v: seqFunc(copy.deepcopy(zeroValue), v), seqFunc, combFunc, numPartitions, partitionFunc)
    def foldByKey(self, zeroValue, func, numPartitions=None, partitionFunc=portable_hash): return self.aggregateByKey(zeroValue, func, func, numPartitions, partitionFunc)
    def groupByKey(self, numPartitions=None, partitionFunc=portable_hash):
        return self.combineByKey(lambda v: [v], push, extend, numPartitions, partitionFunc).mapValues(ResultIterable)
    def groupBy(self, f, numPartitions=None, partitionFunc=portable_hash): return self.map(lambda x: (f(x), x)).groupByKey(numPartitions, partitionFunc)
    def distinct(self, numPartitions=None): return self.map(lambda x: (x, None)).reduceByKey(lambda a, b: a, numPartitions).map(lambda x: x[0])
    def cogroup(self, other, numPartitions=None): return self._cogroup(other, numPartitions).mapValues(lambda v: tuple(ResultIterable(x) for x in v))
    def _cogroup(self, other, n=None):
        both = self.mapValues(lambda v: (0, v)).union(other.mapValues(lambda v: (1, v)))
        def split(p):
            out = ([], [])
            for s, v in p: out[s].append(v)
            return out
        return both.combineByKey(lambda v: [v], push, extend, n or both._reducers()).mapValues(split)
    def _joined(self, other, n, f):
        return self._cogroup(other, n).flatMapValues(lambda v: f(*v))
    def join(self, other, numPartitions=None): return self._joined(other, numPartitions, lambda a, b: ((x, y) for x in a for y in b))
    def leftOuterJoin(self, other, numPartitions=None): return self._joined(other, numPartitions, lambda a, b: ((x, y) for x in a for y in b or [None]))
    def rightOuterJoin(self, other, numPartitions=None): return self._joined(other, numPartitions, lambda a, b: ((x, y) for x in a or [None] for y in b))
    def fullOuterJoin(self, other, numPartitions=None): return self._joined(other, numPartitions, lambda a, b: ((x, y) for x in a or [None] for y in b or [None]))
    def subtractByKey(self, other, numPartitions=None): return self._joined(other, numPartitions, lambda a, b: [] if b else a)
    def subtract(self, other, numPartitions=None): return self.map(lambda x: (x, True)).subtractByKey(other.map(lambda x: (x, True)), numPartitions).keys()
    def intersection(self, other): return self.map(lambda v: (v, None))._joined(other.map(lambda v: (v, None)), None, lambda a, b: [1] if a and b else []).keys()
    def sortByKey(self, ascending=True, numPartitions=None, keyfunc=lambda x: x):
        n = numPartitions or self._reducers(); srt = lambda it: iter(sorted(it, key=lambda kv: keyfunc(kv[0]), reverse=not ascending))
        if n == 1: return (self.coalesce(1) if self.getNumPartitions() > 1 else self).mapPartitions(srt)
        with self.ctx._action("sortByKey (Spark looks at a sample to choose the ranges)"):
            size = sum(self._run(lambda it: sum(1 for _ in it)))
            if not size: return self
            some = sorted((kv[0] for p in self.sample(False, min(n * 20.0 / size, 1.0), 1)._run() for kv in p), key=keyfunc)
        cuts = [keyfunc(some[len(some) * (i + 1) // n]) for i in range(n - 1)]
        return self.partitionBy(n, lambda k: bisect.bisect_left(cuts, keyfunc(k)) if ascending else n - 1 - bisect.bisect_left(cuts, keyfunc(k))).mapPartitions(srt)
    def sortBy(self, keyfunc, ascending=True, numPartitions=None): return self.keyBy(keyfunc).sortByKey(ascending, numPartitions).values()
    def repartitionAndSortWithinPartitions(self, numPartitions=None, partitionFunc=portable_hash, ascending=True, keyfunc=lambda x: x):
        return self.partitionBy(numPartitions, partitionFunc).mapPartitions(lambda it: iter(sorted(it, key=lambda kv: keyfunc(kv[0]), reverse=not ascending)))
    def sample(self, withReplacement, fraction=None, seed=None):
        if withReplacement: raise todo("sample with replacement")
        seed = random.randint(0, 2**31) if seed is None else seed
        def f(i, it):
            r = random.Random(seed ^ i)
            for _ in range(10): r.randint(0, 1)
            return (x for x in it if r.random() < fraction)
        return self._map(f)
    def coalesce(self, numPartitions, shuffle=False):
        if numPartitions <= 0: raise ValueError("Number of partitions must be positive.")
        if shuffle: return self._shuffle(numPartitions, spread_rows(numPartitions, 10))
        k = lambda: min(numPartitions, self.n)
        return RDD(self.ctx, [self], lambda i: itertools.chain.from_iterable(self.iterator(j) for j in range(i * self.n // k(), (i + 1) * self.n // k())), k, "CoalescedRDD")
    def repartition(self, numPartitions): return self.coalesce(numPartitions, True)

    # actions
    def _act(self, name, f=list, parts=None):
        with self.ctx._action(name): return self._run(f, parts)
    def collect(self): return [x for p in self._act("collect") for x in p]
    def toLocalIterator(self, prefetchPartitions=False): return iter(self.collect())
    def count(self): return sum(self._act("count", lambda it: sum(1 for _ in it)))
    def sum(self): return sum(self._act("sum", sum))
    def reduce(self, f):
        got = [x[0] for x in self._act("reduce", lambda it: (lambda a: [functools.reduce(f, a)] if a else [])(list(it))) if x]
        if not got: raise ValueError("Can not reduce() empty RDD")
        return functools.reduce(f, got)
    treeReduce = reduce
    def fold(self, zeroValue, op): return functools.reduce(op, self._act("fold", lambda it: functools.reduce(op, it, zeroValue)), zeroValue)
    def aggregate(self, zeroValue, seqOp, combOp):
        import copy; return functools.reduce(combOp, self._act("aggregate", lambda it: functools.reduce(seqOp, it, copy.deepcopy(zeroValue))), copy.deepcopy(zeroValue))
    def max(self, key=None): return self.reduce(lambda a, b: max(a, b, key=key))
    def min(self, key=None): return self.reduce(lambda a, b: min(a, b, key=key))
    def stats(self): return StatCounter(self._act("stats"))
    def mean(self): return self.stats().mean()
    def variance(self): return self.stats().variance()
    def stdev(self): return self.stats().stdev()
    def sampleStdev(self): return self.stats().sampleStdev()
    def take(self, num, _name="take"):
        """Looks at one partition first and at more only when it needs them, so it may run several small jobs."""
        out, done = [], 0
        with self.ctx._action(_name):
            if any(s.aqe or s.before for g in self._shuffles() for s in g): self.getNumPartitions()
            while len(out) < num and done < self.n:
                tries = 1 if not done else done * 4 if not out else min(max(int(1.5 * num * done / len(out)) - done, 1), done * 4)
                left = num - len(out)
                for p in self._run(lambda it: list(itertools.islice(it, left)), range(done, min(done + tries, self.n))): out += p
                done += tries
        return out[:num]
    def first(self):
        x = self.take(1, "first")
        if not x: raise ValueError("RDD is empty")
        return x[0]
    def isEmpty(self): return self.getNumPartitions() == 0 or not self.take(1, "isEmpty")
    def takeOrdered(self, num, key=None): return heapq.nsmallest(num, [x for p in self._act("takeOrdered", lambda it: heapq.nsmallest(num, it, key)) for x in p], key)
    def top(self, num, key=None): return heapq.nlargest(num, [x for p in self._act("top", lambda it: heapq.nlargest(num, it, key)) for x in p], key)
    def countByKey(self): return self.map(lambda x: x[0]).countByValue()
    def countByValue(self):
        import collections; d = collections.defaultdict(int)
        for x in self.collect(): d[x] += 1
        return d
    def collectAsMap(self): return dict(self.collect())
    def lookup(self, key): return [v for k, v in self.collect() if k == key]
    def foreach(self, f): self._act("foreach", lambda it: [f(x) for x in it] and None)
    def foreachPartition(self, f): self._act("foreachPartition", lambda it: f(it) and None)
    def cache(self): return self.persist()
    def persist(self, storageLevel=None):
        if self.store is None: self.store = {}
        self.is_cached = True; self.level = storageLevel or StorageLevel.MEMORY_ONLY; return self
    def unpersist(self, blocking=False): self.store = None; self.is_cached = False; return self
    def getStorageLevel(self): return self.level if self.is_cached else StorageLevel.NONE
    def setName(self, name): self._name = name; return self
    def name(self): return self._name
    context = property(lambda s: s.ctx)
    def saveAsTextFile(self, path, compressionCodecClass=None):
        if os.path.exists(path): raise err(PySparkException, None, f"Output directory {path} already exists")
        os.makedirs(path)
        for i, p in enumerate(self._act("saveAsTextFile")):
            with open(f"{path}/part-{i:05d}", "w") as f: f.writelines(f"{x}\n" for x in p)
        open(f"{path}/_SUCCESS", "w").close()
    def toDF(self, schema=None, sampleRatio=None): return self.ctx._spark.createDataFrame(self, schema)
    def toDebugString(self):
        """The steps in simple form, last step first. A line that starts with +- is a new stage: a shuffle lies between."""
        def walk(r, pre, mark):
            me = f"{r.label}[{r.id}]" + (" (cached)" if r.store is not None else ""); lines = [f"{pre}{mark}{me}"]; deep = pre + " " * (len(mark) if mark else 0)
            for p in r.parents: lines += walk(p, deep, f"+-({p.n}) ") if r.split else walk(p, deep, "")
            return lines
        self.getNumPartitions(); return "\n".join(walk(self, "", f"({self.n}) ")).encode()
    def __repr__(self): return f"{self.label}[{self.id}]"
    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        raise no_attr(f"rdd.{k}")

class ResultIterable:
    """The values of one key after groupByKey."""
    def __init__(self, data): self.data = data
    def __iter__(self): return iter(self.data)
    def __len__(self): return len(self.data)
class StatCounter:
    """count, mean, stdev, max and min of numbers, added up in the same order as PySpark does it."""
    def __init__(self, parts):
        self.v = [x for p in parts for x in p]; n = mu = m2 = 0.0
        for p in parts:
            k = m = q = 0.0
            for x in p: k += 1; d = x - m; m += d / k; q += d * (x - m)
            if not n: n, mu, m2 = k, m, q; continue
            if not k: continue
            d = m - mu; new = mu + d * k / (n + k) if k * 10 < n else m - d * n / (n + k) if n * 10 < k else (mu * n + m * k) / (n + k)
            m2 += q + d * d * n * k / (n + k); mu = new; n += k
        self.b = (n, mu, m2)
    def count(self): return int(self.b[0])
    def mean(self): return self.b[1]
    def sum(self): return self.b[0] * self.b[1]
    def max(self): return max(self.v)
    def min(self): return min(self.v)
    def variance(self): return self.b[2] / self.b[0] if self.b[0] else NAN
    def stdev(self): return math.sqrt(self.variance())
    def sampleVariance(self): return self.b[2] / (self.b[0] - 1) if self.b[0] > 1 else NAN
    def sampleStdev(self): return math.sqrt(self.sampleVariance())
    def __repr__(self): return f"(count: {self.count()}, mean: {self.mean()}, stdev: {self.stdev()}, max: {float(self.max())}, min: {float(self.min())})"

def row_bytes(r): return 8 + sum(8 + len(v) if isinstance(v, (str, bytes)) else 8 for v in r)
def merge_small(sizes, cores, small=1 << 20, target=64 << 20):
    """Adaptive execution joins small neighbouring shuffle partitions until they reach about 1 MB (at most 64 MB)."""
    goal = min(max(small, -(-sum(sizes) // cores)), target); out, size = [[]], 0
    for i, s in enumerate(sizes):
        if out[-1] and size + s > goal: out.append([]); size = 0
        out[-1].append(i); size += s
    return out
def spread_rows(n, batch=1):
    """Round robin from a start that depends on the partition number, as Spark does for repartition(n)."""
    def split(i, it):
        at = XORShift(i).below(n)
        for k, r in enumerate(it): yield (at + 1 + k // batch) % n, r
    return split

class StorageLevel:
    def __init__(self, useDisk, useMemory, useOffHeap, deserialized, replication=1): self.useDisk, self.useMemory, self.useOffHeap, self.deserialized, self.replication = useDisk, useMemory, useOffHeap, deserialized, replication
    def __repr__(self): return f"StorageLevel({self.useDisk}, {self.useMemory}, {self.useOffHeap}, {self.deserialized}, {self.replication})"
    def __str__(self): return " ".join([w for w, on in (("Disk", self.useDisk), ("Memory", self.useMemory), ("OffHeap", self.useOffHeap)) if on] + ["Deserialized" if self.deserialized else "Serialized", f"{self.replication}x Replicated"])
    def __eq__(self, o): return repr(self) == repr(o)
for _n, _a in {"NONE": (0, 0, 0, 0), "DISK_ONLY": (1, 0, 0, 0), "MEMORY_ONLY": (0, 1, 0, 0), "MEMORY_AND_DISK": (1, 1, 0, 0), "MEMORY_AND_DISK_DESER": (1, 1, 0, 1)}.items(): setattr(StorageLevel, _n, StorageLevel(*map(bool, _a)))

class Broadcast:
    def __init__(self, value): self.value = value
    def unpersist(self, blocking=False): pass
    def destroy(self, blocking=False): self.value = None
class Accumulator:
    def __init__(self, value): self.value = value
    def add(self, x): self.value += x
    def __iadd__(self, x): self.add(x); return self
    def __repr__(self): return f"Accumulator<id=0, value={self.value}>"

class SparkContext:
    def __init__(self, spark=None, conf=None):
        self._spark, self._conf, self._rdd_ids, self._depth = spark, conf if conf is not None else {}, itertools.count(0), 0
        self._log = {"action": None, "jobs": []}; m = re.fullmatch(r"local\[(\d+)\]", self._conf.get("spark.master", "")); self.defaultParallelism = int(self._conf.get("spark.default.parallelism", m[1] if m else 1 if self._conf.get("spark.master") == "local" else 2))
        self.version, self.master, self.appName, self.applicationId, self.uiWebUrl = "4.3.0", self._conf.get("spark.master", "local[2]"), self._conf.get("spark.app.name", "minispark"), "local-minispark", None
        self.defaultMinPartitions = min(self.defaultParallelism, 2)
    @staticmethod
    def getOrCreate(conf=None): return SparkSession.builder.getOrCreate().sparkContext
    def _job(self): j = []; self._log["jobs"].append(j); return j
    @contextlib.contextmanager
    def _action(self, name):
        if not self._depth: self._log = {"action": name, "jobs": []}
        self._depth += 1
        try: yield
        finally: self._depth -= 1
    def parallelize(self, c, numSlices=None):
        n = int(numSlices) if numSlices is not None else self.defaultParallelism
        if isinstance(c, range): parts = [c[int(i * len(c) / n):int((i + 1) * len(c) / n)] for i in range(n)]
        else:   # PySpark sends the list in batches, and cuts between batches
            c = list(c); b = max(1, min(len(c) // n, 1024)); bs = [c[i:i + b] for i in range(0, len(c), b)]
            parts = [[x for y in bs[i * len(bs) // n:(i + 1) * len(bs) // n] for x in y] for i in range(n)]
        return RDD(self, [], lambda i: iter(parts[i]), n, "ParallelCollectionRDD")
    def range(self, start, end=None, step=1, numSlices=None): return self.parallelize(range(0, start, step) if end is None else range(start, end, step), numSlices)
    def emptyRDD(self): return RDD(self, [], lambda i: iter(()), 0, "EmptyRDD")
    def textFile(self, name, minPartitions=None, use_unicode=True):
        files = data_files(name, all_files=True); parts = split_text(files, minPartitions or self.defaultMinPartitions); return RDD(self, [], lambda i: read_lines(*parts[i]), len(parts), f"{name} MapPartitionsRDD")
    def wholeTextFiles(self, path, minPartitions=None, use_unicode=True): return self.parallelize([("file:" + os.path.abspath(f), open(f).read()) for f in data_files(path, all_files=True)], minPartitions)
    def union(self, rdds): return functools.reduce(RDD.union, rdds)
    def broadcast(self, value): return Broadcast(value)
    def accumulator(self, value, accum_param=None): return Accumulator(value)
    def setLogLevel(self, level): pass
    def setJobDescription(self, value): pass
    def setCheckpointDir(self, d): raise todo("checkpoints")
    def stop(self): self._spark and self._spark.stop()
    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        raise no_attr(f"sparkContext.{k}")
def split_text(files, want):   # Hadoop cuts text files by size; a line belongs to the part where it starts
    total = sum(map(os.path.getsize, files)); goal = max(1, total // max(want, 1)); out = []
    for f in files:
        at, size = 0, os.path.getsize(f)
        while (size - at) / goal > 1.1: out.append((f, at, at + goal)); at += goal
        if size > at or not size: out.append((f, at, size))
    return out
def read_lines(path, a, b):
    with open(path, "rb") as f:
        if a: f.seek(a); f.readline()
        while f.tell() <= b:
            line = f.readline()
            if not line: return
            yield line.decode().rstrip("\n").rstrip("\r")

# ---------------------------------------------------------------- logical plans: what the DataFrame calls build. Nothing runs here.
class Node:
    """One step of a plan. op: scan project filter agg expand join hint sort limit union repart coalesce window gen sample alias cached."""
    def __init__(self, op, kids, out, amb=(), **kw):
        self.op, self.kids, self.out, self.cache = op, kids, out, None; self.__dict__.update(kw)
        self.amb = frozenset(amb).union(*(k.amb for k in kids))   # columns that exist twice after a self join
    def but(self, **kw): n = object.__new__(Node); n.__dict__.update(self.__dict__); n.__dict__.update(kw); return n
def renew(node, ids=None):
    """A copy of a plan with new column ids, for a table that is used twice. ids collects old id -> new id."""
    ids = {} if ids is None else ids
    def val(x):
        if isinstance(x, Attr):
            if x.id not in ids: ids[x.id] = next(_ids)
            return x.copy(id=ids[x.id])
        if isinstance(x, E): return x.map(lambda e: e.copy(val=val(e.val)) if e.op == "attr" else e)
        return type(x)(map(val, x)) if type(x) in (list, tuple) else x
    def go(n): return n.but(amb=frozenset(), kids=[go(k) for k in n.kids], **{k: val(v) for k, v in n.__dict__.items() if k not in ("kids", "amb", "cache", "sel", "rows")})
    return go(node)
def alias(node, name): return Node("alias", [node], [a.copy(qual=name) for a in node.out])
def rename(node, names):
    if len(names) != len(node.out): raise err(AnalysisException, "ASSIGNMENT_ARITY_MISMATCH", f"The number of columns or variables assigned or aliased: {len(names)} does not match the number of source expressions: {len(node.out)}.", "42802")
    return Node("project", [node], [Attr(n, a.dt, a.null) for n, a in zip(names, node.out)], exprs=[A(a) for a in node.out])
def schema_of(node): return StructType([StructField(a.name, a.dt, a.null) for a in node.out])
def scan(rows, schema, kind, **kw): return Node("scan", [], [Attr(f.name, f.dataType, f.nullable) for f in schema.fields], kind=kind, rows=rows, **kw)

def star(e, node):
    if not e.val: return [A(a) for a in node.out]
    q = e.val.strip("`").lower(); hit = [A(a) for a in node.out if (a.qual or "").lower() == q]
    if not hit:
        s = lookup(e.val, node.out)
        if not isinstance(s.dt, StructType): raise err(AnalysisException, "CANNOT_RESOLVE_STAR_EXPAND", f"Cannot resolve `{q}`.* given input columns. Please check that the specified table or struct exists and is accessible in the input columns.", "42704")
        hit = [E("alias", [x], f.name, x.dt, x.null) for f in s.dt.fields for x in [resolve_fn(fn(".", s, lit(f.name)))]]
    return hit
def named(r):   # the output column of a resolved expression
    return r.val if r.op == "attr" else Attr(out_name(r), r.dt, r.null)
def bare(r): return r.kids[0] if r.op == "alias" else r
def find_aggs(e):
    if e.op == "agg": return [e]
    k = e.kids if e.op != "win" else e.kids[0].kids + e.kids[1:]
    return [a for x in k for a in find_aggs(x)]
def outside_windows(e):
    yield e
    for k in (e.kids if e.op != "win" else e.kids[1:]): yield from outside_windows(k)
def with_aliases(e, attrs, known):   # SELECT a + 1 AS b, b * 2: a later column may use an earlier alias; so may HAVING
    names = {a.name.lower() for a in attrs} | {(a.qual or "").lower() for a in attrs}
    return e.map(lambda x: known[x.val.strip("`").lower()] if x.op == "col" and x.val.strip("`").lower() in known and split_name(x.val)[0].lower() not in names else x) if known else e

def select(node, es, keys=None, sets=None, having=None):
    """SELECT: stars, aggregates, window functions, explode and plain expressions, for the DataFrame API and for SQL."""
    rs, known = [], {}
    for e in es:
        if e.op == "star": rs += star(e, node); continue
        if e.op == "alias" and isinstance(e.val, list) and e.kids[0].op != "gen":
            if len(e.val) != 1: raise err(AnalysisException, "MULTI_ALIAS_WITHOUT_GENERATOR", f"Multi part aliasing ({', '.join(e.val)}) is not supported with {nm(e.kids[0])} as it is not a generator function.", "42K0E")
            e = e.copy(val=e.val[0])
        r = resolve(with_aliases(e, node.out, known), node.out, node.amb)
        rs.append(E("alias", [r], split_name(e.val)[-1], r.dt, r.null) if e.op == "col" and r.op == "fn" else r)   # "s.x" is called x, col("s")["x"] is called s.x
        if e.op == "alias" and isinstance(e.val, str): known[e.val.lower()] = with_aliases(e.kids[0], node.out, known)
    gens = [r for r in rs if bare(r).op == "gen"]
    if any(x.op == "gen" for r in rs for k in bare(r).kids for x in k.walk()): raise err(AnalysisException, "UNSUPPORTED_GENERATOR.NESTED_IN_EXPRESSIONS", "The generator is not supported: nested in expressions.", "42K0E")
    for g in gens:
        names = g.val if g.op == "alias" else None; new = generate(node, bare(g), [names] if isinstance(names, str) else names); i = rs.index(g)
        rs[i:i + 1] = [A(a) for a in new.out[len(node.out):]]; node = new
    if any(x.op == "fn" and x.val in WIN_SIGS for r in rs for x in outside_windows(r)): raise err(AnalysisException, "WINDOW_FUNCTION_WITHOUT_OVER_CLAUSE", "A window function requires an OVER clause.", "42601")
    outs = [named(r) for r in rs]; was = [r.op for r in rs]; rs = [bare(r) for r in rs]; more = []
    if having is not None:
        h = resolve(with_aliases(having, node.out, known), node.out, node.amb)
        if h.dt != BOOL: raise mismatch("FILTER_NOT_BOOLEAN", nm(h), f'Filter expression "{nm(h)}" of type "{h.dt.simpleString().upper()}" is not a boolean.')
        more = [h]
    if keys is not None or any(find_aggs(r) for r in rs + more):
        if gens: raise todo("explode together with an aggregate", "Use two steps.")
        node, rs = aggregate(node, [resolve(k, node.out, node.amb) for k in keys or []], rs + more, sets, keys is not None)
        if more: node = filter_plain(node, rs.pop())
    elif more: raise todo("HAVING without GROUP BY")
    if any(r.has("win") for r in rs): node, rs = windows(node, rs, outs)
    outs = [r.val.copy(name=o.name) if r.op == "attr" and (w == "attr" or o.id == r.val.id) else o for o, r, w in zip(outs, rs, was)]
    return Node("project", [node], outs, exprs=rs)

def aggregate(node, keys, rs, sets=None, grouped=True):
    for k in keys:
        if find_aggs(k): raise err(AnalysisException, "GROUP_BY_AGGREGATE", f"Aggregate functions are not allowed in GROUP BY, but found {nm(k)}.", "42903")
        norm(k.dt)
    keys = [bare(k) for k in keys]; pairs = [(named(k), k) for k in keys]; gid = None
    if sets:
        news = [Attr(a.name, a.dt, True) for a, _ in pairs]; gid = Attr("spark_grouping_id", LONG, False); n = len(keys)
        masks = [(1 << n - i) - 1 for i in range(n, -1, -1)] if sets == "rollup" else range(1 << n)   # bit = 1: this key is left out
        node = Node("expand", [node], node.out + news + [gid], masks=list(masks), keys=keys); pairs = [(a, A(a)) for a in news + [gid]]
    known = {k.key(): a for (a, _), k in zip(pairs, keys)}; found = {}
    def rw(e):
        if e.key() in known: a = known[e.key()]; return A(a)
        if e.op == "agg":
            if e.key() not in found: found[e.key()] = (Attr(nm(e), e.dt, e.null), e)
            return A(found[e.key()][0])
        if e.op == "win": f = e.kids[0]; return e.copy(kids=[f.copy(kids=[rw(k) for k in f.kids])] + [rw(k) for k in e.kids[1:]])
        if e.op == "fn" and e.val in ("grouping_id", "grouping"):
            if not gid: raise err(AnalysisException, "UNSUPPORTED_GROUPING_EXPRESSION", "grouping()/grouping_id() can only be used with GroupingSets/Cube/Rollup.", "42K0E")
            if e.val == "grouping_id": return A(gid)
            at = len(keys) - 1 - [k.key() for k in keys].index(e.kids[0].key()); return e.copy(kids=[A(gid)], fn=lambda v: v >> at & 1)
        if e.op == "attr":
            if not grouped: raise err(AnalysisException, "MISSING_GROUP_BY", "The query does not include a GROUP BY clause. Add GROUP BY or turn it into the window functions using OVER clauses.", "42803")
            raise err(AnalysisException, "MISSING_AGGREGATION", f'The non-aggregating expression "{e.val.name}" is based on columns which are not participating in the GROUP BY clause.\nAdd the columns or the expression to the GROUP BY, aggregate the expression, or use "any_value({e.val.name})" if you do not care which of the values within a group is returned.', "42803")
        k = [rw(k) for k in e.kids]; return e.copy(kids=k, null=e.null or bool(sets) and e.val not in ("coalesce", "isnull", "isnotnull", "<=>") and any(x.null for x in k))   # rollup makes the keys nullable
    rs = [rw(r) for r in rs]
    return Node("agg", [node], [a for a, _ in pairs] + [a for a, _ in found.values()], keys=[k for _, k in pairs], aggs=[e for _, e in found.values()]), rs

def windows(node, rs, outs):
    found = {}
    def rw(e, name=None):
        if e.op != "win": return e.copy(kids=[rw(k) for k in e.kids])
        if any(k.has("win") for k in e.kids): raise err(AnalysisException, "NESTED_WINDOW_FUNCTION", "It is not allowed to use a window function inside another window function. Please use the inner window function in a sub-query.")
        np, no, _ = e.val; spec = tuple(k.key() for k in e.kids[1:]) + (np,); g = found.setdefault(spec, {})
        if e.key() not in g: g[e.key()] = (name or Attr("_we", e.dt, e.null), e)
        return A(g[e.key()][0])
    rs = [rw(r, o) for r, o in zip(rs, outs)]
    for g in found.values(): node = Node("window", [node], node.out + [a for a, _ in g.values()], new=[a for a, _ in g.values()], wins=[e for _, e in g.values()])
    return node, rs
def generate(node, g, names=None, qual=None):
    t = g.kids[0].dt; outer = g.val.endswith("_outer")
    if isinstance(t, ArrayType): cols = [("col", t.elementType, t.containsNull)]
    elif isinstance(t, MapType): cols = [("key", t.keyType, False), ("value", t.valueType, t.valueContainsNull)]
    else: raise mismatch("UNEXPECTED_INPUT_TYPE", nm(g), f'The first parameter requires the ("ARRAY" or "MAP") type, however "{nm(g.kids[0])}" has the type "{t.simpleString().upper()}".')
    if g.val.startswith("pos"): cols = [("pos", INT, False)] + cols
    if names and len(names) != len(cols): raise err(AnalysisException, "UDTF_ALIAS_NUMBER_MISMATCH", f"The number of aliases supplied in the AS clause does not match the number of columns output by the UDTF. Expected {len(cols)} aliases, but got {', '.join(names)}.", "42802")
    new = [Attr(n, ty, nul or outer, qual=qual) for (_, ty, nul), n in zip(cols, names or [c[0] for c in cols])]
    return Node("gen", [node], node.out + new, gen=g, new=new)

def check_bool(c):
    if c.dt == NUL: c = cast(c, BOOL)
    if c.dt != BOOL: raise mismatch("FILTER_NOT_BOOLEAN", nm(c), f'Filter expression "{nm(c)}" of type "{c.dt.simpleString().upper()}" is not a boolean.')
    return c
def filter_plain(node, c): return Node("filter", [node], node.out, conds=[check_bool(c)])
def filter_node(node, e):
    if find_aggs(e): raise err(AnalysisException, "INVALID_WHERE_CONDITION", f'The WHERE condition "{nm(e)}" contains invalid expressions: {", ".join(nm(a) for a in find_aggs(e))}. Rewrite the query to avoid window functions, aggregate functions, and generator functions in the WHERE clause.', "42903")
    if e.has("win"): raise err(AnalysisException, "_LEGACY_ERROR_TEMP_1034", "It is not allowed to use window functions inside WHERE clause")
    return reach(node, [e], lambda n, r: filter_plain(n, r[0]))
def reach(node, es, build):
    """Resolve es on this plan. df.select('a').orderBy('b') also works, as in Spark: b is kept until the step is done."""
    try: return build(node, [resolve(e, node.out, node.amb) for e in es])
    except AnalysisException as x:
        if not (x.getCondition() or "").startswith(("UNRESOLVED_COLUMN", "MISSING_ATTRIBUTES")): raise
        want = {k.val.id for e in es for k in e.walk() if k.op == "attr"}; cols = {split_name(k.val)[0].lower() for e in es for k in e.walk() if k.op == "col"} | {split_name(k.val)[-1].lower() for e in es for k in e.walk() if k.op == "col"}
        def more(n):
            if n.op in ("filter", "sort", "alias"): k = more(n.kids[0]); return k and n.but(kids=[k], out=n.out + k.out[len(n.kids[0].out):])
            if n.op != "project": return None
            names = {a.name.lower() for a in n.out}; ids = {a.id for a in n.out}
            add = [a for a in n.kids[0].out if a.id not in ids and (a.id in want or a.name.lower() in cols and a.name.lower() not in names)]
            return n.but(out=n.out + add, exprs=n.exprs + [A(a) for a in add]) if add else None
        wide = more(node)
        if not wide: raise
        try: rs = [resolve(e, wide.out, node.amb) for e in es]
        except AnalysisException: raise x from None
        return Node("project", [build(wide, rs)], node.out, exprs=[A(a) for a in node.out])
def sort_node(node, es, sel=None, whole=True):
    es = [e if e.op == "sort" else E("sort", [e], (True, True)) for e in es]
    def build(n, rs):
        for r in rs: skey(r.dt)
        if any(r.has("win") for r in rs): raise todo("a window function in ORDER BY", "Add the column first.")
        return Node("sort", [n], n.out, orders=rs, whole=whole)
    if not sel: return reach(node, es, build)
    names = {a.name.lower() for a in node.out}   # SQL: ORDER BY may use columns and aggregates that are not in the SELECT list
    def ok(e):
        try: return not find_aggs(e) and bool(resolve(e, node.out))
        except AnalysisException: return False
    if all(ok(e) for e in es): return build(node, [resolve(e, node.out) for e in es])
    alias_ = {c.val.lower(): c.kids[0] for c in sel["cols"] if c.op == "alias" and isinstance(c.val, str)}
    extra = [E("alias", [e.kids[0].map(lambda x: alias_[x.val.lower()] if x.op == "col" and x.val.lower() in alias_ else x)], f"_sort{i}") for i, e in enumerate(es)]
    wide = select(sel["node"], sel["cols"] + extra, sel["keys"], sel["sets"], sel["having"]); k = len(node.out)
    return Node("project", [build(wide, [e.copy(kids=[A(a)], dt=a.dt) for e, a in zip(es, wide.out[k:])])], wide.out[:k], exprs=[A(a) for a in wide.out[:k]])
def limit(node, n):
    if isinstance(n, bool) or not isinstance(n, int): raise not_type("num", "int", n)
    if n < 0: raise err(AnalysisException, "INVALID_LIMIT_LIKE_EXPRESSION.IS_NEGATIVE", f'The limit like expression "{n}" is invalid. The limit expression must be equal to or greater than 0, but got {n}.', "42K0E")
    return Node("limit", [node], node.out, n=n)
def distinct(node):
    for a in node.out: norm(a.dt)
    return Node("agg", [node], node.out, keys=[A(a) for a in node.out], aggs=[])
def union(nodes):
    a = nodes[0]
    for b in nodes[1:]:
        if len(b.out) != len(a.out): raise err(AnalysisException, "NUM_COLUMNS_MISMATCH", f"UNION can only be performed on inputs with the same number of columns, but the first input has {len(a.out)} columns and the second input has {len(b.out)} columns.", "42826")
    types = []
    for i in range(len(a.out)):
        t = functools.reduce(lambda x, y: x and widest(x, y), [n.out[i].dt for n in nodes])
        if t is None: raise err(AnalysisException, "INCOMPATIBLE_COLUMN_TYPE", f'UNION can only be performed on tables with compatible column types. Column {i + 1} has the types {" and ".join(chr(34) + n.out[i].dt.simpleString().upper() + chr(34) for n in nodes)}.', "42825")
        types.append(t)
    kids = [n if [x.dt for x in n.out] == types else Node("project", [n], [x if x.dt == t else Attr(x.name, t, x.null) for x, t in zip(n.out, types)], exprs=[cast(A(x), t) for x, t in zip(n.out, types)]) for n in nodes]
    return Node("union", kids, [Attr(x.name, t, any(n.out[i].null for n in kids), kids[0].out[i].id) for i, (x, t) in enumerate(zip(a.out, types))])
def set_op(a, b, keep):
    if len(a.out) != len(b.out): raise err(AnalysisException, "NUM_COLUMNS_MISMATCH", f"{'INTERSECT' if keep else 'EXCEPT'} can only be performed on inputs with the same number of columns, but the first input has {len(a.out)} columns and the second input has {len(b.out)} columns.", "42826")
    b = renew(b); return distinct(Node("join", [a, b], a.out, how="semi" if keep else "anti", conds=[resolve_fn(fn("<=>", A(x), A(y))) for x, y in zip(a.out, b.out)]))
HOW = {"inner": "inner", "cross": "cross", "left": "left", "leftouter": "left", "right": "right", "rightouter": "right", "outer": "full", "full": "full", "fullouter": "full", "semi": "semi", "leftsemi": "semi", "anti": "anti", "leftanti": "anti"}
def join(a, b, how="inner", on=None):
    how = HOW.get(how.lower().replace("_", "")) or throw(err(AnalysisException, "UNSUPPORTED_JOIN_TYPE", f"Unsupported join type '{how}'. Supported join types include: {', '.join(repr(x) for x in HOW)}.", "0A000"))
    both = {x.id for x in a.out} & {x.id for x in b.out}; ids = {}
    if both: b = renew(b, ids)
    using = isinstance(on, list); cond = []
    if using:
        def side(n, name, which):
            try: return lookup(name, n.out)
            except AnalysisException as x:
                if x.getCondition() == "AMBIGUOUS_REFERENCE": raise
                raise err(AnalysisException, "UNRESOLVED_USING_COLUMN_FOR_JOIN", f"USING column `{name}` cannot be resolved on the {which} side of the join. The {which}-side columns: [{', '.join(f'`{c.name}`' for c in n.out)}].", "42703") from None
        ks = [(side(a, f"`{n}`" if "`" not in n and "." in n else n, "left"), side(b, n, "right")) for n in on]; cond = [resolve_fn(fn("=", x, y)) for x, y in ks]
    elif on is not None:
        def twin(e):   # df.join(df2, df.id == df2.id) with df2 made from df: Spark reads it as left.id = right.id
            k = e.kids
            if e.op == "fn" and e.val in ("=", "<=>") and all(x.op == "attr" for x in k) and k[0].val.id == k[1].val.id and k[0].val.id in both: return e.copy(kids=[k[0].copy(strict=False), k[1].copy(val=k[1].val.copy(id=ids[k[1].val.id]))])
            return e
        c = resolve(on.map(twin), a.out + b.out, both | a.amb | b.amb)
        if find_aggs(c) or c.has("win"): raise err(AnalysisException, "INVALID_JOIN_CONDITION", "Aggregates and window functions are not allowed in a join condition.")
        if c.dt != BOOL: raise err(AnalysisException, "JOIN_CONDITION_IS_NOT_BOOLEAN_TYPE", f'The join condition "{nm(c)}" has the invalid type "{c.dt.simpleString().upper()}", expected "BOOLEAN".', "42K0E")
        cond = conjuncts(c)
    left = [x.copy(null=x.null or how in ("right", "full")) for x in a.out]; right = [x.copy(null=x.null or how in ("left", "full")) for x in b.out]
    j = Node("join", [a, b], left if how in ("semi", "anti") else left + right, both, how=how, conds=cond)
    if not using: return j
    find = lambda x, side: next(o for o in side if o.id == x.val.id); hidden = {x.val.id for p in ks for x in p}; keys = []
    for x, y in ks:
        l = find(x, left)
        if how == "right": keys.append((find(y, right), A(find(y, right))))
        elif how == "full": e = resolve_fn(fn("coalesce", A(l), A(find(y, right)))); keys.append((Attr(l.name, e.dt, e.null), e))
        else: keys.append((l, A(l)))
    rest = [(x, A(x)) for x in j.out if x.id not in hidden]; return Node("project", [j], [x for x, _ in keys + rest], exprs=[e for _, e in keys + rest])

# ---------------------------------------------------------------- the optimiser: the few Catalyst rules that students see in explain()
def subst(e, m): return e.map(lambda x: m[x.val.id] if x.op == "attr" and x.val.id in m else x)
CHEAP = lambda e: e.op in ("attr", "lit")
RANDOM = lambda e: e.has("udf") or any(x.op == "fn" and x.val in PER_PARTITION for x in e.walk())
STRICT_OPS = {"=", "<", "<=", ">", ">=", "+", "-", "*", "/", "%", "like", "rlike", "startswith", "endswith", "contains", "isnotnull"}
def never_null(cs):
    """Columns that a filter would drop when they are NULL; Spark adds isnotnull() for them."""
    out = {}
    def go(e):
        if e.op == "attr": out.setdefault(e.val.id, e.val)
        elif e.op == "cast" or e.op == "fn" and e.val in STRICT_OPS: [go(k) for k in e.kids]
        elif e.op == "fn" and e.val == "in": go(e.kids[0])
        elif e.op == "fn" and e.val == "not" and e.kids[0].op == "fn" and e.kids[0].val in STRICT_OPS - {"isnotnull"}: go(e.kids[0])
    for c in cs:
        for x in conjuncts(c):
            if x.op == "fn" and x.val != "isnull": go(x)
    return out
def with_filter(node, conds):
    if not conds: return node
    said = {x.kids[0].val.id for c in conds for x in conjuncts(c) if x.op == "fn" and x.val == "isnotnull" and x.kids[0].op == "attr"}; nullable = {a.id for a in node.out if a.null}
    add = [resolve_fn(fn("isnotnull", A(a))) for i, a in never_null(conds).items() if i in nullable and i not in said] if not any(RANDOM(c) for c in conds) else []
    conds = ([all_of(add)] if add else []) + conds
    seen = {}; [seen.setdefault(c.key(), c) for c in conds]
    return Node("filter", [node], node.out, conds=list(seen.values()))
def fold(e):   # work on constants once, before the rows are read
    def f(x):
        if x.op == "alias": return x.kids[0]
        if x.op == "fn" and x.val == "between": return x.copy(val="and")
        if x.op == "fn" and x.val == "like" and len(x.kids) == 2 and x.kids[1].op == "lit" and x.kids[1].val and not re.search(r"[\\_]|[^%]%+[^%]", x.kids[1].val):   # LIKE 'a%' is a simple prefix test
            p = x.kids[1].val; w = p.strip("%"); name = {(0, 0): "=", (0, 1): "startswith", (1, 0): "endswith", (1, 1): "contains"}[p[0] == "%", p[-1] == "%"]
            if w: return resolve_fn(fn(name, x.kids[0], lit(w)))
        if x.op in ("fn", "cast") and x.kids and all(k.op == "lit" for k in x.kids) and x.val not in PER_PARTITION and x.dt and not isinstance(x.dt, (ArrayType, MapType, StructType)) and not any(isinstance(k.dt, IntervalType) for k in x.kids):
            try: return lit(compiled(x, {})(()), x.dt)
            except PySparkException: return x
        return x
    return e.map(f)
def push_down(node, conds):
    """Move filters down, towards the data."""
    op, kids = node.op, node.kids
    if node.cache: return with_filter(Node("cached", [], node.out, rel=node.cache, at=list(range(len(node.out)))), conds)
    if op == "filter": below = [fold(c) for c in node.conds]; return push_down(kids[0], [all_of([all_of(below), all_of(conds)])] if conds else below)
    if op == "alias": return push_down(kids[0], conds)
    if op == "project":
        ex = [fold(e) for e in node.exprs]; m = {a.id: e for a, e in zip(node.out, ex)}
        k = kids[0]
        if k.op == "filter" and k.kids[0].op == "agg" and not k.kids[0].cache and not k.cache:   # HAVING: Spark filters on the finished columns when they are in the SELECT list
            back = {e.val.id: A(a) for a, e in zip(node.out, ex) if e.op == "attr"}
            if refs(k.conds) <= set(back): return push_down(Node("filter", [node.but(kids=k.kids)], node.out, conds=[subst(c, back) for c in k.conds]), conds)
        if k.op == "agg" and not k.cache and conds:
            keys_ = {a.id for a in k.out[:len(k.keys)]}; parts = [x for c in conds for x in conjuncts(c)]; low = [c for c in parts if c.refs() and refs([subst(c, m)]) <= keys_ and not RANDOM(subst(c, m))]
            return with_filter(node.but(exprs=ex, kids=[push_down(k, [subst(c, m) for c in low])]), [c for c in parts if c not in low])
        if any(RANDOM(e) for e in ex): return with_filter(node.but(exprs=ex, kids=[push_down(kids[0], [])]), conds)
        return node.but(exprs=ex, kids=[push_down(kids[0], [subst(c, m) for c in conds])])
    parts = [x for c in conds for x in conjuncts(c)]
    def by(ids): return [c for c in parts if c.refs() <= ids and c.refs() and not RANDOM(c)]
    if op == "join":
        a, b = kids; L, R_ = ({x.id for x in k.out} for k in kids); how = node.how; on = [fold(c) for c in node.conds]
        down_l = by(L) if how in ("inner", "cross", "left", "semi", "anti") else []; down_r = by(R_) if how in ("inner", "cross", "right") else []
        up = [c for c in parts if c not in down_l and c not in down_r]
        if how in ("inner", "cross"): on += [c for c in up if not RANDOM(c)]; up = [c for c in up if RANDOM(c)]
        only = lambda ids: [c for c in on if c.refs() and c.refs() <= ids and not RANDOM(c)]
        on_l = only(L) if how in ("inner", "cross", "right", "semi") else []; on_r = only(R_) if how in ("inner", "cross", "left", "semi", "anti") else []
        on = [c for c in on if c not in on_l and c not in on_r]; must = never_null(on)
        guard = lambda k, ids: [resolve_fn(fn("isnotnull", A(x))) for i, x in must.items() if i in ids and next(y for y in k.out if y.id == i).null]
        gl = guard(a, L) if how in ("inner", "cross", "right", "semi") else []; gr = guard(b, R_) if how in ("inner", "cross", "left", "semi", "anti") else []
        return with_filter(node.but(conds=on, how="inner" if how == "cross" and on else how, kids=[push_down(a, down_l + on_l + gl), push_down(b, down_r + on_r + gr)]), up)
    if op == "agg" and any(k.op not in ("attr", "lit") for k in node.keys):   # GROUP BY an expression: compute it first
        ks = [fold(k) for k in node.keys]; new = [k.val if k.op == "attr" else Attr("_groupingexpression", k.dt, k.null) for k in ks]; mid = Node("project", kids, kids[0].out + [a for a, k in zip(new, ks) if k.op != "attr"], exprs=[A(a) for a in kids[0].out] + [k for k in ks if k.op != "attr"])
        g = node.but(kids=[mid], keys=[A(a) for a in new], out=new + node.out[len(ks):]); return push_down(Node("project", [g], node.out, exprs=[A(a) for a in g.out]), conds)
    if op == "agg" and node.keys:
        m = {a.id: k for a, k in zip(node.out, node.keys)}; down = by(set(m)); return with_filter(node.but(keys=[fold(k) for k in node.keys], aggs=[fold(e) for e in node.aggs], kids=[push_down(kids[0], [subst(c, m) for c in down])]), [c for c in parts if c not in down])
    if op == "agg": node = node.but(aggs=[fold(e) for e in node.aggs])
    if op == "window":
        same = [set(k.val.id for k in w.kids[1:1 + w.val[0]] if k.op == "attr") for w in node.wins]; down = by(set.intersection(*same)); return with_filter(node.but(kids=[push_down(kids[0], down)]), [c for c in parts if c not in down])
    if op == "gen": down = by({a.id for a in kids[0].out}); return with_filter(node.but(kids=[push_down(kids[0], down)]), [c for c in parts if c not in down])
    if op == "union": return node.but(kids=[push_down(k, [subst(c, {a.id: A(x) for a, x in zip(node.out, k.out)}) for c in conds]) for k in kids])
    if op in ("sort", "repart", "hint") and not any(RANDOM(c) for c in conds): return node.but(kids=[push_down(kids[0], conds)])
    return with_filter(node.but(kids=[push_down(k, []) for k in kids]), conds)
def refs(es): return set().union(*(e.refs() for e in es)) if es else set()
def prune(node, need):
    """Keep only the columns that a later step uses, and join neighbouring projections into one."""
    op, kids = node.op, node.kids
    if op == "project":
        keep = [(a, e) for a, e in zip(node.out, node.exprs) if a.id in need]; kid = prune(kids[0], refs([e for _, e in keep])); out, ex = [a for a, _ in keep], [e for _, e in keep]
        if kid.op == "project":
            m = {a.id: e for a, e in zip(kid.out, kid.exprs)}; uses = [x.val.id for e in ex for x in e.walk() if x.op == "attr"]
            if all(CHEAP(m[i]) or uses.count(i) < 2 and not RANDOM(m[i]) for i in set(uses)): return tidy(node.but(kids=kid.kids, out=out, exprs=[subst(e, m) for e in ex]))
        return tidy(node.but(kids=[kid], out=out, exprs=ex))
    if op == "cached": keep = [i for i, a in enumerate(node.out) if a.id in need]; return node.but(out=[node.out[i] for i in keep], at=[node.at[i] for i in keep])
    if op == "scan" and node.kind == "file": return node.but(out=[a for a in node.out if a.id in need])
    if op == "filter": k = prune(kids[0], need | refs(node.conds)); return node.but(kids=[k], out=k.out)
    def cut(k, want):
        k = prune(k, want); out = [a for a in k.out if a.id in want]
        return k if len(out) == len(k.out) else prune(Node("project", [k], out, exprs=[A(a) for a in out]), want)
    if op == "agg":
        aggs_ = [(a, e) for a, e in zip(node.out[len(node.keys):], node.aggs) if a.id in need]; return node.but(kids=[cut(kids[0], refs(node.keys + [e for _, e in aggs_]))], out=node.out[:len(node.keys)] + [a for a, _ in aggs_], aggs=[e for _, e in aggs_])
    if op == "join":
        want = need | refs(node.conds); ks = [cut(k, want) for k in kids]; have = {a.id for k in ks for a in k.out}; return node.but(kids=ks, out=[a for a in node.out if a.id in have])
    if op == "union":
        at = [i for i, a in enumerate(node.out) if a.id in need]; return node.but(out=[node.out[i] for i in at], kids=[cut_to(k, [k.out[i] for i in at], prune) for k in kids])
    if op in ("window", "gen", "expand"):
        mine = {a.id for a in node.out[len(kids[0].out):]}; inner = refs(node.wins if op == "window" else node.gen.kids if op == "gen" else node.keys)
        if op == "window":
            some = [(a, w) for a, w in zip(node.new, node.wins) if a.id in need]
            if not some: return prune(kids[0], need)
            node = node.but(new=[a for a, _ in some], wins=[w for _, w in some]); inner = refs(node.wins); mine = {a.id for a in node.new}
        k = cut(kids[0], (need | inner) - mine); new = node.new if op != "expand" else node.out[len(kids[0].out):]; return node.but(kids=[k], out=[a for a in k.out if op != "gen" or a.id in need] + list(new))
    if op in ("sort", "limit", "repart", "coalesce", "sample", "hint"):
        k = cut(kids[0], need | refs(getattr(node, "orders", []) + getattr(node, "keys", []))); return node.but(kids=[k], out=k.out)
    return node.but(kids=[prune(k, {a.id for a in k.out}) for k in kids])
def cut_to(k, want, prune):
    k2 = prune(k, {a.id for a in want}); return k2 if [a.id for a in k2.out] == [a.id for a in want] else prune(Node("project", [k2], want, exprs=[A(a) for a in want]), {a.id for a in want})
def tidy(p):   # a projection that changes nothing is not needed
    k = p.kids[0]; return k.but(out=[a for a in p.out]) if [a.id for a in p.out] == [a.id for a in k.out] and all(e.op == "attr" and e.val.id == a.id for a, e in zip(p.out, p.exprs)) and k.op != "agg" else p
def optimise(node):
    out = node.out; n = prune(push_down(node, []), {a.id for a in out})
    return n if [a.id for a in n.out] == [a.id for a in out] else Node("project", [n], out, exprs=[A(a) for a in out])

WIDTH = {"string": 20, "int": 4, "date": 4, "boolean": 1, "smallint": 2, "tinyint": 1, "float": 4, "binary": 100}
def width(attrs): return 8 + sum(WIDTH.get(a.dt.name, 8 if not is_dec(a.dt) or a.dt.precision <= 18 else 16) for a in attrs)
def size_of(node):
    """Spark's guess of the size in bytes, which decides about broadcast joins. Data from createDataFrame(list) has no known size."""
    op, k = node.op, node.kids
    if op == "scan": return {"rdd": math.inf, "one": 1}.get(node.kind) or (sum(map(os.path.getsize, node.files)) * width(node.out) / width(node.full) if node.kind == "file" else len(node.rows) * (8 if node.kind == "range" else width(node.out)) or 1)
    if op == "cached": return node.rel.size()
    if op == "limit": return min(node.n * width(node.out) or 1, size_of(k[0]))
    if op == "union": return sum(map(size_of, k))
    if op == "join": return size_of(k[0]) if node.how in ("semi", "anti") else size_of(k[0]) * size_of(k[1])
    if op == "agg" and not node.keys: return width(node.out)
    return size_of(k[0]) * (width(node.out) / width(k[0].out) if op in ("project", "agg", "window") else len(node.masks) if op == "expand" else 1)

# ---------------------------------------------------------------- physical plans: the text of explain() and the RDD that really runs
def key_text(ks, outs):   # grouping keys of the first step: Spark makes NaN and -0.0 equal there
    def one(k, a):
        t = f"knownfloatingpointnormalized(normalizenanandzero({nm(k, True)}))" if is_flt(k.dt) else nm(k, True)
        return t if t == str(a) else f"{t} AS {a}"
    return ", ".join(map(one, ks, outs))
class P:
    """One physical step. run() makes its RDD; part and order say how the rows are spread and sorted, so that a second shuffle or sort can be left out."""
    def __init__(self, label, kids, out, run, part=None, order=()): self.label, self.kids, self.out, self.run, self.part, self.order = label, kids, out, run, part, order; self.top = None
    def text(self, pre="", mark=""):
        deep = pre + {"": "", "+- ": "   ", ":- ": ":  "}[mark] + "   " * self.label.startswith("InMemory")
        return f"{pre}{mark}{self.label}\n" + "".join(k.text(deep, ":- " if i < len(self.kids) - 1 else "+- ") for i, k in enumerate(self.kids))
    def shuffles(self): return "Exchange" in self.label or any(k.shuffles() for k in self.kids)
ex = lambda es, sep=", ": sep.join(nm(e, True) for e in es)
class Planner:
    def __init__(self, spark, cached=False):
        c = spark.conf.get; self.ctx = spark.sparkContext; self.n = int(c("spark.sql.shuffle.partitions")); self.aqe = c("spark.sql.adaptive.enabled") == "true"
        self.merge = self.aqe and not cached and c("spark.sql.adaptive.coalescePartitions.enabled") == "true"; self.small = byte_size(c("spark.sql.autoBroadcastJoinThreshold")); self.prefer_smj = c("spark.sql.join.preferSortMergeJoin") == "true"
    def whole(self, n, top=False): p = self.plan(n, top); self.adaptive = self.aqe and p.shuffles(); return p
    def rows(self, p, f, label, out, part=None, order=()):   # a step inside one partition: f(partition number) -> function of an iterator
        def run():
            k = p.run(); return k._map(lambda i, it: f(i)(it), "MapPartitionsRDD")
        return P(label, [p], out, run, part, order)
    def plan(self, n, top=False):
        if top and n.op == "limit":
            k = n.kids[0]; cols = None
            if k.op == "project" and k.kids[0].op == "sort" and k.kids[0].whole and not any(RANDOM(e) for e in k.exprs): cols, k = k, k.kids[0]
            if k.op == "sort" and k.whole: return self.top_n(n, k, cols)
            p = self.plan(n.kids[0]); r = self.limit(n, p, f"CollectLimit {n.n}"); r.top = lambda: p.run().take(n.n, "collect"); return r
        return getattr(self, "p_" + n.op)(n)
    # leaves
    def p_scan(self, n):
        cols = ",".join(map(str, n.out)); rows, ctx = n.rows, self.ctx
        if n.kind == "rdd": return P(f"Scan ExistingRDD[{cols}]", [], n.out, lambda: rows)
        if n.kind == "range": a, b, s, k = rows.start, rows.stop, rows.step, n.slices; return P(f"Range ({a}, {b}, step={s}, splits={k})", [], n.out, lambda: ctx.parallelize(rows, k).map(lambda x: (x,)), ("range", (frozenset([n.out[0].id]),), k), (nm(E("sort", [A(n.out[0])], (s > 0, s > 0)), True),))
        if n.kind == "file": return file_scan(self, n, [])
        if n.kind == "one": return P("Scan OneRowRelation[]", [], n.out, lambda: RDD(ctx, [], lambda i: iter(rows), 1))
        k = min(max(len(rows), 1), ctx.defaultParallelism); p = P("LocalTableScan " + ("<empty>, " if not rows else "") + f"[{', '.join(map(str, n.out))}]", [], n.out, lambda: RDD(ctx, [], lambda i: iter(rows[i * len(rows) // k:(i + 1) * len(rows) // k]), k)); p.top = lambda: list(rows); return p
    def p_cached(self, n):
        def run(): x = r.rdd().map(lambda t: tuple([t[i] for i in n.at])); x.table = r.rdd() if self.adaptive else None; return x
        r = n.rel; inner = P("InMemoryRelation [" + ", ".join(map(str, r.out)) + f"], StorageLevel({'disk, ' * r.level.useDisk}{'memory, ' * r.level.useMemory}{'deserialized, ' * r.level.deserialized}1 replicas)", [r.plan()], r.out, None)
        return P(f"InMemoryTableScan [{', '.join(a.name for a in n.out)}]", [inner], n.out, run)
    # rows inside a partition
    def p_project(self, n):
        k = n.kids[0]
        if k.op == "agg": return self.p_agg(k, n)
        p = self.python(self.plan(k), n.exprs); names = {}
        for a, e in zip(n.out, n.exprs):
            if e.op == "attr": names.setdefault(e.val.id, set()).add(a.id)
        part = p.part and (p.part if p.part[0] == "single" else (p.part[0], tuple(frozenset(y for x in s for y in names.get(x, ())) for s in p.part[1]), p.part[2])); part = part if not part or part[0] == "single" or all(part[1]) else None
        keep = tuple(itertools.takewhile(lambda o: any(o.startswith(f"{a} ") for a in n.out), p.order))
        return self.rows(p, lambda i: functools.partial(map, mk_row(n.exprs, p.out, i)), "Project" if not n.out else f"Project [{', '.join(str(e.val) if e.op == 'attr' and e.val.id == a.id else f'{nm(e, True)} AS {a}' for a, e in zip(n.out, n.exprs))}]", n.out, part, keep)
    def python(self, p, es):   # Spark runs Python UDFs in a step of their own
        u = [x for e in es for x in e.walk() if x.op == "udf"]
        return P(f"ArrowEvalPython [{ex(u)}]", [p], p.out, p.run, p.part, p.order) if u else p
    def p_filter(self, n):
        k = n.kids[0]
        if k.op == "scan" and k.kind == "file":
            p = file_scan(self, k, n.conds); parts = {a.id for a in k.full[len(k.full) - len(k.pcols):]}; left = [x for c in n.conds for x in conjuncts(c) if not x.refs() or not x.refs() <= parts]
            if not left: return p
            n = n.but(conds=left)
        else: p = self.python(self.plan(k), n.conds)
        c = all_of(n.conds)
        def f(i):
            t = mk_row([c], p.out, i); return lambda it: (r for r in it if t(r)[0])
        return self.rows(p, f, f"Filter {nm(c, True)}", n.out, p.part, p.order)
    def p_gen(self, n):
        p = self.plan(n.kids[0]); g = n.gen; pos, outer = g.val.startswith("pos"), g.val.endswith("_outer"); k = len(n.new); keep = n.out[:-k]; pick = mk_row([A(a) for a in keep], p.out) if keep else lambda r: ()
        def f(i):
            get = mk_row(g.kids, p.out, i)
            def go(it):
                for r in it:
                    v = get(r)[0]; r = pick(r)
                    if not v:
                        if outer: yield r + (None,) * k
                        continue
                    for j, x in enumerate(v.items() if isinstance(v, dict) else v): yield r + ((j,) if pos else ()) + (x if isinstance(v, dict) else (x,))
            return go
        return self.rows(p, f, f"Generate {g.val.replace('_outer', '')}({ex(g.kids)}), {f"[{', '.join(map(str, keep))}], " if keep else ''}{str(outer).lower()}, [{', '.join(map(str, n.new))}]", n.out)
    def p_expand(self, n):
        p = self.plan(n.kids[0]); m = len(n.keys)
        def f(i):
            get = mk_row(n.keys, p.out, i)
            def go(it):
                for r in it:
                    k = get(r)
                    for mask in n.masks: yield r + tuple(None if mask >> (m - 1 - j) & 1 else x for j, x in enumerate(k)) + (mask,)
            return go
        sets = ", ".join("[" + ", ".join(["null" if mask >> (m - 1 - j) & 1 else nm(e, True) for j, e in enumerate(n.keys)] + [str(mask)]) + "]" for mask in n.masks)
        return self.rows(p, f, f"Expand [{sets}], [{', '.join(map(str, n.out[-m - 1:]))}]", n.out)
    def p_sample(self, n):
        p = self.plan(n.kids[0])
        if n.sorted_: order = [E("sort", [A(a)], (True, True)) for a in p.out if not isinstance(a.dt, MapType)]; p = self.sorted(p, order)
        def f(i):
            r = XORShift(n.seed + i); return lambda it: (x for x in it if n.lo <= r.double() < n.hi)
        return self.rows(p, f, f"Sample {n.lo}, {n.hi}, false, {n.seed}", n.out)
    def p_hint(self, n): return self.plan(n.kids[0])
    def p_union(self, n):
        ps = [self.plan(k) for k in n.kids]; return P("Union", ps, n.out, lambda: functools.reduce(RDD.union, [p.run() for p in ps]))
    def p_coalesce(self, n): p = self.plan(n.kids[0]); return P(f"Coalesce {n.n}", [p], n.out, lambda: p.run().coalesce(n.n), ("single",) if n.n == 1 else None)
    # shuffles
    def exchange(self, p, keys, n, why="ENSURE_REQUIREMENTS", num=False):
        """Hash exchange: a row goes to partition murmur3(keys) modulo n. Without keys all rows go to one partition."""
        aqe = self.merge and not num
        if not keys: return P(f"Exchange SinglePartition, {why}", [p], p.out, lambda: p.run()._shuffle(1, lambda i, it: ((0, r) for r in it), aqe=self.aqe or None), ("single",))
        ts = [k.dt for k in keys]
        def split(i, it):
            get = mk_row(keys, p.out, i)
            for r in it:
                h = 42
                for v, t in zip(get(r), ts): h = murmur(v, t, h)
                yield signed(h, 32) % n, r
        ids = tuple(frozenset([k.val.id]) for k in keys) if all(k.op == "attr" for k in keys) else None
        return P(f"Exchange hashpartitioning({ex(keys)}, {n}), {why}", [p], p.out, lambda: p.run()._shuffle(n, split, aqe=aqe if self.aqe else None), ids and ("hash", ids, n))
    def clustered(self, p, keys):
        """Bring rows with equal keys together, but only if they are not together already."""
        if p.part and (p.part == ("single",) or keys and p.part[0] in ("hash", "range") and all(any(k.op == "attr" and k.val.id in s for k in keys) for s in p.part[1])): return p
        return self.exchange(p, keys, self.n)
    def p_repart(self, n):
        p = self.plan(n.kids[0]); why = "REPARTITION_BY_NUM" if n.num else "REPARTITION_BY_COL"; k = n.n or self.n
        if n.how == "range": return self.ranges(p, n.keys, k, why, bool(n.num))
        if n.keys: return self.exchange(p, n.keys, k, why, bool(n.num))
        if k == 1: return self.exchange(p, None, 1, why)
        return P(f"Exchange RoundRobinPartitioning({k}), {why}", [p], n.out, lambda: p.run()._shuffle(k, spread_rows(k), aqe=False if self.aqe else None))
    def ranges(self, p, orders, n, why="ENSURE_REQUIREMENTS", num=False):
        """Range exchange: the first partition gets the smallest keys, and so on. Spark first runs a small job that looks at a sample."""
        def run():
            k = p.run(); key = sort_key(orders, p.out); cuts = []
            def before():
                if n < 2: return 1
                rows = sorted((key(r) for part in k._run() for r in part)); m = min(n, len(rows)); step = len(rows) / max(m, 1); cum, at = 0, step   # ponytail: every key instead of a sample; Spark also takes all keys when data is small
                for x in rows:
                    cum += 1
                    if cum >= at and len(cuts) < m - 1 and (not cuts or x > cuts[-1]): cuts.append(x); at += step
                return len(cuts) + 1
            s = k._shuffle(n, lambda i, it: ((bisect.bisect_left(cuts, key(r)), r) for r in it), aqe=(self.merge and not num) if self.aqe else None); s.before = before; return s
        ids = tuple(frozenset([o.kids[0].val.id]) for o in orders) if all(o.kids[0].op == "attr" for o in orders) else None
        return P(f"Exchange rangepartitioning({ex(orders)}, {n}), {why}", [p], p.out, run, ids and ("range", ids, n))
    def sorted(self, p, orders, whole="false"):
        want = tuple(nm(o, True) for o in orders)
        if not want or p.order[:len(want)] == want: return p
        def f(i): key = sort_key(orders, p.out); return lambda it: iter(sorted(it, key=key))
        return self.rows(p, f, f"Sort [{ex(orders)}], {whole}, 0", p.out, p.part, want)
    def p_sort(self, n):
        p = self.plan(n.kids[0]); orders = [fold(o) for o in n.orders]
        if not n.whole: return self.sorted(p, orders)
        if p.part and p.part[0] == "range" and p.order[:len(orders)] == tuple(nm(o, True) for o in orders) and len(p.part[1]) == 1: return p   # spark.range is in order already
        return self.sorted(p if p.part == ("single",) else self.ranges(p, orders, self.n), orders, "true")
    def limit(self, n, p, label=None):
        cut = lambda q, l: self.rows(q, lambda i: lambda it: itertools.islice(it, n.n), l, n.out, q.part, q.order)
        if label: q = P("", [p], n.out, None); inner = cut(self.exchange(cut(p, ""), None, 1), ""); return P(label, [p], n.out, inner.run, ("single",))
        if p.part == ("single",): return cut(p, f"GlobalLimit {n.n}")
        return cut(self.exchange(cut(p, f"LocalLimit {n.n}"), None, 1), f"GlobalLimit {n.n}")
    def p_limit(self, n):
        k = n.kids[0]; cols = None
        if k.op == "project" and k.kids[0].op == "sort" and k.kids[0].whole: cols, k = k, k.kids[0]
        return self.top_n(n, k, cols) if k.op == "sort" and k.whole else self.limit(n, self.plan(n.kids[0]))
    def top_n(self, n, s, cols):
        """ORDER BY with LIMIT: every partition keeps only its first n rows, so no full sort and no full shuffle is needed."""
        p = self.plan(s.kids[0]); orders = [fold(o) for o in s.orders]; key = sort_key(orders, p.out); best = lambda it: sorted(it, key=key)[:n.n]
        proj = functools.partial(map, mk_row(cols.exprs, p.out)) if cols else lambda it: it; out = cols.out if cols else p.out
        show = f"TakeOrderedAndProject(limit={n.n}, orderBy=[{','.join(nm(o, True) for o in orders)}], output=[{','.join(str(e.val) if e.op == 'attr' and e.val.id == a.id else nm(e, True) + ' AS ' + str(a) for a, e in (zip(cols.out, cols.exprs) if cols else ((a, A(a)) for a in p.out)))}])"
        def run(): return p.run()._map(lambda i, it: iter(best(it)))._shuffle(1, lambda i, it: ((0, r) for r in it))._map(lambda i, it: proj(best(it)))
        r = P(show, [p], out, run, ("single",))
        def top():
            with self.ctx._action("collect"): return list(proj(best([r for part in p.run()._run(best) for r in part])))
        r.top = top; return r
    # aggregates
    def p_agg(self, n, proj=None):
        """GROUP BY: a partial result in every partition, a shuffle by key, then the final result. Between the steps a row is (key, buffers)."""
        p = self.plan(n.kids[0]); keys, nk = n.keys, len(n.keys); kout = n.out[:nk]; ka = [A(a) for a in kout]; out = proj.out if proj else n.out
        plain, dist = [e for e in n.aggs if not e.val[1]], [e for e in n.aggs if e.val[1]]; es = plain + dist; at = [next(j for j, x in enumerate(es) if x is e) for e in n.aggs]
        kind = "ObjectHashAggregate" if any(e.val[0] in OBJECT_AGGS for e in es) else "SortAggregate" if any(is_text(x.dt) for e in es if e.val[0] not in ("count", "pivotfirst") for x in e.kids[:1]) else "HashAggregate"
        asc = lambda ks: [E("sort", [k], (True, True)) for k in ks]; names = lambda es, pre="": ", ".join(pre + nm(e, True) for e in es)
        def line(q, ks, fs, f, out=kout, part=None, first=None):
            return self.rows(q, f, f"{kind}({'key' if kind == 'SortAggregate' else 'keys'}=[{key_text(ks, first) if first else ex(ks)}], functions=[{fs}])", out, part or q.part)
        def by_key(q, ks):   # a SortAggregate wants its pairs in key order
            if kind != "SortAggregate" or not ks: return q
            sk = pair_key(ks); return self.rows(q, lambda i: lambda it: iter(sorted(it, key=lambda r: sk(r[0]))), f"Sort [{ex(asc(ks))}], false, 0", q.out, q.part)
        def exchange(q, ks):
            q2 = self.exchange(P("", [], [k.val for k in ks], lambda: q.run()._map(lambda i, it: (r[0] + (r[1],) for r in it), "MapPartitionsRDD")), ks, self.n if ks else 1)
            return P(q2.label, [q], q.out, lambda: q2.run()._map(lambda i, it: ((r[:-1], r[-1]) for r in it), "MapPartitionsRDD"), q2.part)
        def from_rows(ks, es):
            def f(i):
                get = mk_row(ks, p.out, i) if ks else lambda r: (); ns = [norm(k.dt) for k in ks]; parts = [agg_run(e, idx_of(p.out), i) for e in es]; steps = [x[1] for x in parts]
                key = get if not any(ns) else lambda r: tuple([g(v) if g else v for g, v in zip(ns, get(r))])
                def add(h, r):
                    for j, step in enumerate(steps): h[j] = step(h[j], r)
                return lambda it: grouped(it, parts, key, add, not ks)
            return f
        def merging(parts):
            def add(h, r):
                for j, x in enumerate(parts): h[j] = x[2](h[j], r[1][j])
            return add
        def final(parts):
            res = mk_row(proj.exprs, n.out) if proj else lambda r: r
            return lambda i: lambda it: (res(tuple(k) + tuple([parts[j][3](b[j]) for j in at])) for k, b in grouped(it, parts, operator.itemgetter(0), merging(parts), not keys))
        src = self.sorted(p, asc(keys)) if kind == "SortAggregate" else p; runs = [agg_run(e, idx_of(p.out)) for e in es]
        if dist and len({tuple(str(k.key()) for k in e.kids) for e in dist}) == 1 and not any(e.val[2] for e in es):
            # Spark first removes duplicates with a shuffle on (keys, value) and then counts after a second shuffle on the keys
            vals = dist[0].kids; va = [k.val if k.op == "attr" else Attr(nm(k), k.dt, k.null) for k in vals]; vk = [A(a) for a in va]; both = kout + va; dd = [e.copy(kids=vk) for e in dist]
            first = line(p, keys + vals, names(plain, "partial_"), from_rows(keys + vals, plain), both, None, both)
            again = line(exchange(first, ka + vk), ka + vk, names(plain, "merge_"), lambda i: lambda it: grouped(it, runs[:len(plain)], operator.itemgetter(0), merging(runs[:len(plain)])), both)
            runs = runs[:len(plain)] + [agg_run(e, idx_of(both)) for e in dd]
            def add(h, r):
                for j, x in enumerate(runs): h[j] = x[2](h[j], r[1][j]) if j < len(plain) else x[1](h[j], r[0])
            half = line(again, ka, ", ".join(filter(None, [names(plain, "merge_"), names(dd, "partial_")])), lambda i: lambda it: grouped(it, runs, lambda r: r[0][:nk], add, not keys))
            last = exchange(half, ka); return line(by_key(last, ka), ka, names(plain + dd), final(runs), out, last.part)
        together = self.clustered(p, keys) is p; a = line(src, keys, names(es, "partial_"), from_rows(keys, es), kout, None, kout); b = src if together else exchange(a, ka); part = b.part
        if part and part[0] != "single" and proj: part = (part[0], tuple(frozenset(o.id for o, e in zip(proj.out, proj.exprs) if e.op == "attr" and e.val.id in s) for s in part[1]), part[2]); part = part if all(part[1]) else None
        if together: return line(src, keys, names(es), lambda i: lambda it: final(runs)(i)(from_rows(keys, es)(i)(it)), out, part, kout)   # one step is enough
        return line(by_key(b, ka), ka, names(es), final(runs), out, part)
    # windows
    def p_window(self, n):
        w = n.wins[0]; np, no, _ = w.val; pk, ok = w.kids[1:1 + np], w.kids[1 + np:]; p = self.python(self.plan(n.kids[0]), n.wins)
        p = self.sorted(self.clustered(p, pk), [E("sort", [k], (True, True)) for k in pk] + ok)
        def f(i):
            get = mk_row(pk, p.out, i) if pk else lambda r: (); ns = [norm(k.dt) or (lambda v: v) for k in pk]; order = sort_key(ok, p.out) if ok else lambda r: 0; idx = idx_of(p.out)
            def go(it):
                for _, g in itertools.groupby(it, lambda r: tuple([h(v) for h, v in zip(ns, get(r))])):
                    g = list(g); new = [window_values(e, g, idx, order, i) for e in n.wins]; yield from (r + x for r, x in zip(g, zip(*new)))
            return go
        return self.rows(p, f, f"Window [{', '.join(f'{nm(e, True)} AS {a}' for a, e in zip(n.new, n.wins))}]{f', [{ex(pk)}]' * bool(pk)}{f', [{ex(ok)}]' * bool(ok)}", n.out, p.part, p.order)
    # joins
    def p_join(self, n):
        a, b = n.kids; how = n.how; L, R_ = {x.id for x in a.out}, {x.id for x in b.out}; lk, rk, safe, rest = [], [], [], []
        for c in n.conds:
            k = c.kids
            if c.op == "fn" and c.val in ("=", "<=>") and not RANDOM(c) and all(x.refs() for x in k):
                if k[0].refs() <= L and k[1].refs() <= R_: lk.append(k[0]); rk.append(k[1]); safe.append(c.val == "<=>"); continue
                if k[1].refs() <= L and k[0].refs() <= R_: lk.append(k[1]); rk.append(k[0]); safe.append(c.val == "<=>"); continue
            rest.append(c)
        ha, hb = hint_of(a), hint_of(b); sa, sb = size_of(a), size_of(b); pa, pb = self.plan(a), self.plan(b); kind = {"inner": "Inner", "cross": "Cross" if lk else "Inner", "left": "LeftOuter", "right": "RightOuter", "full": "FullOuter", "semi": "LeftSemi", "anti": "LeftAnti"}[how]
        can_l, can_r = how in ("inner", "cross", "right"), how in ("inner", "cross", "left", "semi", "anti"); cond = f", {nm(all_of(rest), True)}" if rest else ""; out = n.out
        def side(want_l, want_r): return None if not (want_l or want_r) else ("Left" if want_l and (not want_r or sa < sb) else "Right")
        def match(lrows, rrows, i, build):   # joins two lists of rows of one partition
            return join_rows(lrows, rrows, mk_row(lk, pa.out, i) if lk else None, mk_row(rk, pb.out, i) if rk else None, [norm(k.dt) for k in lk], safe, mk_row([all_of(rest)], pa.out + pb.out, i) if rest else None, how, len(pa.out), len(pb.out), build)
        def broadcast(where, label, mode):
            big, small = (pb, pa) if where == "Left" else (pa, pb)
            def run():
                g, s = big.run(), small.run(); box = []; swap = where == "Left"
                need_all = how == "full" or how == ("left" if swap else "right") or swap and how in ("semi", "anti")
                def rows():
                    if not box: box.append([r for part in s._run() for r in part])
                    return box[0]
                def one(i, it): return match(rows(), list(it), i, where) if swap else match(list(it), rows(), i, where)
                if need_all:   # ponytail: an outer side that is broadcast is joined in one task; Spark uses two passes
                    g = g.coalesce(1) if g.getNumPartitions() != 1 else g
                return g._map(one, "MapPartitionsRDD")
            x = P("BroadcastExchange " + mode, [small], small.out, None); return P(label, [x, big] if where == "Left" else [big, x], out, run, big.part if lk else None)
        if lk:
            hinted = side(ha == "broadcast" and can_l, hb == "broadcast" and can_r); where = hinted
            merge_hint = "merge" in (ha, hb); hash_hint = side(ha == "shuffle_hash" and how != "left" and how not in ("semi", "anti"), hb == "shuffle_hash" and how != "right")
            if not where and not merge_hint and not hash_hint: where = side(can_l and sa <= self.small, can_r and sb <= self.small)
            keys_ = f"[{ex(lk)}], [{ex(rk)}], {kind}"
            if where: return broadcast(where, f"BroadcastHashJoin {keys_}, Build{where}{cond}, false, false", hashed(lk if where == "Left" else rk, pa if where == "Left" else pb))
            def ok(p, ks): return p.part and p.part[0] == "hash" and len(p.part[1]) == len(ks) and all(k.op == "attr" and k.val.id in s for k, s in zip(ks, p.part[1]))
            if pa.part == pb.part == ("single",): pass
            else:
                oa, ob = ok(pa, lk), ok(pb, rk); num = pa.part[2] if oa else pb.part[2] if ob else self.n
                if oa and ob and pa.part[2] != pb.part[2]: num = max(pa.part[2], pb.part[2]); oa, ob = pa.part[2] == num, pb.part[2] == num
                pa = pa if oa else self.exchange(pa, lk, num); pb = pb if ob else self.exchange(pb, rk, num)
            asc = lambda ks: [E("sort", [k], (True, True)) for k in ks]
            if not hash_hint: pa, pb = self.sorted(pa, asc(lk)), self.sorted(pb, asc(rk))
            def run():
                x, y = pa.run(), pb.run(); return RDD(self.ctx, [x, y], lambda i: match(list(x.iterator(i)), list(y.iterator(i)), i, hash_hint), lambda: x.n, "ZippedPartitionsRDD")
            part = None if how == "full" or not all(k.op == "attr" for k in lk + rk) else ("hash", tuple(frozenset(({l.val.id} if how != "right" else set()) | ({r.val.id} if how in ("inner", "cross", "right") else set())) for l, r in zip(lk, rk)), num if pa.part != ("single",) else 1)
            order = () if how == "full" or hash_hint else tuple(nm(o, True) for o in asc(rk if how == "right" else lk))
            return P(f"ShuffledHashJoin {keys_}, Build{hash_hint}{cond}" if hash_hint else f"SortMergeJoin {keys_}{cond}", [pa, pb], out, run, part, order)
        where = side(ha == "broadcast" and how != "left", hb == "broadcast" and how != "right") or side(can_l and sa <= self.small, can_r and sb <= self.small)
        if not where and how in ("inner", "cross"):
            def run():
                x, y = pa.run(), pb.run(); return RDD(self.ctx, [x, y], lambda i: match(list(x.iterator(i // y.n)), list(y.iterator(i % y.n)), i, None), lambda: x.n * y.n, "CartesianRDD")
            return P("CartesianProduct" + cond[1:], [pa, pb], out, run)
        where = where or ("Left" if how == "right" else "Right" if how in ("left", "semi", "anti") else "Left" if sa < sb else "Right")
        return broadcast(where, f"BroadcastNestedLoopJoin Build{where}, {kind}{cond}", "IdentityBroadcastMode")
def hashed(ks, p):   # the build side of a broadcast hash join, in Spark's words
    at = {a.id: i for i, a in enumerate(p.out)}; sure = p.label.startswith("Filter isnotnull")
    return f"HashedRelationBroadcastMode(List({', '.join(f'input[{at[k.val.id]}, {k.dt.simpleString()}, {str(k.null and not sure).lower()}]' if k.op == 'attr' else nm(k, True) for k in ks)}),false)"
def is_text(t): return isinstance(t, (StringType, BinaryType, ArrayType, StructType))
def hint_of(n): return n.name if n.op == "hint" else hint_of(n.kids[0]) if n.op in ("project", "filter") and n.kids else None
def idx_of(attrs): return {a.id: i for i, a in reversed(list(enumerate(attrs)))}
OBJECT_AGGS = {"collect_list", "collect_set", "array_agg", "percentile_approx", "approx_percentile", "percentile", "median"}
def grouped(it, parts, key, add, always=False):
    """(key, buffers) for every group, in the order in which the groups are first seen. Without keys there is always one group."""
    d = {}
    for r in it:
        k = key(r); h = d.get(k)
        if h is None: h = d[k] = [x[0]() for x in parts]
        add(h, r)
    if always and not d: d[()] = [x[0]() for x in parts]
    return iter(d.items())
def pair_key(ks):
    fs = [skey(k.dt) for k in ks]; return lambda k: [(0, 0) if v is None else (1, f(v)) for f, v in zip(fs, k)]
class Down:   # turns the order round, for DESC
    __slots__ = ("v",)
    def __init__(self, v): self.v = v
    def __lt__(self, o): return o.v < self.v
    def __eq__(self, o): return self.v == o.v
def sort_key(orders, attrs):
    idx = idx_of(attrs); fs = [(compiled(o.kids[0], idx), skey(o.dt), *o.val) for o in orders]
    def key(r):
        out = []
        for f, k, asc, first in fs:
            v = f(r); out.append((0 if first else 2, 0) if v is None else (1, k(v) if asc else Down(k(v))))
        return out
    return key
def join_rows(left, right, lkey, rkey, norms, safe, test, how, nl, nr, build):
    """Join two lists of rows. Without keys every pair is tried. A NULL key never matches, except for <=>."""
    def key(get, r):
        k = get(r)
        if any(v is None and not s for v, s in zip(k, safe)): return None
        return tuple([g(v) if g else v for g, v in zip(norms, k)])
    table = {}
    if rkey:
        for j, r in enumerate(right):
            k = key(rkey, r)
            if k is not None: table.setdefault(k, []).append(j)
    every = range(len(right)); used = set(); pads = []
    def pairs():
        for l in left:
            hits = table.get(key(lkey, l), ()) if lkey else every
            if test: hits = [j for j in hits if test(l + right[j])[0]]
            yield l, hits
    if how == "semi": return iter([l for l, h in pairs() if h])
    if how == "anti": return iter([l for l, h in pairs() if not h])
    if how in ("inner", "cross") and build != "Left": return iter([l + right[j] for l, h in pairs() for j in h])
    if how == "left": return iter([x for l, h in pairs() for x in ([l + right[j] for j in h] or [l + (None,) * nr])])
    if how == "full":
        out = []
        for l, h in pairs(): used.update(h); out += [l + right[j] for j in h] or [l + (None,) * nr]
        return iter(out + [(None,) * nl + r for j, r in enumerate(right) if j not in used])
    by = {}   # right join, or the left side is broadcast: go through the right rows in their order
    for l, h in pairs():
        for j in h: by.setdefault(j, []).append(l)
    return iter([l + r for j, r in enumerate(right) for l in by.get(j) or ([(None,) * nl] if how == "right" else [])])
class Cache:
    """What df.cache() keeps: the plan, and after the first action the rows."""
    def __init__(self, spark, node, level): self.spark, self.node, self.out, self._rdd, self.level = spark, node.but(cache=None), node.out, None, level
    def plan(self): return Planner(self.spark, True).whole(optimise(self.node))
    def rdd(self):
        if self._rdd is None: self._rdd = self.plan().run().map(lambda r: r).persist()
        return self._rdd
    def size(self): return sum(row_bytes(r) for p in self._rdd.store.values() for r in p) or 1 if self._rdd is not None and self._rdd._full() else size_of(optimise(self.node))
def byte_size(s):
    m = re.fullmatch(r"\s*(-?\d+)\s*([kmgt]?)b?\s*", str(s).lower())
    if not m: raise err(IllegalArgumentException, "INVALID_CONF_VALUE.TYPE_MISMATCH", f"The value '{s}' is not a size in bytes.", "22022")
    return int(m[1]) * 1024 ** " kmgt".index(m[2] or " ")

# ---------------------------------------------------------------- Column and pyspark.sql.functions
def to_lit(v):
    if isinstance(v, Column): return v.e
    if hasattr(v, "item") and not isinstance(v, (str, bytes)): t = {"int64": LONG, "int32": INT, "int16": TYPES["short"], "int8": TYPES["byte"], "float32": FLOAT}.get(type(v).__name__); return lit(v.item(), t)
    if isinstance(v, (list, tuple)): return fn("array", *map(to_lit, v))
    return lit(v)
def to_e(c, arg="col"):
    if isinstance(c, Column): return c.e
    if isinstance(c, str): return E("star") if c == "*" else E("star", val=c[:-2]) if c.endswith(".*") else E("col", val=c)
    raise not_type(arg, "Column or str", c)
def show_e(e):   # how a Column prints itself: Column<'>(id, 1)'>
    k = [show_e(x) for x in e.kids]; v = e.val
    if e.op == "lit": return f"'{v}'" if isinstance(v, str) else nm(e)
    if e.op == "attr": return v.name
    if e.op in ("col", "star"): return nm(e)
    if e.op == "fn": return f"{({'not': '!', 'isnull': 'isNull', 'isnotnull': 'isNotNull', '!=': '!'}).get(v, v)}({', '.join(k) if v != '!=' else '=(' + ', '.join(k) + ')'})"
    if e.op == "win": np, no, fr = v; return f"{k[0]} OVER (" + " ".join(["PARTITION BY " + ", ".join(k[1:1 + np])] * bool(np) + ["ORDER BY " + ", ".join(k[1 + np:])] * bool(no) + ([f"{fr[0]} BETWEEN {bound(fr[1])}{' PRECEDING' * (fr[1] is None)} AND {bound(fr[2])}{' FOLLOWING' * (fr[2] is None)}"] if fr else [])) + ")"
    if e.op == "agg": return f"{v[0]}({', '.join(k)})"
    if e.op == "cast": return f"CAST({k[0]} AS {v[0].simpleString().upper()})"
    if e.op == "case": return "CASE" + "".join(f" WHEN {a} THEN {b}" for a, b in zip(k[::2], k[1::2])) + (f" ELSE {k[-1]}" if len(k) % 2 else "") + " END"
    if e.op == "alias": return f"{k[0]} AS {v if isinstance(v, str) else '(' + ', '.join(v) + ')'}"
    return f"{k[0]} {'ASC' if v[0] else 'DESC'} NULLS {'FIRST' if v[1] else 'LAST'}" if e.op == "sort" else f"{v if isinstance(v, str) else v[0]}({', '.join(k)})"
def _bin(op, swap=False): return lambda s, o: Column(fn(op, to_lit(o), s.e) if swap else fn(op, s.e, to_lit(o)))
class Column:
    """An expression about columns. It holds no data."""
    def __init__(self, e, text=None): self.__dict__.update(e=e, _text=text)
    for _n, _o in {"add": "+", "sub": "-", "mul": "*", "truediv": "/", "mod": "%"}.items(): locals()[f"__{_n}__"] = _bin(_o); locals()[f"__r{_n}__"] = _bin(_o, True)
    for _n, _o in {"eq": "=", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=", "and": "and", "or": "or", "rand": "and", "ror": "or"}.items(): locals()[f"__{_n}__"] = _bin(_o)
    __hash__ = None
    __pow__ = _bin("power"); __rpow__ = _bin("power", True); eqNullSafe = _bin("<=>"); bitwiseAND = _bin("&"); bitwiseOR = _bin("|"); bitwiseXOR = _bin("^")
    contains = _bin("contains"); startswith = _bin("startswith"); endswith = _bin("endswith"); like = _bin("like"); rlike = _bin("rlike"); ilike = _bin("ilike")
    def __neg__(self): return Column(fn("negative", self.e))
    def __invert__(self): return Column(fn("not", self.e))
    def isNull(self): return Column(fn("isnull", self.e))
    def isNotNull(self): return Column(fn("isnotnull", self.e))
    def isNaN(self): return Column(fn("isnan", self.e))
    def isin(self, *cols):
        if len(cols) == 1 and isinstance(cols[0], (list, set, tuple)): cols = cols[0]
        if not cols: return Column(lit(False))
        return Column(fn("in", self.e, *map(to_lit, cols)))
    def between(self, lowerBound, upperBound): return (self >= lowerBound) & (self <= upperBound)
    def substr(self, startPos, length):
        if type(startPos) is not type(length): raise err(PySparkTypeError, "NOT_SAME_TYPE", f"Argument `startPos` and `length` should be the same type, got {type(startPos).__name__} and {type(length).__name__}.")
        return Column(fn("substr", self.e, to_lit(startPos), to_lit(length)))
    def cast(self, dataType):
        if not isinstance(dataType, (str, DataType)): raise not_type("dataType", "DataType or str", dataType)
        return Column(E("cast", [self.e], (as_type(dataType), "user")))
    astype = cast
    def try_cast(self, dataType): return Column(E("cast", [self.e], (as_type(dataType), "try")))
    def alias(self, *alias, **kw):
        if kw.get("metadata"): raise todo("alias with metadata")
        return Column(E("alias", [self.e], alias[0] if len(alias) == 1 else list(alias)))
    name = alias
    def _order(asc, first): return lambda self: Column(E("sort", [self.e], (asc, first)))
    asc = asc_nulls_first = _order(True, True); asc_nulls_last = _order(True, False); desc = desc_nulls_last = _order(False, False); desc_nulls_first = _order(False, True)
    def when(self, condition, value):
        if self.e.op != "case" or len(self.e.kids) % 2: raise err(IllegalArgumentException, None, "when() can only be applied on a Column previously generated by when() function")
        return Column(E("case", self.e.kids + [need_col(condition, "condition").e, to_lit(value)]))
    def otherwise(self, value):
        if self.e.op != "case" or len(self.e.kids) % 2: raise err(IllegalArgumentException, None, "otherwise() can only be applied on a Column previously generated by when()")
        return Column(E("case", self.e.kids + [to_lit(value)]))
    def over(self, window):
        if not isinstance(window, WindowSpec): raise not_type("window", "WindowSpec", window)
        return Column(E("win", [self.e] + window.p + window.o, (len(window.p), len(window.o), window.f)))
    def getItem(self, key): return Column(fn("[]", self.e, to_lit(key)))
    def getField(self, name): return Column(fn(".", self.e, to_lit(name)))
    def __getitem__(self, k):
        if isinstance(k, slice):
            if k.step is not None: raise err(PySparkValueError, "SLICE_WITH_STEP", "Slice with step is not supported.")
            return self.substr(k.start, k.stop)
        return self.getItem(k)
    def __getattr__(self, k):
        if k.startswith("__"): raise err(PySparkAttributeError, "CANNOT_ACCESS_TO_DUNDER", "Dunder(double underscore) attribute is for internal use only.")
        if k in ("withField", "dropFields", "outer", "transform"): raise no_attr(f"Column.{k}")
        return self.getField(k)
    def __setattr__(self, k, v): raise todo("changing a Column")
    def __contains__(self, x): raise err(PySparkValueError, "CANNOT_APPLY_IN_FOR_COLUMN", "Cannot apply 'in' operator against a column: please use 'contains' in a string column or 'array_contains' function for an array column.")
    def __iter__(self): raise err(PySparkTypeError, "NOT_ITERABLE", "Column is not iterable.")
    def __bool__(self): raise err(PySparkValueError, "CANNOT_CONVERT_COLUMN_INTO_BOOL", f"Cannot convert column into bool (offending column: {show_e(self.e)}): please use '&' for 'and', '|' for 'or', '~' for 'not' when building DataFrame boolean expressions.")
    def __repr__(self): return f"Column<'{self._text or show_e(self.e)}'>"
def need_col(c, arg="col"):
    if not isinstance(c, Column): raise not_type(arg, "Column", c)
    return c
def flat(cols): return list(cols[0]) if len(cols) == 1 and isinstance(cols[0], (list, tuple)) else list(cols)

def make_f(name):
    ps = params(name); many = bool(ps) and ps[-1][1] == "*"
    def f(*args, **kw):
        if many and len(args) == len(ps) and isinstance(args[-1], (list, tuple)): args = (*args[:-1], *args[-1])
        if len(args) > len(ps) and not many: raise TypeError(f"{name}() takes {len(ps)} positional arguments but {len(args)} were given")
        k = []; names = [p[0] for p in ps]
        for x in kw:
            if x not in names or names.index(x) < len(args): raise TypeError(f"{name}() got an unexpected keyword argument '{x}'")
        for i in range(max(len(args), len(ps) - many)):
            pn, mark, d = ps[min(i, len(ps) - 1)]
            if i >= len(args) and pn not in kw:
                if d is REQUIRED: raise TypeError(f"{name}() missing 1 required positional argument: '{pn}'")
                if d is HIDDEN: break
                k.append(lit(d)); continue
            v = args[i] if i < len(args) else kw[pn]
            if d is HIDDEN and v is None: break
            k.append(to_lit(v) if mark == "$" or mark == "#" and not isinstance(v, str) else to_e(v, pn))
        if name == "count" and k[0].op == "star": k = [lit(1)]
        if name in ("rand", "randn") : k = [lit(args[0] if args and args[0] is not None else kw.get("seed") or random.randint(0, 2**31), LONG)]
        if name in GEN: return Column(E("gen", k, name))
        return Column(make_call(name, k))
    f.__name__ = f.__qualname__ = name; f.__doc__ = f"{SIGS[name].replace('$', '').replace('#', '').replace('=H', '=None')}: see pyspark.sql.functions.{name}"; return f
class UserFunction:
    def __init__(self, f, returnType=STR, name=None):
        if isinstance(returnType, str) and re.fullmatch(r"\w+", returnType) and returnType.lower() not in TYPES and returnType.lower() not in ("decimal", "dec", "numeric"): raise Parser(returnType + " ").bad(0, returnType)
        self.func, self.returnType, self._name = f, as_type(returnType), name or getattr(f, "__name__", type(f).__name__); functools.update_wrapper(self, f, updated=()) if hasattr(f, "__name__") else None
    def __call__(self, *cols, **kw):
        if kw: raise todo("named arguments for a UDF")
        return Column(E("udf", [to_e(c) for c in cols], (self._name, self.func, self.returnType)))
    def asNondeterministic(self): return self
class F_module(pytypes.ModuleType):
    """pyspark.sql.functions"""
    col = column = staticmethod(lambda col: Column(to_e(col)))
    @staticmethod
    def lit(col):
        if isinstance(col, dict): raise err(PySparkTypeError, "UNSUPPORTED_DATA_TYPE", "Unsupported DataType `dict`.")
        return Column(to_lit(col))
    @staticmethod
    def expr(str): p = Parser(str, SparkSession._active); x = p.named(); p.end(); return Column(x, str)
    @staticmethod
    def when(condition, value): return Column(E("case", [need_col(condition, "condition").e, to_lit(value)]))
    @staticmethod
    def udf(f=None, returnType=STR, *, useArrow=None):
        if f is None or isinstance(f, (str, DataType)): return lambda g: UserFunction(g, f or returnType)
        return UserFunction(f, returnType)
    @staticmethod
    def broadcast(df): return df.hint("broadcast")
    @staticmethod
    def count_distinct(col, *cols): return Column(E("agg", [to_e(c) for c in (col, *cols)], ("count", True, False)))
    countDistinct = count_distinct
    @staticmethod
    def sum_distinct(col): return Column(E("agg", [to_e(col)], ("sum", True, False)))
    sumDistinct = sum_distinct
    asc, desc = [staticmethod((lambda m: lambda col: getattr(Column(to_e(col)), m)())(m)) for m in ("asc", "desc")]
    asc_nulls_first, asc_nulls_last, desc_nulls_first, desc_nulls_last = [staticmethod((lambda m: lambda col: getattr(Column(to_e(col)), m)())(m)) for m in ("asc_nulls_first", "asc_nulls_last", "desc_nulls_first", "desc_nulls_last")]
    call_function = call_udf = staticmethod(lambda name, *cols: SparkSession._active._udfs[name.lower()](*cols) if name.lower() in SparkSession._active._udfs else Column(make_call(name.lower(), [to_e(c) for c in cols])))
    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        low = SAME.get(name, {"pow": "power", "mean": "avg"}.get(name, name))
        if low not in SIGS or name in ("LOG", "nullable"): raise no_function(name)
        f = make_f(low); setattr(self, name, f); return f
    def __dir__(self): return sorted({*object.__dir__(self), *SIGS})
F = F_module("pyspark.sql.functions")

class WindowSpec:
    def __init__(self, p=(), o=(), f=None): self.p, self.o, self.f = list(p), list(o), f
    def partitionBy(self, *cols): return WindowSpec([to_e(c) for c in flat(cols)], self.o, self.f)
    def orderBy(self, *cols): return WindowSpec(self.p, [e if e.op == "sort" else E("sort", [e], (True, True)) for e in map(to_e, flat(cols))], self.f)
    def _frame(self, kind, a, b):
        a, b = None if a <= -(1 << 31) else a, None if b >= (1 << 31) - 1 else b
        return WindowSpec(self.p, self.o, (kind, a, b))
    def rowsBetween(self, start, end): return self._frame("ROWS", start, end)
    def rangeBetween(self, start, end): return self._frame("RANGE", start, end)
class Window:
    unboundedPreceding, unboundedFollowing, currentRow = -sys.maxsize - 1 if sys.maxsize > 2**32 else -2**63, 2**63 - 1, 0
    partitionBy = staticmethod(lambda *c: WindowSpec().partitionBy(*c)); orderBy = staticmethod(lambda *c: WindowSpec().orderBy(*c))
    rowsBetween = staticmethod(lambda a, b: WindowSpec().rowsBetween(a, b)); rangeBetween = staticmethod(lambda a, b: WindowSpec().rangeBetween(a, b))

# ---------------------------------------------------------------- DataFrame
class Part(pytypes.SimpleNamespace):   # df.na and df.stat
    def __getattr__(self, k): raise no_attr(f"df.na.{k} or df.stat.{k}")
WIDE = re.compile("[\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe6f\uff00-\uff60\uffe0-\uffe6]")
cells = lambda s: len(s) + len(WIDE.findall(s))
class DataFrame:
    """A plan, not data: every method gives a new DataFrame at once, and only actions (show, count, collect, write ...) run it."""
    def __init__(self, node, spark): self.__dict__.update(_node=node, sparkSession=spark, _done=None, _rdd=None)
    def _new(self, node): return DataFrame(node, self.sparkSession)
    schema = property(lambda s: schema_of(s._node)); columns = property(lambda s: [a.name for a in s._node.out]); dtypes = property(lambda s: [(a.name, a.dt.simpleString()) for a in s._node.out])
    # running
    def _plan(self, top=False): return Planner(self.sparkSession).whole(optimise(self._node), top)
    def _rows(self, name="collect"):
        with self.sparkSession.sparkContext._action(name), python_errors():
            if self._done is None: p = self._plan(True); self._done = p.top or (lambda r: lambda: [x for part in r._run() for x in part])(p.run())
            return self._done()
    def collect(self): names = self.columns; return [mkrow(names, r) for r in self._rows()]
    def toLocalIterator(self, prefetchPartitions=False): return iter(self.collect())
    def take(self, num): return self.limit(num).collect()
    def head(self, n=None): return self.take(n) if n is not None else (self.take(1) or [None])[0]
    def first(self): return self.head()
    def tail(self, num): return self.collect()[-num:] if num else []
    def count(self): return self._new(select(self._node, [E("agg", [lit(1)], ("count", False, False))]))._rows("count")[0][0]
    def isEmpty(self): return not self.take(1)
    @property
    def rdd(self):
        if self._rdd is None: names = self.columns; r = self._plan().run()._map(lambda i, it: (mkrow(names, x) for x in it), "MapPartitionsRDD"); self.__dict__["_rdd"] = r
        return self._rdd
    def foreach(self, f): self.rdd.foreach(f)
    def foreachPartition(self, f): self.rdd.foreachPartition(f)
    def toPandas(self):
        import pandas as pd, numpy as np
        rows = self._rows("toPandas"); out = {}
        for i, a in enumerate(self._node.out):
            v = [r[i] for r in rows]; t = a.dt; gaps = any(x is None for x in v)
            if is_int(t): s = pd.Series([NAN if x is None else x for x in v], dtype="float64" if gaps else f"int{t.bits}")
            elif is_flt(t): s = pd.Series([NAN if x is None else x for x in v], dtype="float32" if t == FLOAT else "float64")
            elif t == BOOL and not gaps: s = pd.Series(v, dtype="bool")
            elif t == TS: s = pd.Series(pd.to_datetime(pd.Series(v, dtype="object")), dtype="datetime64[ns]")
            elif isinstance(t, ArrayType): s = pd.Series([x if x is None else np.array(x, dtype=None if is_num(t.elementType) and None not in x else object) for x in v], dtype=object)
            else: s = pd.Series(v, dtype=object)
            out[i] = s
        df = pd.DataFrame(out); df.columns = self.columns; return df
    def _text(self, n=20, truncate=True, vertical=False):
        if isinstance(n, bool) or not isinstance(n, int): raise not_type("n", "int", n)
        if not isinstance(vertical, bool): raise not_type("vertical", "bool", vertical)
        try: cut = 20 if truncate is True else int(truncate)
        except ValueError: raise not_type("truncate", "bool, int or str", truncate)
        out = self._node.out; got = self._new(limit(self._node, min(max(n, 0), 2**31 - 16) + 1))._rows("show"); more = len(got) > n; esc = lambda s: re.sub(r"[\n\r\t\f\b\v\a]", lambda m: {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\f": "\\f", "\b": "\\b", "\v": "\\v", "\a": "\\a"}[m[0]], s)
        trim = lambda s: s if cut <= 0 or len(s) <= cut else s[:cut] if cut < 4 else s[:cut - 3] + "..."
        head = [esc(a.name) for a in out]; rows = [[trim(esc(text(v, a.dt, "NULL"))) for v, a in zip(r, out)] for r in got[:n]]
        if vertical:
            if not rows: return "(0 rows)"
            a, b = max([3] + [cells(h) for h in head]), max([3] + [cells(c) for r in rows for c in r]); lines = []
            for i, r in enumerate(rows): lines += [f"-RECORD {i}".ljust(a + b + 5, "-")] + [f" {h}{' ' * (a - cells(h))} | {c}{' ' * (b - cells(c))} " for h, c in zip(head, r)]
            s = "\n".join(lines) + "\n"
        else:
            w = [max([3] + [cells(r[i]) for r in [head] + rows]) for i in range(len(head))]; line = "+" + "+".join("-" * x for x in w) + "+"
            put = lambda r: "|" + "|".join(" " * (x - cells(c)) + c if cut > 0 else c + " " * (x - cells(c)) for c, x in zip(r, w)) + "|"
            s = "\n".join([line, put(head), line] + [put(r) for r in rows] + [line]) + "\n"
        return s + (f"only showing top {n} row{'s' * (n != 1)}" if more else "")
    def show(self, n=20, truncate=True, vertical=False):
        print(self._text(n, truncate, vertical))
    def _repr_html_(self): return None
    def explain(self, extended=None, mode=None):
        if mode or isinstance(extended, str) and extended not in ("simple",): raise todo("this explain mode", "Use df.explain() or df.explain(True).")
        p = self._plan(True); s = p.text()
        if p.shuffles() and Planner(self.sparkSession).aqe: s = "AdaptiveSparkPlan isFinalPlan=false\n" + p.text("", "+- ")
        if extended is True: print("== Analyzed Logical Plan ==\n" + ", ".join(f"{a}: {b}" for a, b in self.dtypes) + "\n" + node_text(self._node) + "\n== Optimized Logical Plan ==\n" + node_text(optimise(self._node)))
        print("== Physical Plan ==\n" + s + "\n")
    def printSchema(self, level=None): print(self.schema.treeString())
    # columns
    def __getitem__(self, k):
        if isinstance(k, str): return Column(E("star") if k == "*" else lookup(k, self._node.out))
        if isinstance(k, int): return Column(A(self._node.out[k]))
        return self.filter(k) if isinstance(k, Column) else self.select(*k)
    def __getattr__(self, k):
        if k in self.columns: return Column(A(next(a for a in self._node.out if a.name == k)) if self.columns.count(k) == 1 else lookup(k, self._node.out))
        if k.startswith("_"): raise AttributeError(k)
        if k in NOT_HERE: raise no_attr(f"df.{k}", NOT_HERE[k])
        raise err(PySparkAttributeError, "ATTRIBUTE_NOT_SUPPORTED", f"Attribute `{k}` is not supported.")
    def __setattr__(self, k, v): self.__dict__[k] = v
    def __dir__(self): return sorted({*object.__dir__(self), *self.columns})
    def select(self, *cols): return self._new(select(self._node, [to_e(c) for c in flat(cols)]))
    def selectExpr(self, *expr): return self.select(*[F.expr(x) for x in flat(expr)])
    def withColumn(self, colName, col): return self.withColumns({colName: need_col(col)})
    def withColumns(self, *colsMap):
        new = dict(colsMap[0]); low = {k.lower(): (k, need_col(v).e) for k, v in new.items()}; have = {a.name.lower() for a in self._node.out}
        es = [E("alias", [low[a.name.lower()][1]], low[a.name.lower()][0]) if a.name.lower() in low else A(a) for a in self._node.out] + [E("alias", [e], k) for l, (k, e) in low.items() if l not in have]
        if any(find_aggs(e) for _, e in low.values()): select(self._node, es)
        return self._new(select(Node("alias", [self._node], self._node.out).but(amb=frozenset()) if self._node.amb else self._node, es))
    def withColumnRenamed(self, existing, new): return self.withColumnsRenamed({existing: new})
    def withColumnsRenamed(self, colsMap):
        low = {k.lower(): v for k, v in colsMap.items()}; out = [Attr(low[a.name.lower()], a.dt, a.null, qual=None) if a.name.lower() in low else a for a in self._node.out]
        return self._new(Node("project", [self._node], out, exprs=[A(a) for a in self._node.out]))
    def toDF(self, *cols):
        if len(cols) != len(self.columns): raise err(AnalysisException, "ASSIGNMENT_ARITY_MISMATCH", f"The number of columns doesn't match.\nOld column names ({len(self.columns)}): {', '.join(self.columns)}\nNew column names ({len(cols)}): {', '.join(cols)}")
        return self._new(rename(self._node, list(cols)))
    def drop(self, *cols):
        for c in cols: to_e(c)
        ids, names = {c.e.val.id for c in cols if isinstance(c, Column) and c.e.op == "attr"}, {split_name(n)[-1].lower() for c in cols for n in [c if isinstance(c, str) else c.e.val if c.e.op == "col" else None] if n}
        keep = [a for a in self._node.out if a.id not in ids and a.name.lower() not in names]; return self._new(Node("project", [self._node], keep, exprs=[A(a) for a in keep]))
    def alias(self, alias): return self._new(globals()["alias"](self._node, alias))
    def colRegex(self, colName): raise todo("colRegex")
    # rows
    def filter(self, condition): return self._new(filter_node(self._node, F.expr(condition).e if isinstance(condition, str) else condition.e if isinstance(condition, Column) else throw(not_type("condition", "Column or str", condition))))
    where = filter
    def limit(self, num): return self._new(limit(self._node, num))
    def _orders(self, cols, kw):
        cols = flat(cols); asc = kw.pop("ascending", True)
        if kw: raise TypeError(f"unexpected keyword argument {list(kw)[0]!r}")
        if not cols: raise err(PySparkValueError, "CANNOT_BE_EMPTY", "At least one column must be specified.")
        es = [to_e(c) if not isinstance(c, int) else E("sort", [A(self._node.out[abs(c) - 1])], (c > 0, c > 0)) for c in cols]; asc = asc if isinstance(asc, (list, tuple)) else [asc] * len(es)
        return [E("sort", [e.kids[0] if e.op == "sort" else e], (False, False)) if not up else e if e.op == "sort" else E("sort", [e], (True, True)) for e, up in zip(es, asc)]
    def orderBy(self, *cols, **kw): return self._new(sort_node(self._node, self._orders(cols, kw)))
    sort = orderBy
    def sortWithinPartitions(self, *cols, **kw): return self._new(sort_node(self._node, self._orders(cols, kw), whole=False))
    def distinct(self): return self._new(distinct(self._node))
    def dropDuplicates(self, *subset):
        subset = flat(subset)
        if not subset or subset == [None]: return self.distinct()
        ids = {i for n in subset for i in [a.id for a in self._node.out if a.name.lower() == split_name(n)[0].lower()] or throw(err(AnalysisException, "UNRESOLVED_COLUMN_AMONG_FIELD_NAMES", f'Cannot resolve column name "{n}" among ({", ".join(self.columns)}).', "42703"))}; ks = [a for a in self._node.out if a.id in ids]; rest = [a for a in self._node.out if a.id not in ids]
        firsts = [E("agg", [A(a), lit(False)], ("first", False, False), a.dt, a.null) for a in rest]
        for a in ks: norm(a.dt)
        g = Node("agg", [self._node], ks + rest, keys=[A(a) for a in ks], aggs=firsts); return self._new(Node("project", [g], self._node.out, exprs=[A(a) for a in self._node.out]))
    drop_duplicates = dropDuplicates
    def union(self, other): return self._new(union([self._node, other._node]))
    unionAll = union
    def unionByName(self, other, allowMissingColumns=False):
        a, b = self, other; have = {c.lower() for c in b.columns}; mine = {c.lower() for c in a.columns}
        miss = [c for c in a._node.out if c.name.lower() not in have]
        if miss and not allowMissingColumns: raise err(AnalysisException, "UNRESOLVED_COLUMN_AMONG_FIELD_NAMES", f'Cannot resolve column name "{miss[0].name}" among ({", ".join(b.columns)}).', "42703")
        if allowMissingColumns: b, a = b.select("*", *[F.lit(None).cast(c.dt).alias(c.name) for c in miss]), a.select("*", *[F.lit(None).cast(c.dt).alias(c.name) for c in other._node.out if c.name.lower() not in mine])
        elif len(a.columns) != len(b.columns): return a.union(b)
        return a.union(b.select(*[Column(A(next(x for x in b._node.out if x.name.lower() == c.lower()))) for c in a.columns]))
    def intersect(self, other): return self._new(set_op(self._node, other._node, True))
    def subtract(self, other): return self._new(set_op(self._node, other._node, False))
    def join(self, other, on=None, how=None):
        if not isinstance(other, DataFrame): raise not_type("other", "DataFrame", other)
        if isinstance(on, str): on = [on]
        if isinstance(on, (list, tuple)): on = list(on) if on and all(isinstance(x, str) for x in on) else functools.reduce(operator.and_, on).e if on else None
        elif on is not None: on = need_col(on, "on").e
        return self._new(join(self._node, other._node, how or "inner", on))
    def crossJoin(self, other): return self._new(join(self._node, other._node, "cross"))
    def groupBy(self, *cols): return GroupedData(self, [to_e(c) if not isinstance(c, int) else A(self._node.out[c - 1]) for c in flat(cols)])
    groupby = groupBy
    def rollup(self, *cols): return GroupedData(self, [to_e(c) for c in flat(cols)], "rollup")
    def cube(self, *cols): return GroupedData(self, [to_e(c) for c in flat(cols)], "cube")
    def agg(self, *exprs): return self.groupBy().agg(*exprs)
    def sample(self, withReplacement=None, fraction=None, seed=None):
        if isinstance(withReplacement, float): withReplacement, fraction, seed = None, withReplacement, fraction if fraction is not None else seed
        if withReplacement: raise todo("sample with replacement")
        if fraction is None or not 0 <= fraction <= 1: raise err(IllegalArgumentException, None, f"requirement failed: Sampling fraction ({fraction}) must be on interval [0, 1] without replacement") if fraction is not None else err(PySparkTypeError, "NOT_BOOL_OR_FLOAT_OR_INT", "Argument `fraction` should be a number.")
        return self._sample(0.0, fraction, random.randint(0, 2**31) if seed is None else seed, False)
    def _sample(self, lo, hi, seed, sorted_): return self._new(Node("sample", [self._node], self._node.out, lo=lo, hi=hi, seed=seed, sorted_=sorted_))
    def randomSplit(self, weights, seed=None):
        if any(w < 0 for w in weights): raise err(PySparkValueError, "VALUE_NOT_POSITIVE", "Value for `weights` must be positive.")
        seed = random.randint(0, 2**31) if seed is None else seed; at = [0.0, *itertools.accumulate(w / sum(weights) for w in weights)]; at = [float(x) for x in at]
        return [self._sample(a, b, seed, True) for a, b in zip(at, at[1:])]
    def repartition(self, numPartitions, *cols): return self._spread(numPartitions, cols, "hash")
    def repartitionByRange(self, numPartitions, *cols): return self._spread(numPartitions, cols, "range")
    def _spread(self, n, cols, how):
        num = isinstance(n, int)
        if not num: cols, n = (n, *cols), None
        elif n < 1: raise err(IllegalArgumentException, None, f"requirement failed: Number of partitions ({n}) must be positive.")
        keys = [resolve(to_e(c), self._node.out, self._node.amb) for c in flat(cols)] if cols else []
        if how == "range": keys = [k if k.op == "sort" else E("sort", [k], (True, True), k.dt, k.null) for k in keys] or throw(err(PySparkValueError, "CANNOT_BE_EMPTY", "At least one partition-by expression must be specified."))
        return self._new(Node("repart", [self._node], self._node.out, keys=keys, n=n, num=num, how=how))
    def coalesce(self, numPartitions): return self._new(Node("coalesce", [self._node], self._node.out, n=numPartitions))
    def hint(self, name, *parameters):
        low = {"broadcastjoin": "broadcast", "mapjoin": "broadcast", "shuffle_merge": "merge", "mergejoin": "merge"}.get(name.lower(), name.lower())
        if low not in ("broadcast", "merge", "shuffle_hash") or parameters: raise todo(f"the hint {name!r}")
        return self._new(Node("hint", [self._node], self._node.out, name=low))
    # nulls and values
    na = property(lambda s: Part(fill=s.fillna, drop=s.dropna, replace=s.replace)); stat = property(lambda s: Part(approxQuantile=s.approxQuantile, corr=s.corr, cov=s.cov))
    def fillna(self, value, subset=None):
        if isinstance(value, dict): pairs = {k.lower(): v for k, v in value.items()}
        else:
            if not isinstance(value, (int, float, str, bool)): raise not_type("value", "bool, float, int, str or dict", value)
            pairs = {c.lower(): value for c in ([subset] if isinstance(subset, str) else subset or self.columns)}
        for c in pairs: lookup(c if "." not in c else f"`{c}`", self._node.out)
        def one(a):
            v = pairs.get(a.name.lower())
            fits = v is not None and (is_num(a.dt) and isinstance(v, (int, float)) and not isinstance(v, bool) or isinstance(a.dt, StringType) and isinstance(v, str) or a.dt == BOOL and isinstance(v, bool))
            if isinstance(value, dict) and v is not None and not fits: fits = True
            if not fits: return A(a)
            x = E("cast", [lit(float(v) if is_num(a.dt) and not isinstance(v, str) else v)], (a.dt, "auto")); return E("alias", [fn("coalesce", fn("nanvl", A(a), lit(None, a.dt)) if is_flt(a.dt) else A(a), x)], a.name)
        return self._new(select(self._node, [one(a) for a in self._node.out]))
    def dropna(self, how="any", thresh=None, subset=None):
        if how not in ("any", "all"): raise err(PySparkValueError, "VALUE_NOT_ANY_OR_ALL", f"Value for `how` must be 'any' or 'all', got '{how}'.")
        cols = [lookup(f"`{c}`" if "." in c else c, self._node.out) for c in ([subset] if isinstance(subset, str) else subset or self.columns)]; need = thresh if thresh is not None else len(cols) if how == "any" else 1
        ok = [fn("and", fn("isnotnull", c), fn("not", fn("isnan", c))) if is_flt(c.dt) else fn("isnotnull", c) for c in cols]
        if need == len(ok): c = functools.reduce(lambda a, b: fn("and", a, b), ok)
        elif need == 1: c = functools.reduce(lambda a, b: fn("or", a, b), ok)
        else: c = fn(">=", functools.reduce(lambda a, b: fn("+", a, b), [E("case", [o, lit(1), lit(0)]) for o in ok]), lit(need))
        return self._new(filter_node(self._node, c))
    def replace(self, to_replace, value=REQUIRED, subset=None):
        if isinstance(to_replace, dict):
            if value is not REQUIRED and value is not None: subset = value if subset is None else subset
            pairs = to_replace
        else:
            if value is REQUIRED: raise err(PySparkTypeError, "ARGUMENT_REQUIRED", "Argument `value` is required when `to_replace` is not a dictionary.")
            olds = to_replace if isinstance(to_replace, (list, tuple)) else [to_replace]; news = value if isinstance(value, (list, tuple)) else [value] * len(olds)
            if len(olds) != len(news): raise err(PySparkValueError, "LENGTH_SHOULD_BE_THE_SAME", f"to_replace and value should be of the same length, got {len(olds)} and {len(news)}.")
            pairs = dict(zip(olds, news))
        if not pairs: return self
        keys = list(pairs); kind = lambda v: "b" if isinstance(v, bool) else "s" if isinstance(v, str) else "n"; ks = {kind(k) for k in keys} | {kind(v) for v in pairs.values() if v is not None}
        if len(ks) > 1: raise err(PySparkValueError, "MIXED_TYPE_REPLACEMENT", "Mixed type replacements are not supported.")
        want = ks.pop(); names = {c.lower() for c in ([subset] if isinstance(subset, str) else subset or self.columns)}
        def one(a):
            ok = {"b": a.dt == BOOL, "s": isinstance(a.dt, StringType), "n": is_num(a.dt)}[want]
            if a.name.lower() not in names or not ok: return A(a)
            return E("alias", [E("case", [y for k, v in pairs.items() for y in (fn("=", A(a), lit(float(k) if want == "n" else k)), E("cast", [lit(float(v) if want == "n" and v is not None else v)], (a.dt, "auto")))] + [A(a)])], a.name)
        return self._new(select(self._node, [one(a) for a in self._node.out]))
    # statistics
    def _stats(self, cols, names):
        pick = [a for a in self._node.out if (a.name in cols if cols else is_num(a.dt) or isinstance(a.dt, StringType))]
        for c in cols: lookup(c, self._node.out)
        def one(s, a):
            c = Column(A(a)); num = c if is_num(a.dt) else c.try_cast("double")
            if s.endswith("%"): return F.percentile_approx(c if is_num(a.dt) else num, float(s[:-1]) / 100) if is_num(a.dt) else F.lit(None)
            if s in ("count", "min", "max"): return getattr(F, s)(c)
            if s in ("mean", "stddev"): return getattr(F, s)(num)
            raise err(IllegalArgumentException, None, f"{s} is not a recognised statistic")
        flat_ = [one(s, a).cast("string").alias(f"{i}_{j}") for i, s in enumerate(names) for j, a in enumerate(pick)]; got = self.agg(*flat_)._rows("describe")[0] if flat_ else (); k = len(pick)
        return self._new(scan([(s, *got[i * k:(i + 1) * k]) for i, s in enumerate(names)], StructType([StructField("summary", STR)] + [StructField(a.name, STR) for a in pick]), "local"))
    def describe(self, *cols): return self._stats(flat(cols), ["count", "mean", "stddev", "min", "max"])
    def summary(self, *statistics): return self._stats([], flat(statistics) or ["count", "mean", "stddev", "min", "25%", "50%", "75%", "max"])
    def approxQuantile(self, col, probabilities, relativeError):
        cols = [col] if isinstance(col, str) else list(col); out = []
        for c in cols:
            with self.sparkSession.sparkContext._action("approxQuantile"): parts = self.select(c)._plan().run()._run()
            k = functools.reduce(Sketch.merge, [Sketch.of([float(r[0]) for r in p if r[0] is not None and r[0] == r[0]], relativeError) for p in parts]); out.append([k.at(float(p)) for p in probabilities] if k.n else [])
        return out[0] if isinstance(col, str) else out
    def corr(self, col1, col2, method=None): return self.agg(F.corr(*self._zeros(col1, col2)))._rows("corr")[0][0]
    def _zeros(self, *cols): return [F.coalesce(self[c].cast("double"), F.lit(0.0)) for c in cols]   # Spark counts NULL as 0 in these two
    def cov(self, col1, col2): return self.agg(F.covar_samp(*self._zeros(col1, col2)))._rows("cov")[0][0]
    # keeping, naming, writing
    def cache(self): return self.persist()
    def persist(self, storageLevel=None):
        n = self._node; n.cache = n.cache or Cache(self.sparkSession, n, storageLevel or StorageLevel.MEMORY_AND_DISK_DESER); self.sparkSession._caches.append(n); self.__dict__.update(_done=None, _rdd=None); return self
    def unpersist(self, blocking=False): self._node.cache = None; self.__dict__.update(_done=None, _rdd=None); return self
    is_cached = property(lambda s: s._node.cache is not None); storageLevel = property(lambda s: s._node.cache.level if s.is_cached else StorageLevel.NONE)
    def createOrReplaceTempView(self, name): self.sparkSession._views[name.lower()] = globals()["alias"](self._node, name)
    def createTempView(self, name):
        if name.lower() in self.sparkSession._views: raise err(AnalysisException, "TEMP_TABLE_OR_VIEW_ALREADY_EXISTS", f"Cannot create the temporary view `{name}` because it already exists.", "42P07")
        self.createOrReplaceTempView(name)
    write = property(lambda s: DataFrameWriter(s)); isStreaming = False
    def inputFiles(self): return ["file://" + os.path.abspath(f) for n in walk_nodes(self._node) if n.op == "scan" and n.kind == "file" for f in n.files]
    def transform(self, func, *args, **kw): return func(self, *args, **kw)
    def __repr__(self): return "DataFrame[" + ", ".join(f"{a}: {b}" for a, b in self.dtypes) + "]"
def walk_nodes(n):
    yield n
    for k in n.kids: yield from walk_nodes(k)
NOT_HERE = {"writeStream": "Streaming is a later lesson.", "writeTo": "Use df.write.", "mapInPandas": "Pandas functions are a later lesson.", "mapInArrow": "", "toArrow": "", "checkpoint": "", "localCheckpoint": "", "withWatermark": "Streaming is a later lesson.", "observe": "", "unpivot": "Use F.expr or a union.", "melt": "", "exceptAll": "Use subtract, which also removes duplicates.", "intersectAll": "", "offset": "", "crosstab": "Use groupBy().pivot().count().", "freqItems": "", "sampleBy": "", "sameSemantics": "", "semanticHash": "", "to": "", "withMetadata": "", "plot": "Use df.toPandas().plot().", "pandas_api": "", "dropDuplicatesWithinWatermark": "", "colRegex": "", "groupingSets": "Use rollup or cube.", "lateralJoin": "", "transpose": "", "scalar": "", "exists": "", **dict.fromkeys("asTable createGlobalTempView createOrReplaceGlobalTempView executionInfo isLocal mergeInto metadataColumn nearestByJoin registerTempTable repartitionById sql_ctx toJSON zip zipWithIndex".split(), "")}
def node_text(n, pre="", mark=""):
    info = {"project": lambda: "[" + ", ".join(str(a) if e.op == "attr" and e.val.id == a.id else f"{nm(e, True)} AS {a}" for a, e in zip(n.out, n.exprs)) + "]", "filter": lambda: nm(all_of(n.conds), True), "agg": lambda: f"[{ex(n.keys)}], [{ex(n.aggs)}]", "join": lambda: n.how + (f", {nm(all_of(n.conds), True)}" if n.conds else ""), "sort": lambda: f"[{ex(n.orders)}], {str(n.whole).lower()}", "limit": lambda: str(n.n), "scan": lambda: f"{n.kind} [{', '.join(map(str, n.out))}]", "window": lambda: f"[{ex(n.wins)}]", "alias": lambda: n.out[0].qual or "" if n.out else "", "gen": lambda: nm(n.gen, True)}.get(n.op, lambda: "")()
    return f"{pre}{mark}{ {'agg': 'Aggregate', 'gen': 'Generate', 'repart': 'Repartition', 'alias': 'SubqueryAlias', 'scan': 'Relation'}.get(n.op, n.op.capitalize())} {info}\n" + "".join(node_text(k, pre + {"": "", "+- ": "   ", ":- ": ":  "}[mark], ":- " if i < len(n.kids) - 1 else "+- ") for i, k in enumerate(n.kids))

class GroupedData:
    def __init__(self, df, keys, sets=None, pivot=None): self._df, self._keys, self._sets, self._pivot = df, keys, sets, pivot
    def agg(self, *exprs):
        if len(exprs) == 1 and isinstance(exprs[0], dict): exprs = [Column(make_call({"mean": "avg", "average": "avg"}.get(f.lower(), f.lower()), [lit(1) if c == "*" else to_e(c)])) for c, f in exprs[0].items()]
        assert exprs, "exprs should not be empty"
        assert all(isinstance(c, Column) for c in exprs), "all exprs should be Column"
        n = self._df._node; es = [c.e for c in exprs]
        if self._pivot: return self._run_pivot(es)
        return self._df._new(select(n, self._keys + es, keys=self._keys, sets=self._sets))
    def _run_pivot(self, es):
        """Spark's way: first group by the keys and the pivot column, then turn the pivot values into columns."""
        df, (col, values) = self._df, self._pivot
        if values is None: values = sorted((r[0] for r in df.select(col).distinct()._rows("pivot (to find the values of the column)")), key=lambda v: (v is not None, v))
        named_ = [e if e.op == "alias" else E("alias", [e], out_name(resolve(e, df._node.out))) for e in es]
        for e in es:
            if not find_aggs(e): raise err(AnalysisException, "_LEGACY_ERROR_TEMP_1006", f"Aggregate expression required for pivot, but '{nm(e)}' did not appear in any aggregate function.")
        inner = select(df._node, self._keys + [E("alias", [col.e], "_pivot")] + [e.copy(val=f"_v{i}") for i, e in enumerate(named_)], keys=self._keys + [col.e]); k = len(self._keys); p = inner.out[k]; outs = []
        for v in values:
            x = v.e if isinstance(v, Column) else lit(v); cv = compiled(cast(resolve(x, []), p.dt), {})(()); label = text(v, lit_type(v)) if not isinstance(v, Column) else out_name(x)
            outs += [E("alias", [E("agg", [A(p), A(a), lit(cv, p.dt)], ("pivotfirst", False, False))], label if len(es) == 1 else f"{label}_{e.val}") for a, e in zip(inner.out[k + 1:], named_)]
        return df._new(select(inner, [A(a) for a in inner.out[:k]] + outs, keys=[A(a) for a in inner.out[:k]]))
    def pivot(self, pivot_col, values=None):
        if self._sets: raise todo("pivot after rollup or cube")
        return GroupedData(self._df, self._keys, None, (Column(to_e(pivot_col)), list(values) if values is not None else None))
    def count(self): return self.agg(Column(E("alias", [E("agg", [lit(1)], ("count", False, False))], "count")))
    def _all(self, f, cols):
        cols = flat(cols); keys = {resolve(k, self._df._node.out).key() for k in self._keys}
        for c in cols:
            a = lookup(c, self._df._node.out)
            if not is_num(a.dt): raise err(AnalysisException, "_LEGACY_ERROR_TEMP_1323", f'"{c}" is not a numeric column. Aggregation function can only be applied on a numeric column.')
        cols = [to_e(c) for c in cols] or [A(a) for a in self._df._node.out if is_num(a.dt) and A(a).key() not in keys]
        return self.agg(*[Column(E("agg", [c], (f, False, False))) for c in cols]) if cols else self._df._new(select(self._df._node, self._keys, keys=self._keys))
    def sum(self, *cols): return self._all("sum", cols)
    def avg(self, *cols): return self._all("avg", cols)
    mean = avg
    def min(self, *cols): return self._all("min", cols)
    def max(self, *cols): return self._all("max", cols)
    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        raise no_attr(f"groupBy().{k}", "Pandas functions are a later lesson.")
    def __repr__(self): d = self._df; return f"GroupedData[grouping expressions: [{', '.join(map(nm, self._keys))}], value: [{', '.join(f'{a}: {b}' for a, b in d.dtypes[:2])}{f' ... {len(d.dtypes) - 2} more field' + 's' * (len(d.dtypes) > 3) if len(d.dtypes) > 2 else ''}], type: {(self._sets or 'group by').title().replace(' ', '')}]"

# ---------------------------------------------------------------- reading and writing files
def data_files(path, all_files=False):
    out = []
    for p in [path] if isinstance(path, str) else path:
        p = re.sub(r"^file:/*(?=/)", "", p); hits = sorted(glob.glob(p)) if any(c in p for c in "*?[{") else [p] * os.path.exists(p)
        if not hits: raise err(AnalysisException, "PATH_NOT_FOUND", f"Path does not exist: file:{os.path.abspath(p)}.", "42K03")
        for h in hits:
            if os.path.isfile(h): out.append(h)
            for d, ds, fs in os.walk(h): ds[:] = sorted(x for x in ds if x[0] not in "._"); out += [os.path.join(d, f) for f in sorted(fs) if f[0] not in "._"]
    return out
def folder_values(files, base):   # year=2024/month=1 in the path becomes columns
    tops = [t.rstrip("/") for p in ([base] if isinstance(base, str) else base) for q in [re.sub(r"^file:/*(?=/)", "", p)] for t in (glob.glob(q) or [q])]   # only folders below the given path count
    found = [re.findall(r"([^/=]+)=([^/]*)/", f[max([len(t) for t in tops if f.startswith(t + "/")] or [len(f)]):]) for f in files]; from urllib.parse import unquote
    names = [n for n, _ in found[0]] if found else []
    if any([n for n, _ in x] != names for x in found): raise err(AnalysisException, "CONFLICTING_PARTITION_COLUMN_NAMES", "Conflicting partition column names detected: every file must lie in folders with the same names.", "KD009")
    vals = [[None if v == "__HIVE_DEFAULT_PARTITION__" else unquote(v) for _, v in x] for x in found]; cols = []
    for i, n in enumerate(names):
        v = [r[i] for r in vals]; t = next((t for t, ok in ((INT, lambda s: re.fullmatch(r"-?\d+", s) and abs(int(s)) < 2**31), (LONG, lambda s: re.fullmatch(r"-?\d{1,18}", s)), (DOUBLE, lambda s: re.fullmatch(r"-?\d+\.\d*(E-?\d+)?", s)), (DATE, lambda s: re.fullmatch(r"\d{4}-\d\d-\d\d", s) and parse_date(s)), (TS, lambda s: re.fullmatch(r"\d{4}-\d\d-\d\d .*", s) and parse_ts(s))) if any(v) and all(x is None or ok(x) for x in v)), STR)
        cols.append((StructField(n, t), [x if x is None else caster(STR, t)(x) for x in v]))
    return [c for c, _ in cols], {f: tuple(v[i] for _, v in cols) for i, f in enumerate(files)}
def csv_line(line, sep, quote, esc):
    """The fields of one line: (text, was it quoted?)."""
    out, i, n = [], 0, len(line)
    while True:
        if quote and line.startswith(quote, i):
            s, i = "", i + 1
            while i < n:
                c = line[i]
                if c == esc and i + 1 < n and line[i + 1] in (quote, esc): s += line[i + 1]; i += 2; continue
                if c == quote:
                    if line.startswith(quote, i + 1) and esc == quote: s += quote; i += 2; continue
                    i += 1; break
                s += c; i += 1
            j = line.find(sep, i); j = n if j < 0 else j
            if line[i:j].strip(): raise todo(f"this badly quoted CSV line: {line[:60]!r}", "Set option('escape', '\"') when quotes are doubled.")
            out.append((s, True)); i = j
        else: j = line.find(sep, i); j = n if j < 0 else j; out.append((line[i:j], False)); i = j
        if i >= n: return out
        i += len(sep)
        if i == n: return out + [("", False)]
CSV_OPTIONS = {"header": "false", "sep": ",", "delimiter": None, "inferschema": "false", "nullvalue": "", "quote": '"', "escape": "\\", "mode": "PERMISSIVE", "dateformat": None, "timestampformat": None, "encoding": "UTF-8", "comment": "", "ignoreleadingwhitespace": "false", "ignoretrailingwhitespace": "false", "samplingratio": None, "emptyvalue": "", "enforceschema": "true"}
FORMATS = {"csv": CSV_OPTIONS, "json": {"mode": "PERMISSIVE", "dateformat": None, "timestampformat": None, "multiline": "false", "ignorenullfields": "true", "encoding": "UTF-8"}, "parquet": {"compression": None, "mergeschema": "false"}, "text": {}}
def options(fmt, given):
    if fmt not in FORMATS: raise todo(f"the format {fmt!r}", "Use csv, json, parquet or text.")
    o = dict(FORMATS[fmt])
    for k, v in given.items():
        if k.lower() not in o: raise todo(f"the {fmt} option {k!r}")
        if v is not None: o[k.lower()] = str(v).lower() if isinstance(v, bool) else str(v)
    if o.get("delimiter"): o["sep"] = o["delimiter"]
    if o.get("mode", "PERMISSIVE").upper() not in ("PERMISSIVE", "DROPMALFORMED", "FAILFAST"): raise err(IllegalArgumentException, None, f"Unknown mode {o['mode']}")
    for k in ("mergeschema", "samplingratio"):
        if o.get(k) not in (None, "false", "1.0"): raise todo(f"the option {k}")
    return o
def malformed(line): return err(SparkRuntimeException, "FAILED_READ_FILE.NO_HINT", f"Encountered error while reading file. [MALFORMED_RECORD_IN_PARSING.WITHOUT_SUGGESTION] Malformed records are detected in record parsing: {line}. Parse Mode: FAILFAST.", "KD001")
def text_to(t, o):   # one CSV or partition text -> a value; None if it cannot be read
    if isinstance(t, StringType): return lambda s: s
    f = {DATE: o.get("dateformat"), TS: o.get("timestampformat")}.get(t)
    if is_int(t): return lambda s: int(s) if re.fullmatch(r"[+-]?\d+", s) and abs(int(s) + 0.5) < 1 << t.bits - 1 else None
    g = attempt(lambda s: read_time(s, f).date() if t == DATE else read_time(s, f)) if f else parse_date if t == DATE else parse_ts if t == TS else parse_float if is_flt(t) else (lambda s: {"true": True, "false": False}.get(s.lower())) if t == BOOL else (lambda s: fit(Decimal(s), t) if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)(E[+-]?\d+)?", s, re.I) else None) if is_dec(t) else None
    return g or throw(todo(f"reading {t.simpleString()} from CSV"))
def csv_records(path, o):
    with open(path, encoding=o["encoding"], newline="") as f: lines = [x for x in re.split(r"\r\n|\n|\r", f.read()) if x.strip() and not (o["comment"] and x.startswith(o["comment"]))]
    strip = (lambda s: s.lstrip()) if o["ignoreleadingwhitespace"] == "true" else (lambda s: s); r = (lambda s: strip(s).rstrip()) if o["ignoretrailingwhitespace"] == "true" else strip
    return [(x, [(None if s == o["nullvalue"] or s == "" and not q else s) for s, q in ((r(s), q) for s, q in csv_line(x, o["sep"], o["quote"], o["escape"]))]) for x in lines]
def read_csv(path, schema, o):
    recs = csv_records(path, o); fs = [text_to(f.dataType, o) for f in schema.fields]; mode = o["mode"].upper(); k = len(fs)
    for line, v in recs[o["header"] == "true":]:
        out = tuple([None if s is None else f(s) for f, s in zip(fs, v)]); bad = len(v) != k or any(a is None and b is not None for a, b in zip(out, v))
        if bad and mode == "FAILFAST": raise malformed(line)
        if bad and mode == "DROPMALFORMED": continue
        yield out + (None,) * (k - len(out))
def infer_csv(files, o):
    recs = [csv_records(f, o) for f in files]; first = next((r[0][1] for r in recs if r), None)
    if first is None: return StructType()
    head = o["header"] == "true"; names = [f"_c{i}" if not head or not n else n for i, n in enumerate(first)]
    if head: names = [f"{n}{i}" if [x.lower() for x in names].count(n.lower()) > 1 else n for i, n in enumerate(names)]
    if o["inferschema"] != "true": return StructType([StructField(n, STR) for n in names])
    def kind(s):
        if re.fullmatch(r"[+-]?\d+", s): return INT if abs(int(s)) < 2**31 else LONG if abs(int(s)) < 2**63 else DecimalType(len(s.strip("+-")), 0) if len(s.strip("+-")) <= 38 else DOUBLE
        if parse_float(s) is not None: return DOUBLE
        if (text_to(DATE, o)(s) if o["dateformat"] else re.fullmatch(r"\d{4}-\d\d-\d\d", s) and parse_date(s)): return DATE
        if (text_to(TS, o)(s) if o["timestampformat"] else re.match(r"\d{4}-\d\d?-\d\d?[T ]\d", s) and parse_ts(s)): return TS
        return BOOL if s.lower() in ("true", "false") else STR
    def merge(a, b): return b if a is None else a if b is None or a == b else widest(a, b) if is_num(a) and is_num(b) else TS if {type(a), type(b)} == {DateType, TimestampType} else STR
    types = [None] * len(names)
    for r in recs:
        for _, v in r[head:]:
            for i, s in enumerate(v[:len(names)]):
                if s is not None and types[i] != STR: types[i] = merge(types[i], kind(s))
    return StructType([StructField(n, t or STR) for n, t in zip(names, types)])
def json_records(path, o):
    with open(path, encoding=o["encoding"]) as f: s = f.read()
    if o["multiline"] == "true":
        v = json.loads(s, parse_float=lambda x: float(x)); return [("", x) for x in (v if isinstance(v, list) else [v])]
    out = []
    for x in s.splitlines():
        if not x.strip(): continue
        try: v = json.loads(x)
        except ValueError: v = None
        out += [(x, y) for y in v] if isinstance(v, list) else [(x, v if isinstance(v, dict) else None)]
    return out
def infer_json(files, o):
    def kind(v):
        if v is None: return NUL
        if isinstance(v, dict): return StructType([StructField(k, kind(x)) for k, x in sorted(v.items())])
        if isinstance(v, list): return ArrayType(functools.reduce(merge, map(kind, v), NUL))
        if isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 2**63: raise todo("whole numbers larger than a bigint in JSON")
        return LONG if isinstance(v, int) and not isinstance(v, bool) else lit_type(v)
    def merge(a, b):
        if a == b or b == NUL: return a
        if a == NUL: return b
        if isinstance(a, StructType) and isinstance(b, StructType):
            m = {f.name: f.dataType for f in a}
            for f in b: m[f.name] = merge(m.get(f.name, NUL), f.dataType)
            return StructType([StructField(k, t) for k, t in sorted(m.items())])
        if isinstance(a, ArrayType) and isinstance(b, ArrayType): return ArrayType(merge(a.elementType, b.elementType))
        return DOUBLE if is_num(a) and is_num(b) else STR
    def done(t): return STR if t == NUL else StructType([StructField(f.name, done(f.dataType)) for f in t]) if isinstance(t, StructType) else ArrayType(done(t.elementType)) if isinstance(t, ArrayType) else t
    recs = [r for f in files for r in json_records(f, o)]
    if any(v is None for _, v in recs) and o["mode"].upper() == "PERMISSIVE": raise todo("a JSON file with broken lines when the schema is inferred", "Give a schema: spark.read.schema('a INT, b STRING').json(path).")
    if o["mode"].upper() == "FAILFAST" and any(v is None for _, v in recs): raise err(SparkRuntimeException, "_LEGACY_ERROR_TEMP_2165", "Malformed records are detected in schema inference. Parse Mode: FAILFAST.")
    return done(functools.reduce(merge, (kind(v) for _, v in recs if v is not None), StructType()))
def read_json(path, schema, o):
    BAD = object()
    def conv(v, t):
        if v is None: return None
        if isinstance(t, StringType): return v if isinstance(v, str) else json.dumps(v, separators=(",", ":"), ensure_ascii=False)
        if isinstance(t, StructType): return mkrow(t.names, [conv(v.get(f.name), f.dataType) for f in t]) if isinstance(v, dict) else BAD
        if isinstance(t, ArrayType): return [conv(x, t.elementType) for x in v] if isinstance(v, list) else BAD
        if isinstance(t, MapType): return {k: conv(x, t.valueType) for k, x in v.items()} if isinstance(v, dict) else BAD
        if isinstance(v, bool): return v if t == BOOL else BAD
        if is_int(t): return v if isinstance(v, int) and abs(v) < 1 << t.bits - 1 else BAD
        if is_flt(t): return float(v) if isinstance(v, (int, float)) else BAD if parse_float(v) is None or v not in ("NaN", "Infinity", "-Infinity") else parse_float(v)
        if is_dec(t) and isinstance(v, (int, float)): x = fit(Decimal(repr(v)), t); return BAD if x is None else x
        x = text_to(t, o)(v) if isinstance(v, str) and t in (DATE, TS) else None; return BAD if x is None else x
    for line, v in json_records(path, o):
        r = [BAD] * len(schema) if v is None else [conv(v.get(f.name), f.dataType) for f in schema]
        if any(x is BAD for x in r):
            if o["mode"].upper() == "FAILFAST": raise malformed(line)
            if o["mode"].upper() == "DROPMALFORMED": continue
        yield tuple([None if x is BAD else x for x in r])
STAND_IN = "minispark stand-in for Parquet: this is JSON text, because the browser has no small Parquet reader. Real Spark cannot read it."
def pack(v, t):   # a value as JSON, without losing its type
    if v is None: return None
    if isinstance(t, (DateType, TimestampType)): return v.isoformat()
    if is_dec(t): return str(v)
    if isinstance(t, BinaryType): return v.hex()
    if is_flt(t) and (v != v or math.isinf(v)): return jfloat(v)
    if isinstance(t, ArrayType): return [pack(x, t.elementType) for x in v]
    if isinstance(t, StructType): return [pack(x, f.dataType) for x, f in zip(v, t)]
    if isinstance(t, MapType): return [[pack(k, t.keyType), pack(x, t.valueType)] for k, x in v.items()]
    return v
def unpack(v, t):
    if v is None: return None
    if isinstance(t, TimestampType): return dt.datetime.fromisoformat(v)
    if isinstance(t, DateType): return dt.date.fromisoformat(v)
    if is_dec(t): return Decimal(v)
    if isinstance(t, BinaryType): return bytearray.fromhex(v)
    if is_flt(t) and isinstance(v, str): return parse_float(v)
    if isinstance(t, ArrayType): return [unpack(x, t.elementType) for x in v]
    if isinstance(t, StructType): return mkrow(t.names, [unpack(x, f.dataType) for x, f in zip(v, t)])
    if isinstance(t, MapType): return {unpack(k, t.keyType): unpack(x, t.valueType) for k, x in v}
    return v
def from_json_type(j):
    if isinstance(j, str): return TYPES.get(j) or as_type(j)
    if j["type"] == "array": return ArrayType(from_json_type(j["elementType"]), j["containsNull"])
    if j["type"] == "map": return MapType(from_json_type(j["keyType"]), from_json_type(j["valueType"]), j["valueContainsNull"])
    return StructType([StructField(f["name"], from_json_type(f["type"]), f["nullable"]) for f in j["fields"]])
def parquet_doc(path):
    with open(path, "rb") as f: b = f.read()
    if b[:4] == b"PAR1": raise todo("real Parquet files", "Read a file that was written on this page, or a CSV or JSON file.")
    try: d = json.loads(b); assert d["note"] == STAND_IN; return d
    except (ValueError, KeyError, AssertionError, TypeError): raise err(SparkRuntimeException, "FAILED_READ_FILE.CANNOT_READ_FILE_FOOTER", f"Encountered error while reading file {path}. Could not read footer. It is not a Parquet file.", "KD001") from None
def read_parquet(path, schema, o):
    d = parquet_doc(path); have = from_json_type(d["schema"]); at = {f.name.lower(): (i, f.dataType) for i, f in enumerate(have)}; cols = []
    for f in schema:
        i, t = at.get(f.name.lower(), (None, None))
        if i is not None and t != f.dataType and not (is_int(t) and is_int(f.dataType) and t.bits < f.dataType.bits): raise err(SparkRuntimeException, "FAILED_READ_FILE.PARQUET_COLUMN_DATA_TYPE_MISMATCH", f"Data type mismatches when reading Parquet column {f.name}. Expected {f.dataType.simpleString()}, actual {t.simpleString()}.", "KD001")
        cols.append([None] * d["rows"] if i is None else [unpack(v, t) for v in d["columns"][i]])
    return iter(zip(*cols)) if cols else iter([()] * d["rows"])
def read_text(path, schema, o):
    with open(path, encoding="utf-8", newline="") as f: s = f.read()
    return ((x,) for x in (re.split(r"\r\n|\n|\r", s)[:-1] if s.endswith(("\n", "\r")) else re.split(r"\r\n|\n|\r", s) if s else []))
READ = {"csv": read_csv, "json": read_json, "parquet": read_parquet, "text": read_text}
PUSH_NAME = {"=": "EqualTo", "<": "LessThan", "<=": "LessThanOrEqual", ">": "GreaterThan", ">=": "GreaterThanOrEqual"}
def pushed(c):   # the filters that a file reader understands, in its own words
    k = c.kids
    if c.op != "fn": return None
    if c.val in ("isnull", "isnotnull") and k[0].op == "attr": return f"{'IsNull' if c.val == 'isnull' else 'IsNotNull'}({k[0].val.name})"
    if c.val in PUSH_NAME and k[0].op == "attr" and k[1].op == "lit": return f"{PUSH_NAME[c.val]}({k[0].val.name},{nm(k[1])})"
    if c.val == "in" and k[0].op == "attr" and all(x.op == "lit" for x in k[1:]): return f"In({k[0].val.name}, [{','.join(map(nm, k[1:]))}])"
    if c.val in ("and", "or"): a, b = map(pushed, k); return a and b and f"{c.val.capitalize()}({a},{b})"
    if c.val == "not": a = pushed(k[0]); return a and f"Not({a})"
    if c.val in ("startswith", "endswith", "contains") and k[0].op == "attr" and k[1].op == "lit": return f"String{ {'startswith': 'StartsWith', 'endswith': 'EndsWith', 'contains': 'Contains'}[c.val]}({k[0].val.name},{k[1].val})"
def file_scan(planner, n, conds):
    """Read files: folders that a filter on a partition column rules out are never opened."""
    np = len(n.pcols); full = n.full; body, pattrs = full[:len(full) - np], full[len(full) - np:]; pids = {a.id for a in pattrs}
    split_ = [x for c in conds for x in conjuncts(c)]; pf = [c for c in split_ if c.refs() and c.refs() <= pids]; df_ = [c for c in split_ if c not in pf]
    test = mk_row([all_of(pf)], pattrs) if pf else None; files = [f for f in n.files if not test or test(n.pvals[f])[0]]
    want = [a for a in n.out if a.id not in pids]; read = StructType([StructField(a.name, a.dt) for a in body]) if n.fmt in ("csv", "text") else StructType([StructField(a.name, a.dt) for a in want]); src = body if n.fmt in ("csv", "text") else want
    idx = {a.id: i for i, a in enumerate(src)}; pidx = {a.id: i for i, a in enumerate(pattrs)}; get = [(False, idx[a.id]) if a.id in idx else (True, pidx[a.id]) for a in n.out]
    MB = 1 << 20; cost, cores = 4 * MB, planner.ctx.defaultParallelism; size = os.path.getsize; big = min(128 * MB, max(cost, sum(size(f) + cost for f in files) // cores)); parts, room = [], 0
    for f in sorted(files, key=lambda f: -size(f)):   # small files are packed together into one task. ponytail: big files are not split
        if not parts or room + size(f) > big: parts.append([]); room = 0
        parts[-1].append(f); room += size(f) + cost
    def compute(i):
        for f in parts[i]:
            p = n.pvals[f]
            for r in READ[n.fmt](f, read, n.opts): yield tuple([p[j] if part else r[j] for part, j in get])
    show = lambda cs: "[" + ", ".join(nm(c, True) for c in cs) + "]"; dirs = n.paths
    label = f"FileScan {n.fmt} [{','.join(map(str, n.out))}] Batched: {str(n.fmt == 'parquet').lower()}, DataFilters: {show(df_)}, Format: {n.fmt.upper() if n.fmt != 'parquet' else 'Parquet'}, Location: InMemoryFileIndex({len(dirs)} paths)[{', '.join('file:' + os.path.abspath(d) for d in dirs)}], PartitionFilters: {show(pf)}, PushedFilters: [{', '.join(filter(None, map(pushed, df_)))}], ReadSchema: {StructType([StructField(a.name, a.dt) for a in want]).simpleString()}"
    p = P(label, [], n.out, lambda: RDD(planner.ctx, [], compute, len(parts), "FileScanRDD")); return P("ColumnarToRow", [p], n.out, p.run) if n.fmt == "parquet" else p

class DataFrameReader:
    def __init__(self, spark): self._spark, self._fmt, self._opts, self._schema = spark, "parquet", {}, None
    def format(self, source): self._fmt = source.lower(); return self
    def option(self, key, value): self._opts[key] = value; return self
    def options(self, **options): self._opts.update(options); return self
    def schema(self, schema): t = as_type(schema); self._schema = t if isinstance(t, StructType) else throw(not_type("schema", "StructType or str", schema)); return self
    def load(self, path=None, format=None, schema=None, **options_):
        if format: self.format(format)
        if schema: self.schema(schema)
        self._opts.update({k: v for k, v in options_.items() if v is not None}); spark, fmt = self._spark, self._fmt; o = options(fmt, self._opts); paths = [path] if isinstance(path, str) else list(path or []) or throw(err(AnalysisException, "UNABLE_TO_INFER_SCHEMA", "A path is needed: load('folder').", "42KD9")); files = data_files(paths)
        pcols, pvals = folder_values(files, paths); s = self._schema
        if s is not None: pcols = [next((StructField(f.name, f.dataType) for f in s if f.name.lower() == c.name.lower()), c) for c in pcols]; body = [f for f in s if f.name.lower() not in {c.name.lower() for c in pcols}]
        elif fmt == "text": body = [StructField("value", STR)]
        elif fmt == "parquet":
            if not files: raise err(AnalysisException, "UNABLE_TO_INFER_SCHEMA", "Unable to infer schema for Parquet. It must be specified manually.", "42KD9")
            body = from_json_type(parquet_doc(files[0])["schema"]).fields
        else:   # Spark must read the files once more to find names and types: extra jobs
            with spark.sparkContext._action(f"read.{fmt} (to find the columns)"):
                if fmt == "csv": spark.sparkContext._job().append({"tasks": 1, "shuffled": 0})
                if fmt == "json" or o["inferschema"] == "true": spark.sparkContext._job().append({"tasks": max(1, min(len(files), spark.sparkContext.defaultParallelism)), "shuffled": 0})
                body = (infer_csv if fmt == "csv" else infer_json)(files, o).fields
        if any(f.name == "_corrupt_record" for f in body): raise todo("the column _corrupt_record")
        pvals = {f: tuple(x if x is None else x if lit_type(x) == c.dataType or not isinstance(c.dataType, AtomicType) else caster(STR, c.dataType)(text(x, lit_type(x))) for x, c in zip(v, pcols)) for f, v in pvals.items()}
        n = scan(None, StructType([StructField(f.name, f.dataType) for f in body + pcols]), "file", files=files, fmt=fmt, opts=o, pcols=[c.name for c in pcols], pvals=pvals, paths=paths); n.full = n.out; return DataFrame(n, spark)
    def csv(self, path, schema=None, sep=None, encoding=None, quote=None, escape=None, comment=None, header=None, inferSchema=None, **kw): return self.load(path, "csv", schema, sep=sep, encoding=encoding, quote=quote, escape=escape, comment=comment, header=header, inferSchema=inferSchema, **kw)
    def json(self, path, schema=None, **kw):
        if isinstance(path, RDD): raise todo("read.json of an RDD")
        return self.load(path, "json", schema, **kw)
    def parquet(self, *paths, **kw): return self.load(list(paths), "parquet", **kw)
    def text(self, paths, **kw): return self.load(paths, "text", **kw)
    def table(self, tableName): return self._spark.table(tableName)
    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        raise no_attr(f"read.{k}", "Use csv, json, parquet or text.")
class DataFrameWriter:
    def __init__(self, df): self._df, self._fmt, self._opts, self._mode, self._by, self._sort = df, "parquet", {}, "error", [], None
    def format(self, source): self._fmt = source.lower(); return self
    def option(self, key, value): self._opts[key] = value; return self
    def options(self, **options): self._opts.update(options); return self
    def mode(self, saveMode):
        if saveMode is None: return self
        if saveMode.lower() not in ("append", "overwrite", "ignore", "error", "errorifexists", "default"): raise err(IllegalArgumentException, "INVALID_SAVE_MODE", f"The specified save mode \"{saveMode}\" is invalid. Valid save modes include \"append\", \"overwrite\", \"ignore\", \"error\", \"errorifexists\", and \"default\".", "42000")
        self._mode = saveMode.lower(); return self
    def partitionBy(self, *cols): self._by = flat(cols); return self
    def save(self, path=None, format=None, mode=None, partitionBy=None, **options_):
        if format: self.format(format)
        if mode: self.mode(mode)
        if partitionBy: self.partitionBy(*([partitionBy] if isinstance(partitionBy, str) else partitionBy))
        self._opts.update({k: v for k, v in options_.items() if v is not None}); df, fmt = self._df, self._fmt; o = options(fmt, {k: v for k, v in self._opts.items()}); path = re.sub(r"^file:/*(?=/)", "", path); out = df._node.out
        by = [lookup(c, out).val for c in self._by]; at = {a.id: i for i, a in enumerate(out)}; body = [a for a in out if a.id not in {b.id for b in by}]
        if len({a.name.lower() for a in out}) < len(out): raise err(AnalysisException, "COLUMN_ALREADY_EXISTS", f"The column `{next(a.name for a in out if df.columns.count(a.name) > 1)}` already exists. Choose another name or rename the existing column.", "42711")
        if not body: raise err(AnalysisException, "ALL_PARTITION_COLUMNS_NOT_ALLOWED", "Cannot use all columns for partition columns.", "KD005")
        if fmt == "text" and [a.dt for a in body] != [STR]: raise err(AnalysisException, "_LEGACY_ERROR_TEMP_1286" if len(body) != 1 else "UNSUPPORTED_DATA_TYPE_FOR_DATASOURCE", f"Text data source supports only a single column of text, and you have {len(body)} columns.")
        if fmt == "csv":
            for a in body:
                if isinstance(a.dt, (ArrayType, MapType, StructType)): raise err(AnalysisException, "UNSUPPORTED_DATA_TYPE_FOR_DATASOURCE", f"The CSV datasource doesn't support the column `{a.name}` of the type \"{a.dt.simpleString().upper()}\".", "0A000")
        exists = os.path.exists(path)
        if exists and self._mode in ("error", "errorifexists", "default"): raise err(AnalysisException, "PATH_ALREADY_EXISTS", f"Path file:{os.path.abspath(path)} already exists. Set mode as \"overwrite\" to overwrite the existing path.", "42K04")
        if exists and self._mode == "ignore": return
        ctx = df.sparkSession.sparkContext
        with ctx._action(f"write.{fmt}"): parts = df._plan().run()._run()   # the rows are read before the old files go
        if exists and self._mode == "overwrite":
            if any(f.startswith(os.path.abspath(path) + os.sep) for f in map(os.path.abspath, [f for n in walk_nodes(df._node) if n.op == "scan" and n.kind == "file" for f in n.files])): raise err(AnalysisException, "UNSUPPORTED_OVERWRITE.PATH", f"Can't overwrite the target that is also being read from. The target path is \"file:{os.path.abspath(path)}\".", "42902")
            (shutil.rmtree if os.path.isdir(path) else os.remove)(path)
        os.makedirs(path, exist_ok=True); name = str(uuid.uuid4()); ext = {"csv": "csv", "json": "json", "parquet": "snappy.parquet", "text": "txt"}[fmt]; from urllib.parse import quote
        esc = lambda s: re.sub(r'["#%\'*/:=?\\\x7f{\[\]^\x01-\x1f]', lambda m: f"%{ord(m[0]):02X}", s); i_body = [at[a.id] for a in body]; wrote = False
        for i, rows in enumerate(parts):
            dirs = {}
            for r in rows: dirs.setdefault("".join(f"/{b.name}={esc(text(r[at[b.id]], b.dt)) if r[at[b.id]] not in (None, '') else '__HIVE_DEFAULT_PARTITION__'}" for b in by), []).append(tuple([r[j] for j in i_body]))
            if not dirs and (by or wrote or i < len(parts) - 1): continue
            for d, rs in (dirs or {"": []}).items(): os.makedirs(path + d, exist_ok=True); write_file(f"{path}{d}/part-{i:05d}-{name}{'.c000' if by else '-c000'}.{ext}", fmt, body, rs, o, self._opts); wrote = True
        open(f"{path}/_SUCCESS", "w").close()
    def csv(self, path, mode=None, header=None, sep=None, quote=None, escape=None, nullValue=None, **kw): self.save(path, "csv", mode, header=header, sep=sep, quote=quote, escape=escape, nullValue=nullValue, **kw)
    def json(self, path, mode=None, **kw): self.save(path, "json", mode, **kw)
    def parquet(self, path, mode=None, partitionBy=None, compression=None): self.save(path, "parquet", mode, partitionBy, compression=compression)
    def text(self, path, **kw): self.save(path, "text", **kw)
    def saveAsTable(self, name, format=None, mode=None, partitionBy=None, **kw):
        path = f"spark-warehouse/{name.lower().split('.')[-1]}"; mode = mode or self._mode
        if mode in ("error", "errorifexists", "default") and os.path.exists(path): raise err(AnalysisException, "TABLE_OR_VIEW_ALREADY_EXISTS", f"Cannot create table or view `default`.`{name}` because it already exists.", "42P07")
        self.save(path, format, mode, partitionBy, **kw); spark = self._df.sparkSession; r = DataFrameReader(spark).format(self._fmt).options(**{k: v for k, v in self._opts.items()}); r = r.schema(self._df.schema) if self._fmt != "parquet" else r; r.load(path).createOrReplaceTempView(name.split(".")[-1])
    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        raise no_attr(f"write.{k}", "Use csv, json, parquet or text.")
def write_file(path, fmt, cols, rows, o, given):
    iso = lambda v: v.strftime("%Y-%m-%dT%H:%M:%S.") + (f"{v.microsecond:06d}"[:3] if v.microsecond % 1000 == 0 else f"{v.microsecond:06d}") + "Z"
    stamp = lambda v, t: date_format(v, o["dateformat"]) if t == DATE and o.get("dateformat") else text(v, t) if t == DATE else date_format(v, o["timestampformat"]) if o.get("timestampformat") else iso(v)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if fmt == "parquet": f.write(json.dumps({"note": STAND_IN, "schema": StructType([StructField(a.name, a.dt) for a in cols]).jsonValue(), "rows": len(rows), "columns": [[pack(r[i], a.dt) for r in rows] for i, a in enumerate(cols)]}))
        elif fmt == "text": f.writelines((r[0] or "") + "\n" for r in rows)
        elif fmt == "json":
            def j(v, t):
                if isinstance(t, (DateType, TimestampType)): return json.dumps(stamp(v, t))
                if isinstance(t, StructType): return "{" + ",".join(f"{json.dumps(x.name, ensure_ascii=False)}:{j(y, x.dataType)}" for x, y in zip(t, v) if y is not None or keep) + "}" if v is not None else "null"
                if v is None: return "null"
                if isinstance(t, ArrayType): return "[" + ",".join(j(x, t.elementType) for x in v) + "]"
                if isinstance(t, MapType): return "{" + ",".join(f"{json.dumps(text(k, t.keyType), ensure_ascii=False)}:{j(x, t.valueType)}" for k, x in v.items()) + "}"
                s = text(v, t); return json.dumps(s, ensure_ascii=False) if isinstance(t, StringType) or is_flt(t) and (v != v or math.isinf(v)) else s
            keep = o["ignorenullfields"] == "false"; top = StructType([StructField(a.name, a.dt) for a in cols]); f.writelines(j(r, top) + "\n" for r in rows)
        else:
            q, e, sep = o["quote"], o["escape"], o["sep"]; null = given.get("nullValue", "")
            def cell(s): return q + s.replace(q, e + q) + q if q and (s == "" or any(c in s for c in (sep, q, "\n", "\r"))) else s
            if o["header"] == "true": f.write(sep.join(cell(a.name) for a in cols) + "\n")
            f.writelines(sep.join(null if v is None else cell(stamp(v, a.dt) if a.dt in (DATE, TS) else text(v, a.dt)) for v, a in zip(r, cols)) + "\n" for r in rows)

# ---------------------------------------------------------------- the session
CONF = {"spark.sql.shuffle.partitions": "200", "spark.sql.adaptive.enabled": "true", "spark.sql.adaptive.coalescePartitions.enabled": "true", "spark.sql.autoBroadcastJoinThreshold": "10485760", "spark.sql.join.preferSortMergeJoin": "true", "spark.sql.ansi.enabled": "true", "spark.sql.session.timeZone": "UTC", "spark.master": "local[2]", "spark.app.name": "minispark"}
FIXED = {"spark.sql.ansi.enabled": ("true", "ANSI mode is always on here, as it is by default in Spark 4."), "spark.sql.session.timeZone": ("utc", "Times are always in UTC here."), "spark.sql.join.preferSortMergeJoin": ("true", "")}
HARMLESS = ("spark.sql.execution.arrow", "spark.sql.repl", "spark.sql.warehouse", "spark.sql.extensions", "spark.sql.catalog", "spark.sql.debug", "spark.sql.ui", "spark.sql.execution.pythonUDF")
class RuntimeConfig:
    def __init__(self, d): self._d = d
    def get(self, key, default=REQUIRED):
        if key in self._d: return self._d[key]
        if default is REQUIRED: raise err(SparkNoSuchElementException, "SQL_CONF_NOT_FOUND", f'The SQL config "{key}" cannot be found. Please verify that the config exists.', "42K0I")
        return default
    def set(self, key, value):
        v = str(value).lower() if isinstance(value, bool) else str(value)
        if key in FIXED and v.lower() not in (FIXED[key][0], "etc/utc", "gmt", "z"): raise todo(f"{key} = {v}", FIXED[key][1])
        if key.startswith("spark.sql.") and key not in CONF and not key.startswith(HARMLESS): raise todo(f"the setting {key}", f"It knows: {', '.join(k for k in CONF if k.startswith('spark.sql') and k not in FIXED)}.")
        if key == "spark.sql.shuffle.partitions" and not (v.isdigit() and int(v) > 0): raise err(IllegalArgumentException, "INVALID_CONF_VALUE.REQUIREMENT", f"The value '{v}' in the config \"{key}\" is invalid. The value of {key} must be positive.", "22022")
        self._d[key] = v
    def unset(self, key): self._d.pop(key, None); self._d.update({key: CONF[key]} if key in CONF else {})
    def isModifiable(self, key): return key.startswith("spark.sql.")
class Builder:
    def __init__(self): self._o = {}
    def appName(self, name): return self.config("spark.app.name", name)
    def master(self, master): return self.config("spark.master", master)
    def config(self, key=None, value=None, conf=None, *, map=None):
        for k, v in (map or {key: value}).items() if key or map else (conf.getAll() if conf else ()): self._o[k] = v
        return self
    def enableHiveSupport(self): return self
    def getOrCreate(self):
        o, self._o = self._o, {}; s = SparkSession._active
        if s is None: s = SparkSession._active = SparkSession(o)
        else: [s.conf.set(k, v) for k, v in o.items() if k not in ("spark.master",)]
        return s
    def __getattr__(self, k): raise no_attr(f"builder.{k}")
class SparkConf:
    def __init__(self, loadDefaults=True): self._d = {}
    def set(self, k, v): self._d[k] = str(v); return self
    def setAppName(self, v): return self.set("spark.app.name", v)
    def setMaster(self, v): return self.set("spark.master", v)
    def getAll(self): return list(self._d.items())
    def get(self, k, default=None): return self._d.get(k, default)
class _NewBuilder:
    def __get__(self, obj, cls): return Builder()
def infer(v):
    """The Spark type of a Python value in createDataFrame."""
    if v is None: return NUL
    if isinstance(v, bool): return BOOL
    if isinstance(v, int): return LONG
    if isinstance(v, Decimal): return DecimalType(38, 18)
    if isinstance(v, dict):
        a, b = NUL, NUL
        for k, x in v.items(): a, b = merge_types(a, infer(k)), merge_types(b, infer(x))
        return MapType(a, b)
    if isinstance(v, list): return ArrayType(functools.reduce(merge_types, map(infer, v), NUL))
    if isinstance(v, tuple): names = getattr(v, "__fields__", None) or getattr(v, "_fields", None) or [f"_{i}" for i in range(1, len(v) + 1)]; return StructType([StructField(n, infer(x)) for n, x in zip(names, v)])
    if isinstance(v, (float, str, dt.date, bytes, bytearray)): return lit_type(v)
    raise err(PySparkTypeError, "UNSUPPORTED_DATA_TYPE", f"Unsupported DataType `{type(v).__name__}`.")
def merge_types(a, b):
    if isinstance(a, NullType) or a == b: return b
    if isinstance(b, NullType): return a
    if isinstance(a, AtomicType) and isinstance(b, StringType): return b
    if isinstance(a, StringType) and isinstance(b, AtomicType): return a
    if type(a) is not type(b): raise err(PySparkTypeError, "CANNOT_MERGE_TYPE", f"Can not merge type `{type(a).__name__}` and `{type(b).__name__}`.")
    if isinstance(a, StructType): m = {f.name: f.dataType for f in b}; out = [StructField(f.name, merge_types(f.dataType, m.get(f.name, NUL))) for f in a]; return StructType(out + [f for f in b if f.name not in a.names])
    if isinstance(a, ArrayType): return ArrayType(merge_types(a.elementType, b.elementType))
    return MapType(merge_types(a.keyType, b.keyType), merge_types(a.valueType, b.valueType)) if isinstance(a, MapType) else a
def has_null_type(t): return isinstance(t, NullType) or any(map(has_null_type, [f.dataType for f in t] if isinstance(t, StructType) else [t.elementType] if isinstance(t, ArrayType) else [t.keyType, t.valueType] if isinstance(t, MapType) else []))
def taker(t, null=True, name=None):
    """Checks one Python value against its Spark type, as createDataFrame does, and gives the value that is stored."""
    field = f"field {name}: " if name else ""; tail = "_WITH_NAME" if name else ""
    def bad(v): raise err(PySparkTypeError, "FIELD_DATA_TYPE_UNACCEPTABLE" + tail, f"{field}{t} can not accept object {v!r} in type {type(v)}.")
    want = {StringType: object, BooleanType: bool, DateType: dt.date, TimestampType: dt.datetime, BinaryType: (bytes, bytearray), FloatType: float, DoubleType: float, DecimalType: Decimal, ArrayType: (list, tuple), MapType: dict, StructType: (tuple, list, dict)}.get(type(t), int)
    if isinstance(t, StructType): subs = [taker(f.dataType, f.nullable, f"{f.name} in {name}" if name else f.name) for f in t]
    elif isinstance(t, ArrayType): sub = taker(t.elementType, t.containsNull, f"element in array {name}")
    elif isinstance(t, MapType): ks, vs = taker(t.keyType, False, f"key of map {name}"), taker(t.valueType, t.valueContainsNull, f"value of map {name}")
    def f(v):
        if v is None:
            if not null: raise err(PySparkValueError, "FIELD_NOT_NULLABLE" + tail, f"{field}This field is not nullable, but got None.")
            return None
        if hasattr(v, "item") and not isinstance(v, (str, bytes)): v = v.item()
        if not isinstance(v, want) or isinstance(v, bool) and t != BOOL and t != STR or t == DATE and isinstance(v, dt.datetime): return bad(v)
        if is_int(t):
            if not -(1 << t.bits - 1) <= v < 1 << t.bits - 1: raise err(PySparkValueError, "VALUE_OUT_OF_BOUNDS" , f"Value for `obj` must be between {-(1 << t.bits - 1)} and {(1 << t.bits - 1) - 1} (inclusive), got {v}")
            return v
        if t == STR: return v if isinstance(v, str) else text(v, infer(v)) if not isinstance(v, (list, dict, tuple)) else throw(todo("a list or dict in a column of text"))
        if t == TS: return v.astimezone(dt.timezone.utc).replace(tzinfo=None) if v.tzinfo else v
        if t == FLOAT: return f32(v)
        if is_dec(t):
            x = fit(v, t); return x if x is not None else throw(_range_error(v, t))
        if isinstance(t, ArrayType): return [sub(x) for x in v]
        if isinstance(t, MapType): return {ks(a): vs(b) for a, b in v.items()}
        if isinstance(t, StructType):
            if isinstance(v, dict): v = [v.get(n) for n in t.names]
            elif len(v) != len(subs): raise err(PySparkValueError, "FIELD_STRUCT_LENGTH_MISMATCH" + tail, f"{field}Length of object ({len(v)}) does not match with length of fields ({len(subs)}).")
            return mkrow(t.names, [g(x) for g, x in zip(subs, v)])
        return v
    return f
class Catalog:
    def __init__(self, spark): self._s = spark
    def dropTempView(self, viewName): return self._s._views.pop(viewName.lower(), None) is not None
    def tableExists(self, tableName, dbName=None): return tableName.lower().split(".")[-1] in self._s._views
    def clearCache(self): [setattr(n, "cache", None) for n in self._s._caches]; self._s._caches.clear()
    def isCached(self, tableName): return self._s.table(tableName).is_cached
    def cacheTable(self, tableName): n = self._s._views[tableName.lower()]; n.cache = Cache(self._s, n, StorageLevel.MEMORY_AND_DISK_DESER); self._s._caches.append(n)
    def uncacheTable(self, tableName): self._s._views[tableName.lower()].cache = None
    def listTables(self, dbName=None): return [Row(name=n, catalog=None, namespace=[], description=None, tableType="TEMPORARY", isTemporary=True) for n in sorted(self._s._views)]
    def __getattr__(self, k): raise no_attr(f"spark.catalog.{k}")
class UDFRegistration:
    def __init__(self, spark): self._s = spark
    def register(self, name, f, returnType=None): u = UserFunction(f.func if isinstance(f, UserFunction) else f, returnType or (f.returnType if isinstance(f, UserFunction) else STR), name); self._s._udfs[name.lower()] = u; return u
class SparkSession:
    """Start here: spark = SparkSession.builder.getOrCreate()."""
    _active = None; builder = _NewBuilder(); Builder = Builder; version = "4.3.0"
    def __init__(self, o=None):
        d = dict(CONF); self.conf = RuntimeConfig(d); [self.conf.set(k, v) for k, v in (o or {}).items()]
        self._views, self._udfs, self._caches = {}, {}, []; self.sparkContext = SparkContext(self, d); self.catalog = Catalog(self); self.udf = UDFRegistration(self)
    @classmethod
    def getActiveSession(cls): return cls._active
    active = getActiveSession
    def stop(self): SparkSession._active = None
    def newSession(self): return self
    def __enter__(self): return self
    def __exit__(self, *a): self.stop()
    read = property(lambda s: DataFrameReader(s))
    def table(self, tableName):
        n = self._views.get(tableName.lower().split(".")[-1])
        if n is None: raise err(AnalysisException, "TABLE_OR_VIEW_NOT_FOUND", f"The table or view `{tableName}` cannot be found. Verify the spelling and correctness of the schema and catalog.", "42P01")
        return DataFrame(renew(n), self)
    def sql(self, sqlQuery, args=None, **kw):
        if args or kw: raise todo("sql() with arguments")
        p = Parser(sqlQuery, self)
        if len(p.toks) == 1: raise ParseException("\n[PARSE_EMPTY_STATEMENT] Syntax error, unexpected empty statement. SQLSTATE: 42617", "PARSE_EMPTY_STATEMENT")
        if not p.peek("select", "with", "values", "("):
            if p.peek(*"create drop insert update delete merge show describe desc explain use set cache uncache refresh alter truncate analyze from table".split()): raise todo(f"the SQL command {p.toks[0][1].upper()}", "Use SELECT. For views call df.createOrReplaceTempView('name').")
            raise p.bad()
        p.dry = True; p.query(); p.end(); p.dry, p.i = False, 0; return DataFrame(p.query().but(sel=None), self)
    def range(self, start, end=None, step=1, numPartitions=None):
        r = range(0, start, step) if end is None else range(start, end, step); n = scan(r, StructType([StructField("id", LONG, False)]), "range", slices=numPartitions or self.sparkContext.defaultParallelism); return DataFrame(n, self)
    def createDataFrame(self, data, schema=None, samplingRatio=None, verifySchema=True):
        if isinstance(data, DataFrame): raise err(PySparkTypeError, "INVALID_TYPE", "Argument `data` should not be a DataFrame.")
        if isinstance(schema, str): schema = as_type(schema)
        if type(data).__module__.startswith("pandas"): return self._from_pandas(data, schema)
        if type(data).__name__ == "ndarray": raise todo("createDataFrame from a NumPy array", "Use pd.DataFrame(array) or array.tolist().")
        rdd = data if isinstance(data, RDD) else None; rows = None if rdd else list(data); wrap = False
        if isinstance(schema, DataType) and not isinstance(schema, StructType): schema = StructType([StructField("value", schema)]); wrap = True
        if schema is None or isinstance(schema, (list, tuple)):
            names = list(schema) if schema is not None else None
            if rdd is None and not rows: raise err(PySparkValueError, "CANNOT_INFER_EMPTY_SCHEMA", "Can not infer schema from an empty dataset.")
            def row_type(r):
                if isinstance(r, dict): return StructType([StructField(k, infer(v)) for k, v in sorted(r.items())])
                if not isinstance(r, (tuple, list)):
                    if hasattr(r, "__dict__") and not isinstance(r, type): r = r.__dict__; return row_type(r)
                    raise err(PySparkTypeError, "CANNOT_INFER_SCHEMA_FOR_TYPE", f"Can not infer schema for type: `{type(r).__name__}`.")
                t = infer(tuple(r) if isinstance(r, list) else r)
                if names and not hasattr(r, "__fields__") and not hasattr(r, "_fields"): t = StructType([StructField(names[i] if i < len(names) else f"_{i + 1}", f.dataType) for i, f in enumerate(t)])
                return t
            t = functools.reduce(merge_types, map(row_type, rows if rdd is None else [x for x in rdd.take(100)])); 
            if has_null_type(t): raise err(PySparkValueError, "CANNOT_DETERMINE_TYPE", "Some of types cannot be determined after inferring.")
            if names: t = StructType([StructField(names[i] if i < len(names) else f.name, f.dataType) for i, f in enumerate(t)]) if len(names) <= len(t) else throw(IndexError("list index out of range"))
            schema = t; inferred = True
        else: inferred = False
        check = taker(schema, False); old = None
        def conv(r):
            if wrap: r = (r,)
            if inferred and isinstance(r, dict): r = tuple(r.get(n) for n in keys_)
            elif inferred and isinstance(r, tuple) and hasattr(r, "__fields__") and not names: m = dict(zip(r.__fields__, r)); r = [m.get(n) for n in schema.names] if r.__fields__ != schema.names else r
            elif hasattr(r, "__dict__") and not isinstance(r, (tuple, list, dict)): r = [r.__dict__.get(n) for n in schema.names]
            elif not isinstance(r, (tuple, list, dict)): raise err(PySparkTypeError, "FIELD_DATA_TYPE_UNACCEPTABLE", f"{schema} can not accept object {r!r} in type {type(r)}.")
            elif inferred and len(r) != len(schema): raise err(IllegalArgumentException, "STRUCT_ARRAY_LENGTH_MISMATCH", f"Input row doesn't have expected number of values required by the schema. {len(schema)} fields are required while {len(r)} values are provided.", "2201E")
            return tuple(check(r))
        keys_ = sorted({k for r in rows or [] if isinstance(r, dict) for k in r}) if inferred else None
        r = self.sparkContext.parallelize([conv(x) for x in rows]) if rdd is None else rdd.map(conv)
        return DataFrame(scan(r, schema, "rdd"), self)
    def _from_pandas(self, pdf, schema):
        import pandas as pd
        kinds = {"int64": LONG, "int32": INT, "int16": ShortType(), "int8": ByteType(), "float64": DOUBLE, "float32": FLOAT, "bool": BOOL, "uint8": ShortType(), "uint16": INT, "uint32": LONG}; fields, cols = [], []
        given = schema if isinstance(schema, StructType) else None; names = given.names if given else list(schema) if schema else [str(c) for c in pdf.columns]
        for i, n in enumerate(names):
            s = pdf.iloc[:, i]; d = str(s.dtype)
            if d.startswith("datetime64"): vals, t = [None if x is pd.NaT else x.to_pydatetime() for x in (s.dt.tz_convert("UTC").dt.tz_localize(None) if s.dt.tz is not None else s)], TS
            elif d in kinds: vals, t = s.tolist(), kinds[d]
            elif d in ("object", "str", "string"): vals = [None if x is None or x is pd.NA or x is pd.NaT or isinstance(x, float) and x != x else x for x in s.tolist()]; t = functools.reduce(merge_types, map(infer, vals), NUL)
            else: raise todo(f"a pandas column of type {d}", "Change it first with astype.")
            if d in ("float64", "float32"): vals = [None if x != x else x for x in vals]
            if given:
                g = given.fields[i]; f = caster(t, g.dataType) if t != NUL and t != g.dataType else lambda v: v; vals = [None if v is None else f(v) for v in vals]; fields.append(g)
            else: fields.append(StructField(n, STR if t == NUL else t)); take = taker(fields[-1].dataType); vals = [take(v) for v in vals]
            cols.append(vals)
        return DataFrame(scan(list(zip(*cols)) if cols else [], StructType(fields), "local"), self)
    def lastJob(self):
        """A teaching extra of minispark; real Spark shows this in its web page. Prints what the last action did and returns the numbers."""
        log = self.sparkContext._log; jobs = [j for j in log["jobs"] if j]; stages = [s for j in jobs for s in j]
        r = {"action": log["action"], "jobs": len(jobs), "stages": len(stages), "tasks": sum(s["tasks"] for s in stages), "shuffled_rows": sum(s["shuffled"] for s in stages)}
        print(f"Last action: {r['action'] or 'none yet'} (lastJob is a minispark extra, not part of Spark)\njobs: {r['jobs']}, stages: {r['stages']}, tasks: {r['tasks']}, shuffled rows: {r['shuffled_rows']}")
        for i, j in enumerate(jobs):
            for s in j: print(f"  job {i}: a stage with {s['tasks']} task{'s' * (s['tasks'] != 1)}" + (f" that wrote {s['shuffled']} rows for a shuffle" if s["shuffled"] else ""))
        return r
    def __getattr__(self, k):
        if k.startswith("_"): raise AttributeError(k)
        raise no_attr(f"spark.{k}")

# ---------------------------------------------------------------- make `import pyspark` find this file
def install():
    """Register the names of PySpark. Nothing happens if the real PySpark is already loaded."""
    if "pyspark" in sys.modules and getattr(sys.modules["pyspark"], "__name__", "") == "pyspark" and hasattr(sys.modules["pyspark"], "__path__") and not getattr(sys.modules["pyspark"], "minispark", None): return
    g = globals(); types_ = {k: v for k, v in g.items() if isinstance(v, type) and issubclass(v, DataType) and k not in ("IntervalType",)}; errors = {k: v for k, v in g.items() if isinstance(v, type) and issubclass(v, PySparkException)}
    sql = dict(SparkSession=SparkSession, DataFrame=DataFrame, Column=Column, Row=Row, Window=Window, WindowSpec=WindowSpec, GroupedData=GroupedData, functions=F, DataFrameReader=DataFrameReader, DataFrameWriter=DataFrameWriter)
    mods = {"pyspark": dict(SparkContext=SparkContext, SparkConf=SparkConf, StorageLevel=StorageLevel, RDD=RDD, Row=Row, Broadcast=Broadcast, Accumulator=Accumulator, __version__="4.3.0", minispark=True), "pyspark.sql": sql, "pyspark.sql.types": {**types_, "Row": Row}, "pyspark.sql.window": dict(Window=Window, WindowSpec=WindowSpec), "pyspark.sql.dataframe": dict(DataFrame=DataFrame), "pyspark.sql.column": dict(Column=Column), "pyspark.sql.session": dict(SparkSession=SparkSession), "pyspark.errors": errors, "pyspark.sql.utils": errors, "pyspark.storagelevel": dict(StorageLevel=StorageLevel), "pyspark.rdd": dict(RDD=RDD, portable_hash=portable_hash)}
    for name, d in mods.items():
        m = pytypes.ModuleType(name, "minispark, a small teaching version of PySpark"); m.__dict__.update(d); m.__path__ = []
        sys.modules[name] = m; m.__getattr__ = (lambda name: lambda k: throw(AttributeError(k) if k.startswith("__") else todo(f"{name}.{k}")))(name)
    sys.modules["pyspark.sql.functions"] = F; F.__path__ = []
    for name in list(mods) + ["pyspark.sql.functions"]:
        if "." in name: p, _, c = name.rpartition("."); setattr(sys.modules[p], c, sys.modules[name])
install()
