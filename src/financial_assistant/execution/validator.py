"""Static allow-list check for generated Pandas code.

The AST check is a *first* layer only. Code that passes is still executed in a separate
worker process with restricted builtins, no network sockets, a wall-clock timeout and a
copy of the data (see ``runner.py``). The rules follow the defence-in-depth approach of
PandasAI's code cleaning step and of Spider/BIRD style execution harnesses: no imports,
no dunder access, no file/network I/O and a mandatory ``result`` variable.
"""

import ast

ALLOWED_GLOBALS = {"df", "dfy", "pd", "np", "result"}
SAFE_BUILTINS = {
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len",
    "list", "map", "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum",
    "tuple", "zip", "filter", "None", "True", "False",
}
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help", "dir", "type",
    "memoryview", "object", "super", "classmethod", "staticmethod", "property", "os", "sys",
    "subprocess", "socket", "shutil", "pathlib", "importlib", "builtins", "pickle",
}
# I/O, dynamic evaluation and interpreter escape hatches on pandas/numpy objects.
FORBIDDEN_ATTRIBUTES = {
    "eval", "query", "to_pickle", "to_csv", "to_excel", "to_parquet", "to_sql", "to_hdf",
    "to_feather", "to_stata", "to_clipboard", "to_latex", "to_html", "to_json", "to_markdown",
    "to_xml", "to_gbq", "to_orc", "read_csv", "read_excel", "read_parquet", "read_pickle",
    "read_sql", "read_json", "read_html", "read_table", "read_fwf", "read_hdf", "read_feather",
    "read_clipboard", "read_xml", "read_sas", "read_spss", "read_stata", "read_orc",
    "load", "save", "savez", "savetxt", "loadtxt", "fromfile", "tofile", "genfromtxt",
    "memmap", "ctypeslib", "set_option", "options", "io", "testing", "api", "lib", "core",
    "system", "popen", "pipe",
    # file writers / readers reachable without a read_/to_ prefix
    "savefig", "plot", "style", "ExcelWriter", "HDFStore", "dump", "dumps", "fromregex", "DataSource",
    "f2py", "distutils", "util", "plotting", "describe_option", "reset_option", "option_context",
    # str.format can reach attributes through "{0.attr}" replacement fields
    "format", "format_map",
}
# Any other read_*/to_* attribute is treated as I/O unless it is a known in-memory conversion.
SAFE_CONVERSIONS = {
    "to_numpy", "to_dict", "to_list", "to_frame", "to_period", "to_timestamp", "to_datetime",
    "to_numeric", "to_string", "to_records", "to_series", "to_flat_index", "to_timedelta", "to_offset",
    "to_pydatetime", "to_julian_date", "to_tuples",
}
# Generated code runs in a persistent worker: shared modules must never be modified.
PROTECTED_ROOTS = {"pd", "np"}
ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Name, ast.Load,
    ast.Store, ast.Del, ast.Constant, ast.Attribute, ast.Subscript, ast.Slice, ast.Call,
    ast.keyword, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.If,
    ast.For, ast.comprehension, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Lambda, ast.arguments, ast.arg, ast.Starred,
    ast.JoinedStr, ast.FormattedValue, ast.Pass, ast.operator, ast.unaryop, ast.boolop,
    ast.cmpop, ast.expr_context,
)
MAX_CODE_CHARS = 6000


class CodeValidationError(ValueError):
    """Generated code violates the execution contract."""


STRING_DISPATCH_NAMES = {"eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "pipe"}


def _forbidden_method_name(text: str) -> bool:
    return (text in FORBIDDEN_ATTRIBUTES or text in STRING_DISPATCH_NAMES
            or (text.startswith(("read_", "to_")) and len(text) > 3 and text.isidentifier()
                and text not in SAFE_CONVERSIONS))


def _root_name(node):
    """Leftmost name of an attribute/subscript chain (``np`` for ``np.linalg.norm``)."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def validate_code(code: str) -> ast.Module:
    """Return the parsed module or raise ``CodeValidationError`` with a Vietnamese reason."""
    if not isinstance(code, str) or not code.strip():
        raise CodeValidationError("Mã rỗng.")
    if len(code) > MAX_CODE_CHARS:
        raise CodeValidationError("Mã vượt giới hạn độ dài.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise CodeValidationError(f"Lỗi cú pháp dòng {exc.lineno}: {exc.msg}") from None
    assigned = set()
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise CodeValidationError(f"Cấu trúc không được phép: {type(node).__name__}.")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in FORBIDDEN_NAMES:
                raise CodeValidationError(f"Tên không được phép: {node.id}.")
            if isinstance(node.ctx, ast.Store):
                assigned.add(node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES or (
                    node.attr.startswith(("read_", "to_")) and node.attr not in SAFE_CONVERSIONS):
                raise CodeValidationError(f"Thuộc tính không được phép: {node.attr}.")
            if isinstance(node.ctx, (ast.Store, ast.Del)) and _root_name(node) in PROTECTED_ROOTS:
                raise CodeValidationError(f"Không được sửa module dùng chung: {_root_name(node)}.")
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if _root_name(node) in PROTECTED_ROOTS:
                raise CodeValidationError(f"Không được sửa module dùng chung: {_root_name(node)}.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "__" in node.value:
                raise CodeValidationError("Chuỗi chứa '__' không được phép.")
            # pandas dispatches strings to methods (df.apply("to_pickle", path=...), df.agg("query", ...)):
            # a literal naming a forbidden method is as dangerous as the attribute itself.
            if _forbidden_method_name(node.value.strip()):
                raise CodeValidationError(f"Chuỗi trỏ tới hàm không được phép: {node.value.strip()}.")
        elif isinstance(node, ast.arg):
            assigned.add(node.arg)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in ALLOWED_GLOBALS | SAFE_BUILTINS | assigned:
                raise CodeValidationError(f"Tên chưa được định nghĩa hoặc không được phép: {node.id}.")
    if "result" not in assigned:
        raise CodeValidationError("Mã phải gán kết quả cuối cùng vào biến `result`.")
    return tree
