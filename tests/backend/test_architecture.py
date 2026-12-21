import ast
from pathlib import Path

from app import retrieval


def test_backend_services_do_not_depend_on_request_handlers():
    folder = Path(retrieval.__file__).parent
    routers = {"main", "chat", "documents", "retrieval"}
    for name in ("config", "schemas", "bge", "db", "embeddings", "gating", "multihop", "qwen"):
        path = folder / (name + ".py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom):
                imports = {node.module or ""}
                if node.module in (None, "app"):
                    imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                imports = {alias.name for alias in node.names}
            else:
                continue
            for module in imports:
                if module == "sessions":
                    assert name == "embeddings" and [a.name for a in node.names] == ["authorize_session"]
                assert module.removeprefix("app.").split(".")[0] not in routers, (name, module)
