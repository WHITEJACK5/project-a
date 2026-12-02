import httpx
spec = httpx.get("http://127.0.0.1:8000/openapi.json").json()
for path, methods in spec["paths"].items():
    print(path, list(methods))