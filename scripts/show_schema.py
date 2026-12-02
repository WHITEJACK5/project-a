import httpx, json

spec = httpx.get("http://127.0.0.1:8000/openapi.json").json()
body = spec["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]["schema"]
print(json.dumps(body, indent=2))
print()
print(json.dumps(spec.get("components", {}).get("schemas", {}), indent=2)[:4000])