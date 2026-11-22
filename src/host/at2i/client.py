import base64
import json
import urllib.error
import urllib.request

DEFAULT_PORT = 8081


class ClientError(Exception):
    pass


def endpoint(host, port=DEFAULT_PORT, path="/"):
    if host.startswith("http://") or host.startswith("https://"):
        return "%s%s" % (host.rstrip("/"), path)
    return "http://%s:%d%s" % (host, port, path)


def request(host, path, token="", method="GET", payload=None, timeout=600, port=DEFAULT_PORT, headers=None):
    url = endpoint(host, port, path)
    data = None
    request_headers = dict(headers) if headers else {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    if token:
        request_headers["Authorization"] = "Bearer %s" % token
    headers = request_headers
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.read(), response.status
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        raise ClientError("%s %s -> %s %s" % (method, path, error.code, body))
    except urllib.error.URLError as error:
        raise ClientError("%s %s -> %s" % (method, path, error.reason))


def health(host, token="", port=DEFAULT_PORT):
    body, _ = request(host, "/health", token=token, port=port)
    return json.loads(body.decode("utf-8"))


def result(host, token="", port=DEFAULT_PORT):
    body, _ = request(host, "/result.json", token=token, port=port)
    return json.loads(body.decode("utf-8"))


def generate(host, prompt, token="", steps=4, seed=42, width=512, height=512, port=DEFAULT_PORT):
    payload = {
        "prompt": prompt,
        "steps": steps,
        "seed": seed,
        "width": width,
        "height": height,
    }
    body, _ = request(
        host,
        "/v1/images/generations",
        token=token,
        method="POST",
        payload=payload,
        port=port,
    )
    answer = json.loads(body.decode("utf-8"))
    items = answer.get("data") or []
    if not items:
        raise ClientError("the device answered without image data")
    encoded = items[0].get("b64_json")
    if not encoded:
        raise ClientError("the device answered without b64_json")
    return base64.b64decode(encoded), answer


def image(host, token="", port=DEFAULT_PORT):
    body, _ = request(host, "/image.png", token=token, port=port)
    return body