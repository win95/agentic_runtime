#!/usr/bin/env python3
"""Expose a localhost-only MCP/HTTP endpoint to Docker containers.

Usage:
  LISTEN_HOST=10.200.2.1 LISTEN_PORT=18008 TARGET_HOST=127.0.0.1 TARGET_PORT=8008 \
    python3 scripts/mcp_host_proxy.py

The proxy rewrites the Host header so upstream localhost-only checks pass.
"""
import asyncio
import os

LISTEN_HOST = os.environ.get("LISTEN_HOST", "10.200.2.1")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "18008"))
TARGET_HOST = os.environ.get("TARGET_HOST", "127.0.0.1")
TARGET_PORT = int(os.environ.get("TARGET_PORT", "8008"))

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}


async def read_headers(reader):
    raw = b""
    while b"\r\n\r\n" not in raw:
        chunk = await reader.read(4096)
        if not chunk:
            return None, b""
        raw += chunk
        if len(raw) > 65536:
            return None, b""
    head, rest = raw.split(b"\r\n\r\n", 1)
    lines = head.decode("iso-8859-1").split("\r\n")
    request = lines[0]
    headers = []
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers.append((k.strip(), v.strip()))
    return (request, headers), rest


async def handle(client_r, client_w):
    try:
        parsed, rest = await read_headers(client_r)
        if not parsed:
            client_w.close()
            await client_w.wait_closed()
            return
        request_line, headers = parsed
        method, path, version = request_line.split(" ", 2)

        cl = None
        for k, v in headers:
            if k.lower() == "content-length":
                cl = int(v)
                break
        body = rest
        if cl is not None:
            while len(body) < cl:
                chunk = await client_r.read(min(65536, cl - len(body)))
                if not chunk:
                    break
                body += chunk
            body = body[:cl]
        else:
            body = b""

        try:
            up_r, up_w = await asyncio.open_connection(TARGET_HOST, TARGET_PORT)
        except Exception:
            msg = b"Bad gateway"
            resp = (f"HTTP/1.1 502 Bad Gateway\r\nContent-Length: {len(msg)}\r\n"
                    f"Connection: close\r\n\r\n").encode() + msg
            client_w.write(resp)
            await client_w.drain()
            client_w.close()
            await client_w.wait_closed()
            return

        out = [f"{method} {path} {version}\r\n".encode()]
        seen_host = False
        for k, v in headers:
            lk = k.lower()
            if lk in HOP_BY_HOP:
                if lk == "host":
                    out.append(f"Host: {TARGET_HOST}:{TARGET_PORT}\r\n".encode())
                    seen_host = True
                continue
            out.append(f"{k}: {v}\r\n".encode())
        if not seen_host:
            out.append(f"Host: {TARGET_HOST}:{TARGET_PORT}\r\n".encode())
        out.append(f"Content-Length: {len(body)}\r\n".encode())
        out.append(b"Connection: close\r\n\r\n")
        out.append(body)
        up_w.write(b"".join(out))
        await up_w.drain()

        while True:
            chunk = await up_r.read(65536)
            if not chunk:
                break
            client_w.write(chunk)
            await client_w.drain()
    except Exception:
        pass
    finally:
        try:
            client_w.close()
            await client_w.wait_closed()
        except Exception:
            pass


async def main():
    server = await asyncio.start_server(handle, LISTEN_HOST, LISTEN_PORT)
    addrs = ", ".join(str(s.getsockname()) for s in server.sockets or [])
    print(f"proxy {addrs} -> {TARGET_HOST}:{TARGET_PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
