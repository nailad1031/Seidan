# Security Policy

## Default Security Model

Seidan is designed as a **local-first** inference server:

- **Loopback by default**: The API server binds to `127.0.0.1` by default.
- **LAN / non-loopback binding requires authentication**: Binding to `0.0.0.0` or any non-loopback interface requires `SEIDAN_API_KEY` (`api_key` in config), unless explicitly overridden with `--allow-unauthenticated-lan` / `"allow_unauthenticated_lan": true`.
- **Browser CSRF & DNS-rebinding protection**:
  - When `SEIDAN_API_KEY` is not set, `Host` headers are restricted to local allowlisted hosts (`localhost`, `127.0.0.1`, `[::1]`, `host.docker.internal`, or configured `allowed_hosts`).
  - Browser requests sending an `Origin` header must match the server's own host (or explicit `allowed_origins`) and use `Content-Type: application/json` for POST requests.
- **Vision image loading (`data:` URLs only by default)**:
  - Remote `http(s)://` image URLs and local filesystem paths are disabled by default to prevent SSRF, arbitrary local file reads, and Windows UNC/NTLM credential leaks.
  - Both can only be enabled explicitly in config (`vision.allow_remote_urls: true` with private/loopback IP & redirect filtering, or `vision.allow_local_paths: true` restricted to `vision.allowed_dirs`; UNC paths are always blocked).
- **Local-only telemetry**: Optional `metrics_jsonl` logs record numeric/status telemetry to local disk only; Seidan never transmits telemetry over the network.

## Reporting a Vulnerability

If you discover a security vulnerability in Seidan, please **do not** open a public issue with exploit details.

Instead, please report it via GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) on this repository with:
- Affected file(s) and commit/version
- Steps to reproduce or minimal proof of concept
- Impact assessment

We will acknowledge reports and work on a fix promptly.
