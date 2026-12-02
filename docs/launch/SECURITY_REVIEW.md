# Preliminary security review

Scope: repository path inventory, CI workflow, Studio session/authentication excerpts, privacy implementation, Tauri configuration, selected release evidence metadata and existing Phase 05 records. This is a limited static review, not a comprehensive audit, penetration test, dependency scan or certification.

## Observed controls
- Studio binds to 127.0.0.1 and checks Host and Origin; mutating requests require matching origin.
- Session middleware uses a random secret, token comparison, and an HttpOnly SameSite=strict cookie.
- Privacy code defaults to manual update checks and diagnostic sharing disabled; diagnostic exports use a restricted schema and preview approval.
- Tauri config disables global Tauri and asset protocol; bundle.active is false.
- CI uses contents: read and checkout without persisted credentials, and includes Windows/Linux CPU tests and frontend tests/build. Some action references are version tags rather than commit SHAs; review pinning.
- Selected evidence JSON files were screened for obvious local-path and credential keyword patterns; no matching lines were found in that limited sample. Hardware/runtime metadata still requires disclosure approval.

## Open gates
- Full history and current tree secret scan; manual review of binary screenshots, test XML, logs, environment and private-pack metadata.
- Vulnerability and license review of all pinned Python, npm and Cargo dependencies; assess native binaries and supply chain.
- Threat model and dynamic tests for localhost session handling, filesystem operations, uploads, resource exhaustion, graph input, export, process lifecycle and desktop runtime trust.
- Independent external review, signing and update verification, clean installer testing and owner approval.

No claim is made that vulnerabilities are absent. Keep the repository private until the publication review is complete.
