# Release runbook — proposed v1.0.0

Do not tag or publish v1.0.0 until the release gates are satisfied. Current Python package version is 0.1.0 and the Studio package is 0.3.0-alpha.1; synchronize version strategy when release is approved.

| Gate | Current assessment | Required evidence |
| --- | --- | --- |
| Source baseline | Historical evidence available | Fresh passing Windows/Linux CI for exact candidate commit |
| Licensing | BLOCKED | Owner-approved source/application terms, dependency notices and installer inventory |
| Security | BLOCKED | Full source/history/asset secret review, dependency advisory review, threat model and remediation |
| Compatibility | OPEN | Clean Windows x64 install, supported OS/device matrix, explicit CUDA scope |
| Installer | BLOCKED | Enabled and tested Tauri bundling, signed installer and verified update path |
| External feedback | OPEN | Consent-based test users, tracked reproducible defects, no unresolved release blockers |
| Public launch | BLOCKED | Owner approval, approved assets, published docs/downloads and visibility change |

## Verification sequence
1. Review all committed files and Git history, especially evidence, screenshots, local identifiers, logs and sample data. Run a secret scanner and dependency audits for Python, npm and Cargo; remediate findings.
2. Approve application/source licensing and redistribution rights using the [inventory](../phase-05/LICENSE_INVENTORY.md). Free use does not automatically confer redistribution rights.
3. On a clean Windows x64 environment with WebView2, Rust MSVC and Windows build tools, follow [desktop source instructions](../../apps/desktop/README.md) and [runtime pack instructions](../../distribution/windows/RUNTIME.md). The current Tauri configuration disables bundling. Enable and configure it only after runtime integration and installer design are reviewed.
4. Test installation, launch, offline CPU workflow, persistence, repair, upgrade, uninstall, and failure handling; repeat on a second machine. Use real signing credentials stored outside Git and verify signatures and SHA-256 checksums.
5. Run the existing CI and record the exact commit, workflow URL and any skipped tests. Do not interpret historical evidence as a fresh pass.
6. Prepare actual installer artifacts and notices, versioned release notes and checksums. Publish a draft GitHub release first, verify assets, then obtain owner approval before publishing and switching visibility.
7. Configure repository About/topics/social preview and approved web hosting; verify public documentation and download links in a signed-out browser. Announce only after release is accessible.

## Rollback
If a release fails, stop promotion, mark the affected release clearly, remove unsafe download links and prepare a verified replacement. Never silently replace a signed binary under the same version.
