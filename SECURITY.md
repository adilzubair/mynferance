# Security Policy

## Supported versions

Only the latest commit on `main` is supported.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Use GitHub's private reporting instead:
[Report a vulnerability](https://github.com/adilzubair/mynferance/security/advisories/new).

Include a description, steps to reproduce, and the affected version (`mynf --version` or the commit hash). You can
expect an acknowledgement within a few days.

## Scope

`mynf` is a local command-line tool that reads GGUF model files and prompts. Relevant reports include memory-safety
bugs in the GGUF or tokenizer parsers triggered by malformed input. Only load model files from sources you trust.
