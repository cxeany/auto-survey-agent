# Security policy

## Reporting vulnerabilities

If you believe you have found a security vulnerability, please **do not** open a public GitHub issue with exploit details. Instead, contact the maintainers privately (for example via GitHub Security Advisories for this repository, if enabled).

## API keys and secrets

- Never commit `.env` files or paste live API keys into issues, pull requests, or logs.
- Rotate keys immediately if they may have been exposed (including in git history before `.gitignore` was applied).

## Supply chain

Install from tagged releases or pinned commits when deploying to sensitive environments; review dependency updates in pull requests.
