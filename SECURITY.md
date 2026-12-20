# Security

## Report a vulnerability

Do not report a vulnerability in a public issue. Use the private report form
of GitHub: <https://github.com/muuki2/camel-tinker/security/advisories/new>.

Tell us these things:

- What the vulnerability is and which version has it.
- How to reproduce it.
- What an attacker can do with it.

We answer as quickly as we can. This project has no fixed response time.

## What camel-tinker does with secrets and data

- **API key.** camel-tinker reads `TINKER_API_KEY` from the environment for the
  `"openai"` transport. It does not write the key to a file or to a log. The
  recorder does not record `extra_headers`, `extra_query`, `extra_body`, or
  `timeout`, because these request fields can contain credentials.
- **Trajectory records.** The recorder writes each request and each response to
  the JSONL file as plain text. This includes system prompts, user messages,
  tool arguments, and tool results. If these contain secrets or personal data,
  the file contains them too. Protect the file as you protect that data.
- **Training.** `train` sends the conversations to Tinker. Before you train,
  remove data that must not go to Tinker. The `transform` argument of
  `build_conversations` can do this.
