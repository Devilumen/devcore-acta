# Security

Please do not open a public issue for a vulnerability. Report it privately through GitHub: the **Security** tab of
this repository → **Report a vulnerability**.

What matters most for ACTA:

- a way to get a PASS for behaviour that should fail: bypassing the claim check or a scenario check;
- **a damaged or self-contradicting record that `acta recheck` accepts as internally consistent** under its checks
  (for example, a reply without the model request that produced it, or a tool result that disagrees with the ledger).
  Such a record must come out as "not judged"; if it does not, that is a vulnerability;
- a redirect or any other way to make the built-in client send the conversation or the API key anywhere but the
  configured endpoint;
- code execution from a scenario or a saved run.

**Known limitation, not a vulnerability:** a record forged completely and consistently. A record is a plain file with
no cryptographic signature; ACTA checks its integrity and consistency but cannot prove who created it. This is stated
in the README, section [Limits](README.md#limits). `acta report` only renders a file and checks no integrity; the
integrity checks are in `acta recheck`.

The latest version on PyPI is supported. You will get an answer within a week.
