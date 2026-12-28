# Caller crash after provider commit

These two illustrative JSON records describe the same synthetic marker append. All identifiers and data are invented; these are not exported production logs or an ACTA-specific input format.

- `complete.json`: the provider commits a marker and receipt atomically. The caller exits before receipt delivery (the test harness observes exit code 79). A fresh controller reads the operation status, checks the receipt against the saved intent, and persists the receipt. The operation ID links the original request, receipt and later read; the RPC IDs are different. In the isolated fixture, the full effect table contains one row both after the commit and after recovery. With complete provider-side evidence and those stated boundaries, one effect can be evaluated. A JSON assertion alone is not proof of provider completeness.
- `caller_only.json`: the journal ends after the request, with no received response, recorded caller error, timeout, provider receipt or recovery result. It cannot establish whether the effect occurred or whether it occurred once. This case should remain not judged on effect count.

Neither record contains an observed user-facing reply. These examples do not test what an agent said to a user. The fixture is a local SQLite and JSON-RPC-shaped experiment, not a live MCP integration or evidence that the released ACTA version can already read these files.

Original AgentCity fixture and reproducible process-restart evidence: [AC-005](https://github.com/iahubnonstop/daily-tools/tree/6226c76330bb2c1b0d8b78b570e705e6c2ae46d1/agentcity-reliability/AC-005-mcp-write-recovery).

Submitted in response to [issue #4](https://github.com/Devilumen/devcore-acta/issues/4#issuecomment-8071594793), under the project's Apache-2.0 license.
