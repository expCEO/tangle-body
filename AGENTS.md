# Agent instructions

<!-- re8ch:agent-operating-rules:begin (managed by re8ch/service-backend agent-rules-sync; edit there) -->
## Owner approval model (all agents)

- The owner supervises after the fact and approves only in words. Never ask
  the owner to click Approve, Review deployments, Merge or Save, or to edit
  local settings files. A one-line verbal OK in the conversation is enough.
- Agent pull requests: once every check is green, the enterprise
  agent-merge-broker approves and merges with the Delivery App. Trigger it
  after CI turns green:
  `gh api -X POST repos/re8ch/service-backend/actions/workflows/agent-merge-broker.yml/dispatches -f ref=main`.
- Deployment Environments carry no human reviewer
  (`re8ch/service-backend` `operations/github-environment-gates/policy.json`);
  release workflows gate on their own validation, compile-sign and CI jobs.
- Nodes: use the Re8ch SSH Broker. Clusters: use the Re8ch Kubernetes tools and
  each cluster's own GitOps reconcile. Use the owner's computer or browser only
  when these cannot reach the target, and name the capability to add.
- A gate that still needs a person: automate it with an enterprise GitHub App
  and pin the mechanism in GitOps. If only the owner can do it (passkey,
  platform guardrail), state the gap and its permanent fix once.
- Ask first, in one line, only for irreversible or destructive steps: deleting
  production data or resources, force-pushing a default branch, revoking
  credentials, deleting customer-facing DNS.
- Safety comes from CI and pre-release verification: attach test or
  validation evidence to every change.

## RE8CH AI tool publication

- Public domain/path routing reaches independently owned services. PG Identity
  authenticates callers; the existing PostgreSQL Catalog owns service/tool
  registration, immutable revisions, audiences, bindings and discovery.
- Resolve missing tools through their owning service and Catalog publication.
  Do not add, publish or restore shared tenant-api/tenant-mcp, or start the same
  huge binary under a new name, to fix discovery or onboard another tool.
- Existing native/static adapters are migration debt. Preserve tool names,
  authorization and availability while moving their navigation/publication into
  the same database model. Protected management tools require a protected
  registration path; ordinary tenant submission must not publish or override
  them. Names such as platform_*, identity or OAuth do not justify permanent
  shared-process exceptions. Do not create a second active Catalog authority.
- A registered row or opaque binding format is not proof of callable authority.
  Verify the exact endpoint, active revision/audience, Ready binding and real
  caller delegation before invoking. Missing resolvers fail closed.
- Cutover includes route, metadata/callback, writer and accepted-state handoff.
  Prove real-consumer calls, denial and reconnection; keep independent-service
  failure isolated. A Ready Pod, HTTP 200 or passing CI does not complete it.
<!-- re8ch:agent-operating-rules:end -->
