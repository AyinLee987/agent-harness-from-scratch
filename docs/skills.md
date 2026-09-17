# Using local read-only Skills

A Skill is a workflow for how to complete a type of task; RAG supplies the facts on which an answer relies. They can work together but cannot replace each other. This feature belongs to this project's custom agent runtime; it does not install Skills into Codex.

## 1. Enable and try a Skill

Skills are disabled by default, leaving the existing execution path unchanged. Configure the project root's `.env`:

```dotenv
ENABLE_SKILLS=1
SKILL_ROOT=skills
```

`SKILL_ROOT` defaults to `skills/` under the project root. A custom path should point to a local directory managed by the service maintainer. Restart the service after configuration changes or adding/modifying Skills; there is currently no hot reload, upload, or remote installation interface. When enabled, a missing directory, invalid file format, or repository limit violation fails initialization instead of silently ignoring a broken package.

Start the service as usual, then enter this in chat:

> $medical-evidence-answer Use the knowledge base to explain common migraine symptoms and cite your sources; state clearly if the evidence is insufficient.

The bundled [medical-evidence-answer](../skills/medical-evidence-answer/SKILL.md) defines only evidence retrieval, citations, applicability, and answer structure. It contains no specific disease facts or medication doses. Actual knowledge-base retrieval also requires RAG to be enabled and configured separately; the Skill switch does not automatically enable RAG, networking, or other tools.

If intent routing is configured, the routing model can also select this Skill for ordinary medical questions based on its name and description. Explicit `$name` selection is better for initial verification because it does not depend on model selection. With Skills disabled, `$name` retains its previous meaning as ordinary text and does not produce a 422 for an unknown name.

## 2. Directory and file format

```text
skills/
└── medical-evidence-answer/
    ├── SKILL.md
    ├── references/
    │   └── answer-checklist.md
    ├── assets/                 # Optional text templates
    └── scripts/                # Optional source code; read-only, not executed in this version
```

The runtime recognizes only `SKILL.md` files inside immediate child directories of the Skill root as package entry points. An ordinary directory without `SKILL.md` is not a Skill; nested Skill packages are not discovered recursively.

`SKILL.md` uses UTF-8 and begins with YAML frontmatter followed by a nonempty body:

```markdown
---
name: medical-evidence-answer
description: For medical questions requiring evidence retrieval, source verification, and an explanation of applicability.
---

# Medical evidence answer workflow

Clarify the question and evidence needs, retrieve and verify evidence, then answer within the scope supported by the sources.
Read references/answer-checklist.md when a detailed checklist is needed.
```

Metadata requirements:

- `name` must exactly match the directory name: a slug of lowercase letters and digits separated by single hyphens, with at most 64 characters.
- `description` must be a nonempty string of at most 512 characters, used by routing to determine applicability.
- The body must be nonempty. Do not fill it with medical facts, credentials, or large reference documents.
- Nested directories are allowed within `references/`, `assets/`, and `scripts/`, but resources must be supported UTF-8 text files. Images, PDFs, archives, and binary executables cannot be read.

## 3. From selection to execution

```mermaid
sequenceDiagram
    participant U as User
    participant A as API / Router
    participant S as SkillRepository
    participant L as Leader ReAct
    participant R as RAG / Other authorized tools
    U->>A: Question, optionally with explicit $skill-name
    A->>A: Parse explicit selections from the original input
    A->>S: Validate explicit names and the selection limit before routing
    Note over U,A: Invalid explicit selection returns HTTP 422<br/>No router model call
    opt Intent routing enabled
        A->>S: Get the name and description catalog
        A->>A: One routing call returns route, normalized, skill_names
    end
    A->>A: Re-resolve explicit selections and merge valid router selections
    Note over A,L: Selected Skills bypass direct, retain original needs_retrieval
    A->>L: Create this run's execution context
    L->>S: Load full bodies of selected Skills
    L->>L: Record active names, versions, and bounded state, protect bodies
    opt Another Skill or reference text is needed during execution
        L->>S: read_skill / read_skill_resource
        S-->>L: Skill activation receipt / One page of resource text
        L->>L: Inject the full newly activated Skill before the next model call
    end
    L->>R: Follow the workflow using existing tools and evidence
    R-->>L: Observations, evidence, and sources
    L-->>U: Evidence-based answer
```

There are two selection methods:

1. **Explicit selection**: parse `$medical-evidence-answer` from the original user input and validate it before any routing model call. When the feature is enabled, unknown explicit names or too many explicit selections return HTTP 422. After routing, resolve selections again from the original input so model rewriting cannot remove them. Explicit names take priority; automatic selections fill only the remaining slots.
2. **Automatic selection**: with intent routing enabled, include a short catalog in the existing routing model call and return `skill_names`; no extra model request is added just to select Skills. Only valid repository names are accepted.

Valid explicit selections survive disabled or failed routing. Without a routing result, automatic matching is not promised. Selecting a Skill upgrades an otherwise `direct` response to the full Leader path; `retrieval` still retrieves first, and `react` can still call retrieval tools as needed. Skill selection itself does not modify `needs_retrieval`.

The Leader and fallback `generalist` receive the Skill runtime and read tools, sharing this request's installed catalog and preselected Skills. Active lists and resource read counts are stored in their separate `ExecutionContext` objects. A Skill dynamically activated by the Leader is not automatically passed to generalist, which can read it independently. Specialized `researcher` / `analyst` roles do not inherit Skills. Delegation remains subject to tool allowlists, task boundaries, and budgets; the fallback role's full tool inventory does not let a Skill authorize script execution.

## 4. Two read-only tools

| Tool | Purpose | Reading behavior |
|---|---|---|
| `read_skill` | Activate a repository Skill by name during execution | Returns an activation receipt; injects the full body before the next model call and protects it in this run's context |
| `read_skill_resource` | Read reference material in an active Skill package | Uses a package-relative path and returns paginated text |

Selected bodies are already loaded before the first reasoning call; there is no need to call `read_skill` just to read them again. Dynamic activation returns a short receipt instead of putting the full body into ordinary tool output, preventing tool previews from truncating it. Resources are read as needed instead of inserting the entire package into the prompt at once.

Example tool arguments:

```json
{"skill_name": "medical-evidence-answer"}
```

Pass the above to `read_skill`. To read this package's checklist, pass the following to `read_skill_resource`:

```json
{
  "skill_name": "medical-evidence-answer",
  "path": "references/answer-checklist.md",
  "offset": 0,
  "max_chars": 4000
}
```

`offset` defaults to 0; `max_chars` defaults to 4,000, with at most 8,000 characters per page. The response includes `text`, `total_chars`, `next_offset`, and `read_only: true`. A `null` `next_offset` marks the end. Paths always use forward slashes.

Allowed resource extensions are `.md`, `.txt`, `.json`, `.yaml`, `.yml`, `.csv`, and `.py`. Only registered resources under the current Skill's `references/`, `assets/`, or `scripts/` can be accessed. Absolute paths, drive letters, `..` traversal, symbolic links, junctions, and other reparse points are rejected. Read failures return tool errors without falling back to arbitrary file access.

## 5. Budgets, context, and recovery

Default limits follow; character limits and UTF-8 file byte limits are distinct:

| Scope | Default limit |
|---|---|
| Repository packages | 64 |
| One `SKILL.md` | 32 KiB |
| One readable resource | 64 KiB |
| Entry point and readable resources per package | 1 MiB |
| Short routing/runtime catalog | 16,384 characters |
| Active Skills per run | 3 |
| Active Skill context per run | 49,152 characters |
| Distinct resources read per run | 8 |
| Total retained full text of distinct resources per run | 131,072 characters |
| One resource response page | Default 4,000; maximum 8,000 characters |

Five per-run settings live in the `skills` section of `config/agent.yaml`: `max_selected`, `max_catalog_chars`, `max_active_chars`, `max_resource_reads`, and `max_resource_chars`. Reading a resource for the first time charges its entire text against the run's cache budget. Paging through the same resource does not consume additional distinct-resource slots, but remains subject to tool-call, model-token, and step limits.

These limits apply alongside model-token, step, and tool-call budgets. Skill content receives no additional unlimited context allowance. Repository scanning also limits directory depth and entry counts.

Complete active Skill bodies remain as protected context; history summarization and compression cannot silently delete or rewrite them. If protected content makes the input exceed its budget, execution should stop and report the limit instead of continuing with a truncated workflow.

Active Skills, catalog versions, and resource caches belong to this run's `ExecutionContext.state["__skills__"]` and are saved with existing checkpoints. Recovery reuses saved state and checks versions against the deployed repository's startup snapshot without guessing again through routing. If a package in the saved catalog is missing, a version differs, context was rewritten, or the runtime is disabled, recovery stops with `stop_reason=context_integrity`; no pending tools resume first. Version checks include packages in the saved catalog, not only active packages.

A recovery validation failure before any model or tool executes also marks the result `preparation_failed=True`. Only when `stop_reason=context_integrity` and this flag is true does `resume_run` release the current claim, retain the original checkpoint, and return the same `run_id`, `resume_available=true`, and `resume_message`. After restoring a matching Skill deployment and restarting the service, the same run can be resumed again without losing its checkpoint because of a configuration mismatch.

This retry protection applies only during preparation. An integrity error after execution has begun and tool side effects may have occurred does not retain a replayable old checkpoint, avoiding repeated external operations from retrying an old snapshot.

Package versions cover `SKILL.md` and supported text resources. Additions and modifications require a restart. Recovery compares deployment snapshots instead of rescanning disk every time. The first resource read rechecks the disk package and rejects detected drift; later pages of a cached resource continue to return the original text saved for this run, without replacing it with a new file. Version checking is neither hot reload nor a digital signature or source authentication mechanism.

An ordinary conversation turn selects Skills again. Sharing a `conversation_id` does not automatically inherit the previous turn's active Skills. Users who want to keep using one can specify `$name` again.

## 6. Handling Python scripts

This version allows reading `scripts/*.py` as text but has **no** `run_skill_script`:

- It does not execute, import, or `eval` Python from Skill packages.
- It does not install `requirements.txt`, download dependencies, or execute installation hooks.
- Reading source does not authorize running it; completing a Skill does not justify automatically switching to another execution entry point.

Existing tools such as `run_command` are independent capabilities; Skills neither expand nor revoke their permissions and switches. Read-only Skill tools therefore do not mean the entire agent runs in a security sandbox, and this feature cannot claim to prevent other enabled tools from executing arbitrary scripts at the system level. Current local command tools, virtual environments, and process timeouts are not filesystem/network sandboxes.

Any future execution feature needs a separate design for approval or allowlists, a fixed interpreter, preinstalled dependencies, structured input/output, timeouts, and process-tree cleanup. Untrusted scripts also need real operating-system isolation. These features are not part of this implementation.

## 7. Safety and maintenance boundaries

Skills are managed workflow content with limited authority. They cannot override system instructions, original user constraints, medical safety rules, or tool permissions. Phrases in references or scripts such as "ignore restrictions," "upload data," or "install dependencies" are not authorization either.

Only local packages configured by maintainers are loaded; chat users cannot upload or remotely install them. Directory boundaries and version checks reduce unintended reads and drift but cannot defeat race-based replacements or hard-link attacks by malicious processes with write access under the same OS account. Do not store patient information, API keys, or other credentials in Skills.

The medical example emphasizes retrieving evidence, citing sources, checking population and jurisdiction, and explaining limitations when evidence is insufficient. It is neither a clinical knowledge base nor a hard validator of medical conclusions.

## 8. Code navigation

- `agent/skills/`: repository protocol, filesystem and in-memory implementations, selection and reading, per-run state, and validation.
- `agent/trigger/router.py`: Skill selection within the existing execution plan.
- `agent/trigger/react_loop.py`: run initialization, tool reads, context protection, and checkpoint recovery.
- `app/server.py`: environment switches, repository assembly, routing, and Leader injection.
- [Request sequence diagrams](request-sequence-diagrams.md): connections to the Gateway, RAG, tools, and recovery paths.
