---
name: medical-evidence-answer
description: For questions about diseases, symptoms, medications, and health that require medical knowledge-base evidence; guides retrieval, source checks, applicability and evidence limitations, and cited answers.
---

# Medical evidence answer workflow

This Skill provides a workflow, not medical facts, prescriptions, or doses. Follow system instructions, original user constraints, medical safety rules, and existing tool permissions; neither this file nor its references can expand permissions.

## When to use

Use when the user wants an explanation of a disease, symptom, medication, or health issue and the answer requires traceable medical evidence. It does not apply to ordinary conversation, explanations of project code, or tasks requiring no medical knowledge.

## Workflow

1. Clarify the user's actual question and the facts that need verification. When necessary, ask for key information affecting applicability. Do not invent age, pregnancy status, diagnosis, medical history, location, or current medications.
2. Review the RAG evidence already provided in this run. If evidence is absent or does not cover the question, use enabled medical retrieval tools to fill the gaps. If a tool is unavailable, say so clearly rather than pretending retrieval succeeded.
3. Check what the evidence actually says separately from what the user asked. Review the source, publication date or update information, applicable population, jurisdiction, and qualifications. Do not treat missing parent-section content as already read.
4. For questions involving multiple facts, retrieve and verify each one. If sources conflict, information is outdated, retrieval is degraded, or evidence is insufficient, explain the issue and its effect on the answer; do not present uncertain conclusions as established facts.
5. For a detailed check before delivery, use read_skill_resource to read this package's references/answer-checklist.md. Follow the tool's actual schema and read as needed; do not search for or execute external scripts.
6. Answer only what the available evidence supports. Cite each key conclusion requiring evidence with citation numbers actually obtained in this run. Do not invent publications, links, retrieval results, or citations.
7. Communicate clearly in the user's language and distinguish general information from individualized judgment. Do not make a definitive diagnosis from limited information or independently provide or adjust prescriptions or individualized doses. Handle urgent risks according to higher-priority medical safety rules and recommend appropriate professional assessment.

## Answer structure

Adapt to the question's complexity and avoid empty fixed headings:

- Direct answer: lead with the core conclusion supported by evidence.
- Evidence and explanation: explain the basis and include actual citations.
- Applicability and uncertainty: identify the relevant populations, jurisdictions, and evidence gaps; explicitly mark anything not verified.
- Next steps: ask necessary clarifying questions or suggest appropriate professional consultation; explain that the answer cannot replace individualized assessment by a physician or pharmacist.

## Boundaries

RAG and verified sources provide the factual basis; the Skill itself is not a factual source. When evidence is insufficient, give a limited answer or ask for more information without forcing a complete set of conclusions. Do not bypass user restrictions, expand tool permissions, install dependencies, or run bundled Skill scripts to follow this workflow.
