# Grounded or Not — AI Answer Groundedness Checker

## 1. Project Overview
**Grounded or Not** is a lightweight, offline, deterministic Python tool that audits AI-generated customer support answers against a reference policy document. It splits an answer into individual claims, matches each claim against the reference, and classifies every claim as `supported`, `partially_supported`, or `unsupported` with cited evidence and a human-readable explanation.

> **Note:** This tool is an explainable, rule-based deterministic baseline—not a true semantic entailment or NLI model.

## 2. Problem Statement
AI assistants frequently produce fluent customer support responses that sound authoritative while inventing timeframes, dropping important eligibility conditions, reversing negations, or promising guarantees not found in official company policy. Treating an entire answer as a single pass/fail score hides mixed hallucinations. This tool evaluates each claim independently so teams can spot exactly which statements are grounded and which are fabricated or contradictory.

## 3. Features
- **Zero external dependencies**: Uses only the Python 3 standard library (`re`, `json`, `argparse`, `pathlib`, `unittest`). Works completely offline with no paid APIs, LLMs, or vector databases.
- **Claim-level splitting**: Breaks multi-sentence answers and compound clauses (e.g., `"A and receive B"`) into independent claims.
- **Explainable verification signals**:
  - Text normalization (lowercasing, contraction expansion, number words, lightweight plural/verb stemming)
  - Content token & bigram phrase matching
  - Number, currency, percentage, and time-period comparison (`30 days` vs. `90 days`, `$10` vs. `free`)
  - Day-of-week range verification (`Monday to Friday`)
  - Negation polarity & antonym contradiction detection (`not available` vs. `available`, `unused` vs. `used`)
  - Scope-broadening & unsupported promise/guarantee detection (`all`, `full`, `guarantee`, `free`)
- **Evaluation summary**: Reports claim counts, detected contradictions, off-topic claims, and reference policy sentences omitted from the answer.
- **CLI with text and JSON output**: Supports readable terminal reports and `--json` for automation.

## 4. How the Checker Works
`check_groundedness(reference: str, answer: str) -> dict` processes inputs in four stages:
1. **Reference & Claim Segmentation**: Splits `reference` into sentences (preserving decimals and `a.m.`/`p.m.`) and splits `answer` into individual claims across sentence boundaries, punctuation connectors (`;`, `, and`, `, but`), and verb-led `"and"` clauses.
2. **Evidence Retrieval**: Scores each claim against every reference sentence using stemmed content-token coverage, Jaccard similarity, and bigram overlap to select the best candidate evidence sentence.
3. **Rule-Based Verification**:
   - Marks claims with insufficient token overlap as `unsupported` (and flags low-overlap claims as `off_topic`).
   - Checks negation polarity (`not`, `never`, `cannot`, `unavailable`, `ineligible`, `nonrefundable`, etc.) and antonym pairs (`unused` vs. `used`, `free` vs. `paid`).
   - Detects scope broadening (`all`/`any` when the reference requires restrictive qualifiers like `unused`).
   - Compares numbers, currencies, percentages, time units, and day-of-week spans.
   - Flags unverified promise/guarantee words (`full`, `free`, `guaranteed`, `lifetime`) or omitted restrictive conditions as `partially_supported` or `unsupported`.
4. **Aggregation**: Produces an `overall_verdict` (`supported` only if every claim is supported, `partially_supported` if any claim is supported/partially supported, `unsupported` otherwise) alongside per-claim verdicts and a summary.

## 5. Installation
No third-party packages are required. Ensure Python 3.10+ is installed, then clone or open the project directory:

```bash
python --version
```

## 6. Usage

### Command-Line Interface
Run the checker on two text files:

```bash
python main.py --reference examples/reference.txt --answer examples/answer.txt
```

Output structured JSON instead of the human-readable report:

```bash
python main.py --reference examples/reference.txt --answer examples/answer.txt --json
```

Run the three self-written examples:

```bash
python main.py --reference examples/example1_reference.txt --answer examples/example1_answer.txt
python main.py --reference examples/example2_reference.txt --answer examples/example2_answer.txt
python main.py --reference examples/example3_reference.txt --answer examples/example3_answer.txt
```

### Python API
```python
from checker import check_groundedness

result = check_groundedness(
    reference="Customers can return unused products within 30 days.",
    answer="Customers can return unused products within 30 days and receive a full refund.",
)
print(result["overall_verdict"])
```

## 7. Example Input and Output

**Reference (`examples/reference.txt`)**
```text
Customers can return unused products within 30 days.
```

**Answer (`examples/answer.txt`)**
```text
Customers can return unused products within 30 days and receive a full refund.
```

**Output**
```text
Claim 1: Customers can return unused products within 30 days
Verdict: supported
Evidence: "Customers can return unused products within 30 days."
Explanation: The claim matches the reference policy.
Score: 1.00

Claim 2: receive a full refund.
Verdict: unsupported
Evidence: No sufficient supporting evidence found.
Explanation: No sufficient supporting evidence found in the reference.
Score: 0.00

Overall Verdict: partially_supported
Summary: 2 total | 1 supported | 0 partially_supported | 1 unsupported
Off-topic claims: 1
```

All three example scenarios are also stored in `examples/examples.json`.

## 8. Testing Instructions
Run the full `unittest` suite from the project root:

```bash
python -m unittest discover -s tests -v
```

The test suite verifies:
- Fully supported answers
- Unsupported and off-topic answers
- Partially supported compound and single-clause answers
- Numerical and time-period contradictions (`90 days` vs. `30 days`)
- Negation, antonym, and scope-broadening contradictions (`available` vs. `not available`, `used` vs. `unused`, `all` vs. `unused`)
- Empty answer and empty reference edge cases
- All cases in `examples/examples.json` and CLI text/JSON output

## 9. Design Decisions
- **Conservative bias toward `unsupported`**: Following the rule that false approvals are riskier than false rejections in policy QA, claims with unverified numbers, polarity mismatches, or unverified guarantees fail safely instead of relying on raw word overlap.
- **Selective `"and"` splitting**: Bare `"and"` only splits when the right-hand side begins with a verb, modal, or clause subject—preventing noun phrases like `"terms and conditions"` from breaking apart while splitting compound promises like `"return unused products within 30 days and receive a full refund"`.
- **Standard-library-only implementation**: Keeps setup instant, deterministic, and easy to inspect in an interview.

## 10. Limitations
- **Not a semantic entailment engine**: Synonyms outside the curated antonym/stemming rules (e.g., `"obtain a reimbursement"` vs. `"get a refund"`) can reduce token overlap and produce conservative `unsupported` verdicts.
- **Single-sentence evidence matching**: Each claim is scored against individual reference sentences rather than combining facts scattered across multiple sentences.
- **Heuristic clause splitting**: Complex nested sentences or pronouns separated from their subjects (`"They also..."`) may need context that simple clause splitting does not carry over.

## 11. One Improvement I Would Make Next
Add an offline, deterministic synonym/paraphrase canonicalization layer (or a lightweight local NLI cross-encoder as an optional verification backend) combined with cross-sentence evidence aggregation so paraphrased claims and multi-sentence policy conditions can be verified accurately without sacrificing explainability.
