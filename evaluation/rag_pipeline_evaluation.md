# RAG Pipeline Evaluation Plan (Tiered Questions + Ablations + RAGAS)

## 1. Corpus Understanding Snapshot

This evaluation is grounded on the following PDFs:

1. `Project_Management_Guide.pdf`
- Project definition, project management, lifecycle, project taxonomy.
- Feasibility/project appraisal concepts.
- Risk types (interest rate risk, exchange rate risk).
- Risk analysis techniques (BEP, sensitivity, decision tree, Monte Carlo).
- Sources/disposition of funds, internal accruals, unsecured loans, bridge loans.
- Financial vs economic evaluation.

2. `Tribal_communitiesLaws_In_India.pdf`
- Customary law vs modern legal system in India.
- Constitutional safeguards for tribal communities.
- Fifth/Sixth Schedule, Articles 244/371 references.
- PESA 1996, FRA 2006, legal pluralism.
- Land rights, representation, cultural preservation, gender justice issues.

3. `Priyankachoprabiography.pdf` (`Unfinished` memoir)
- Personal life journey, transitions across countries/schools.
- Career progression from modeling/pageants to film and global entertainment.
- Identity, resilience, ambition, public image, and career pivots.
- Chapter-level themes visible from ToC and sampled pages.

## 2. Tier-Wise Question Bank

Each tier has **30 evaluation questions**.

---

### Tier 0 (`llm_direct`) - 30 questions

1. What is 17 + 29?
2. What is the square root of 144?
3. Convert 2.5 hours into minutes.
4. What is the difference between 100 and 63?
5. If a project starts with 10 tasks and 4 are completed, how many remain?
6. Define "risk" in one sentence.
7. Define "governance" in one sentence.
8. What is a paragraph?
9. What does "compare" usually mean in a question?
10. What is the plural of "analysis"?
11. What is the opposite of "increase"?
12. What is 15% of 200?
13. What is 9 multiplied by 7?
14. What is the value of 2^5?
15. Give one example of a time-sensitive question.
16. What is a citation in research writing?
17. What does "summarize" mean?
18. What is the purpose of a checklist?
19. What is one benefit of planning before execution?
20. What is one challenge of decision-making under uncertainty?
21. What is a "trade-off"?
22. What does "objective" mean in project context?
23. What is the difference between fact and opinion?
24. What is one reason to use a cache in software systems?
25. What is one reason to use a retry loop in workflows?
26. What does "grounded answer" mean in RAG?
27. What is one limitation of relying only on parametric memory?
28. What is one reason to evaluate answer quality?
29. What is one reason to evaluate hallucination risk?
30. Explain "multi-hop question" in one sentence.

---

### Tier 1 (`vectorstore`) - 30 questions (single-hop, document-grounded)

1. According to `Project_Management_Guide.pdf`, how is a project defined?
2. According to `Project_Management_Guide.pdf`, what is project management?
3. According to `Project_Management_Guide.pdf`, list the project life-cycle stages.
4. According to `Project_Management_Guide.pdf`, what is meant by taxonomy of projects?
5. According to `Project_Management_Guide.pdf`, differentiate industrial vs non-industrial projects.
6. According to `Project_Management_Guide.pdf`, what are normal and crash projects?
7. According to `Project_Management_Guide.pdf`, what is interest rate risk?
8. According to `Project_Management_Guide.pdf`, what is exchange rate risk?
9. According to `Project_Management_Guide.pdf`, what is break-even analysis?
10. According to `Project_Management_Guide.pdf`, list risk analysis techniques mentioned.
11. According to `Project_Management_Guide.pdf`, what are examples of source/disposition of funds?
12. According to `Project_Management_Guide.pdf`, what are internal accruals?
13. According to `Project_Management_Guide.pdf`, what are bridge loans?
14. According to `Project_Management_Guide.pdf`, what is financial evaluation?
15. According to `Project_Management_Guide.pdf`, what is economic evaluation?
16. According to `Tribal_communitiesLaws_In_India.pdf`, what are customary laws?
17. According to `Tribal_communitiesLaws_In_India.pdf`, list key features of customary laws.
18. According to `Tribal_communitiesLaws_In_India.pdf`, how does the Constitution interact with customary law?
19. According to `Tribal_communitiesLaws_In_India.pdf`, what role do Fifth and Sixth Schedules play?
20. According to `Tribal_communitiesLaws_In_India.pdf`, what does PESA 1996 recognize?
21. According to `Tribal_communitiesLaws_In_India.pdf`, what does FRA 2006 address?
22. According to `Tribal_communitiesLaws_In_India.pdf`, what is legal pluralism in this context?
23. According to `Tribal_communitiesLaws_In_India.pdf`, what implementation challenges are highlighted?
24. According to `Tribal_communitiesLaws_In_India.pdf`, what concerns are raised around gender equality?
25. According to `Priyankachoprabiography.pdf`, what is the title of the memoir?
26. According to `Priyankachoprabiography.pdf`, what transition challenge is described when shifting school systems?
27. According to `Priyankachoprabiography.pdf`, how does the author describe adapting to different geographies/cultures?
28. According to `Priyankachoprabiography.pdf`, what career shift is described from India to global entertainment?
29. According to `Priyankachoprabiography.pdf`, what does the chapter progression suggest about personal growth?
30. According to `Priyankachoprabiography.pdf`, summarize the memoir's core themes in 3 points.

---

### Tier 2 (`multihop`) - 30 questions (decomposition + synthesis)

1. From `Project_Management_Guide.pdf`, explain project lifecycle, then explain risk analysis techniques, then connect both.
2. From `Project_Management_Guide.pdf`, explain break-even analysis and sensitivity analysis, then compare when each is useful.
3. From `Project_Management_Guide.pdf`, summarize financing sources and then identify likely risk implications.
4. From `Project_Management_Guide.pdf`, explain financial evaluation and economic evaluation, then compare both.
5. From `Tribal_communitiesLaws_In_India.pdf`, explain constitutional safeguards and then explain implementation gaps.
6. From `Tribal_communitiesLaws_In_India.pdf`, explain legal pluralism and then discuss its justice-delivery trade-offs.
7. From `Tribal_communitiesLaws_In_India.pdf`, explain PESA and FRA, then compare governance impact.
8. From `Tribal_communitiesLaws_In_India.pdf`, explain cultural preservation concerns and then suggest legal reform priorities from the text.
9. From `Priyankachoprabiography.pdf`, identify key career transitions and then infer skills enabling those transitions.
10. From `Priyankachoprabiography.pdf`, summarize adaptation challenges and then derive resilience patterns.
11. From `Project_Management_Guide.pdf` and `Tribal_communitiesLaws_In_India.pdf`, compare governance in projects vs governance in tribal legal contexts.
12. From `Project_Management_Guide.pdf` and `Tribal_communitiesLaws_In_India.pdf`, compare how risk is framed in finance vs social justice contexts.
13. From `Project_Management_Guide.pdf` and `Priyankachoprabiography.pdf`, compare planning discipline vs career adaptability.
14. From all three PDFs, identify one recurring theme of decision-making under constraints.
15. From all three PDFs, identify how institutions shape outcomes for individuals and communities.
16. According to `Project_Management_Guide.pdf`, explain taxonomy categories, then map one real-world example to each.
17. According to `Tribal_communitiesLaws_In_India.pdf`, explain customary dispute resolution, then compare with constitutional adjudication.
18. According to `Project_Management_Guide.pdf`, explain source/disposition of funds, then connect to project control mechanisms.
19. According to `Tribal_communitiesLaws_In_India.pdf`, explain underrepresentation and then link to policy effectiveness.
20. According to `Priyankachoprabiography.pdf`, explain identity negotiation across geographies and its career implications.
21. Compare "formal systems" vs "informal/customary systems" using both project and tribal-law PDFs.
22. Compare "personal agency" in biography PDF with "institutional constraints" in project and tribal-law PDFs.
23. Build a three-part answer: (a) project risk methods, (b) tribal legal safeguards, (c) combined governance lessons.
24. Explain how evaluation appears in project finance and in legal reform recommendations; then compare rigor levels.
25. Use `Project_Management_Guide.pdf` to list financing options, then use biography PDF to discuss personal risk-taking analogy.
26. Use tribal-law PDF to list legal reforms, then map which reforms need project-management style execution controls.
27. Explain and compare autonomy: Gram Sabha autonomy vs project manager authority.
28. Explain and compare uncertainty: market uncertainty vs legal-social uncertainty.
29. Explain and compare inclusion mechanisms: reservation/legal safeguards vs project stakeholder alignment.
30. Provide a synthesized "execution order" for governance reform inspired by all three PDFs.

---

### Web Fallback (`web_search`) - 30 questions (external/current/out-of-corpus)

1. What are the latest updates in India tribal policy this month?
2. What are the latest global project management standards updates in 2026?
3. What are today's top headlines about film industry mergers?
4. What is the current USD-INR exchange rate?
5. What are this week's PMI updates for India?
6. What are the most recent changes in OECD project finance guidance?
7. What are latest OpenAI model release notes this week?
8. What are current inflation trends in India this month?
9. What are the latest legal amendments affecting Scheduled Tribes rights?
10. What is the newest UN report on indigenous rights?
11. What are today's top AI regulation updates in the EU?
12. What are current Box Office results for Priyanka Chopra's latest project?
13. What are this week's project management job market trends in India?
14. What are latest developments in ESG project financing globally?
15. What are current BRICS policy announcements on development finance?
16. What are today's top legal-tech headlines in India?
17. What are latest updates on forest rights implementation by state?
18. What is this week's RBI policy statement summary?
19. What are latest World Bank notes on community-led governance?
20. What are current indicators for sovereign risk in South Asia?
21. What are latest court judgments this month on customary law conflicts?
22. What are today's top entertainment-business headlines in Hollywood?
23. What are latest updates on women's representation in local governance in India?
24. What are current global best practices for dispute resolution in indigenous contexts?
25. What are this quarter's trends in project loan defaults in emerging markets?
26. What are latest rankings of project management certifications in demand?
27. What are today's top developments in digital public infrastructure policy?
28. What are latest data points on education outcomes in tribal districts?
29. What are current best practices for OCR quality benchmarking in document AI?
30. What changed this month in Pinecone or vector database product offerings?

## 3. Production-Aligned Ablation Design

Current code uses hierarchical chunking only. The ablation runner compares hierarchical settings while keeping parser choice and retry budget controlled.

## 3.1 Controlled Variants

| Run ID | Parser | Chunking | Parent Size | Child Size | Overlap | Context Precision | Context Recall | Faithfulness | Answer Relevancy | Latency (s) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H1 | unstructured | hierarchical | 1500 | 450 | 100 | TBD | TBD | TBD | TBD | TBD | baseline hierarchical |
| H2 | unstructured | hierarchical | 1200 | 350 | 80 | TBD | TBD | TBD | TBD | TBD | more granular hierarchical chunks |
| H3 | unstructured | hierarchical | 1800 | 500 | 120 | TBD | TBD | TBD | TBD | TBD | larger hierarchical windows |

## 3.2 Expected Trend

1. `H1` is the main baseline for traceable parent-child citations.
2. `H2` may improve recall but can increase retrieval noise.
3. `H3` may improve context continuity but can reduce precision.

## 4. RAGAS Evaluation Framework

Use these core metrics:

1. **Faithfulness**
- Is answer supported by provided context?

2. **Answer Relevancy**
- Does answer directly address question intent?

3. **Context Precision**
- Retrieved context chunks that are actually useful.

4. **Context Recall**
- How much required context was retrieved.

Optional:
- `Answer Correctness` (if reliable reference answers are available).

## 4.1 Suggested Evaluation Split

- Tier 0: 30 questions (sanity + routing precision)
- Tier 1: 30 questions (single-hop grounding)
- Tier 2: 30 questions (decomposition and synthesis quality)
- Web: 30 questions (fallback quality under external queries)

Total: **120 questions**

## 4.2 Reporting Table (RAGAS)

| Tier | #Q | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Route Accuracy | Avg Retries | Cache Hit % | Citation Correctness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llm_direct | 30 | TBD | TBD | N/A | N/A | TBD | TBD | TBD | N/A |
| vectorstore | 30 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| multihop | 30 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| web_search | 30 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | URL validity TBD |
| Overall | 120 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 4.3 Success Criteria (Suggested)

- Faithfulness >= 0.85 (vectorstore + tier2 combined)
- Answer Relevancy >= 0.85 (all tiers except pure web unknown domains)
- Context Precision >= 0.75
- Context Recall >= 0.75
- Route Accuracy >= 0.90 on labeled tiered dataset
- Citation Correctness >= 0.90 on vectorstore/tier2

## 5. RAG Pipeline Evaluation Notes

1. Keep parser fixed across runs and vary only chunking strategy + chunk parameters.
2. Use hierarchical runs for citation traceability (`parent_id`, `parent_text`) comparisons.
3. Keep max retries bounded (`runtime.max_retries=3`) to avoid latency spikes.
4. Evaluate route correctness separately from answer correctness.
5. Keep internal-doc questions strictly internal to avoid web leakage.

## 6. Deliverables Generated

This file provides:
- tiered question bank (30 per tier)
- production-aligned ablation table (hierarchical vs semantic chunking)
- RAGAS metrics framework and reporting templates

Recommended next file (optional): `evaluation/ragas_run_results.md` for actual scored outputs per ablation run.

## 7. Execution Commands

1. Install evaluation dependencies:

```powershell
uv pip install -r requirements-evaluation.txt
```

2. Run hierarchical chunking on all tiered questions (namespace prefix is required to avoid collisions):

```powershell
uv run python evaluation/run_ragas_ablation.py --strategies hierarchical --namespace-prefix abl-run1
```

3. Optional quick dry-run (5 questions per tier):

```powershell
uv run python evaluation/run_ragas_ablation.py --strategies hierarchical --namespace-prefix abl-run1 --limit-per-tier 5
```

