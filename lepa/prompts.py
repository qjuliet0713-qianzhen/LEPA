"""Dataset-aware prompt templates for LLM pairwise anomaly ranking.

The prompt renderer keeps a generic graph anomaly prompt as the default, while
leaving explicit placeholders for dataset-specific rules. Add or edit entries in
DATASET_SPECIFIC_RULES when a dataset needs its own anomaly definition,
negative evidence rules, or domain-specific tie policy.
"""

PROMPT_VERSION = "dataset_aware_pair_rank_v3_scored_incoherence"

GENERIC_RULES = """- Judge anomaly as graph-context mismatch, not as general interestingness.
- First inspect internal textual coherence: abrupt sentence or discourse transitions, broken entities or clauses, unexplained style/terminology shifts, duplicated fragments, title-body contradiction, and mutually inconsistent claims. These are stronger signals than broad topic rarity.
- Contextual evidence: the node text is internally incoherent, contains irrelevant content, contradicts its title/earlier content, or strongly deviates from its own stated topic.
- Structural evidence: the node text lacks meaningful topical consistency with its sampled graph neighbors, or appears connected to an incompatible local community.
- A passage can remain in the same broad domain yet still be anomalous because its local discourse, entities, claims, or title-body relation do not fit.
- Treat isolated spelling, grammar, wording style, text length, and generic vocabulary as non-evidence unless they create a substantive coherence break.
- Default to tie_or_uncertain when both nodes look normal, both look suspicious, or the evidence is only a vague topic/style difference."""

DATASET_SPECIFIC_RULES = {
    "default": GENERIC_RULES,
    "Arxiv": """- Dataset domain: ArXiv academic papers, typically computer science, machine learning, artificial intelligence, and related technical areas.
- Normal contextual behavior: the title/abstract/excerpt maintains a coherent academic research focus in the stated technical field.
- Contextual anomaly evidence: irrelevant non-academic content, text that shifts away from the paper's technical subject, or content that is strongly inconsistent with the apparent research domain.
- Normal structural behavior: neighboring papers should have plausible topical, methodological, or citation-related connections to the central paper.
- Structural anomaly evidence: sampled neighbors are topically unrelated to the central paper, or the central paper appears embedded in a citation neighborhood with no meaningful research connection.
- Do not mark a paper anomalous merely because it uses broad AI terminology, is interdisciplinary within computer science, or discusses a niche method if the text and neighbors remain coherent.""",
    "ArXiv": """- Dataset domain: ArXiv academic papers, typically computer science, machine learning, artificial intelligence, and related technical areas.
- Normal contextual behavior: the title/abstract/excerpt maintains a coherent academic research focus in the stated technical field.
- Contextual anomaly evidence: irrelevant non-academic content, text that shifts away from the paper's technical subject, or content that is strongly inconsistent with the apparent research domain.
- Normal structural behavior: neighboring papers should have plausible topical, methodological, or citation-related connections to the central paper.
- Structural anomaly evidence: sampled neighbors are topically unrelated to the central paper, or the central paper appears embedded in a citation neighborhood with no meaningful research connection.
- Do not mark a paper anomalous merely because it uses broad AI terminology, is interdisciplinary within computer science, or discusses a niche method if the text and neighbors remain coherent.""",
    "History": """- Dataset domain: books about history, described by title and description.
- Normal contextual behavior: the book description stays focused on a historical subject, period, person, event, region, method, or historical interpretation.
- Contextual anomaly evidence: irrelevant content, non-historical content, or description details that strongly deviate from the book's stated historical subject.
- Normal structural behavior: connected books should share meaningful historical themes, periods, places, figures, events, or historiographic topics.
- Structural anomaly evidence: sampled neighboring books are not meaningfully related to the central book's historical content.
- Do not mark a book anomalous merely because it covers a narrow region, a specialized period, or an unusual historical figure if the description and neighbors remain thematically coherent.""",
    "Cora": """- Dataset domain: Cora computer-science papers, usually represented by titles and, when available, abstracts.
- Normal contextual behavior: the paper text remains focused on a computer-science research topic such as machine learning, artificial intelligence, information retrieval, databases, systems, theory, or related subdomains.
- Contextual anomaly evidence: irrelevant content, non-CS content, or text that significantly deviates from the paper's stated computer-science topic.
- Normal structural behavior: neighboring papers should have plausible citation relationships through shared topics, methods, datasets, applications, or research communities.
- Structural anomaly evidence: sampled neighbors are topically unrelated to the central paper or do not have a plausible citation-style relationship.
- Do not mark a paper anomalous merely because it belongs to a different CS subfield, uses older terminology, or has a short/partial abstract if the topic and neighborhood are coherent.""",
    "Pubmed": """- Dataset domain: PubMed medical or biomedical research articles, usually represented by title/abstract-like text.
- Normal contextual behavior: the article text stays focused on a coherent medical, clinical, biological, epidemiological, or biomedical research theme.
- Contextual anomaly evidence: irrelevant content, non-biomedical content, or a clear shift away from the article's main medical/biomedical subject.
- Normal structural behavior: neighboring articles should have meaningful citation/topic relationships through shared diseases, populations, biological mechanisms, clinical questions, methods, or biomedical research areas.
- Structural anomaly evidence: sampled neighbors are medically/topically unrelated to the central article, or the central article appears embedded in a neighborhood without meaningful biomedical connections.
- Rare diseases, severe outcomes, specialized terminology, experimental methods, or unusual populations are not anomaly evidence by themselves if the article and its neighbors remain medically coherent.
- However, do not overuse tie_or_uncertain: if one node is clearly less supported by its sampled biomedical neighbors than the other, choose that node as more anomalous.
- Use tie_or_uncertain only when both nodes have similarly strong evidence, similarly weak evidence, or insufficient neighbor information.
- If both nodes are biomedical but one has a clearer local-context mismatch with its neighbors, still choose A or B rather than tie_or_uncertain.
- When choosing A or B, base the decision on relative local-context mismatch, not on which article is rarer, more technical, longer, or more clinically severe.""",
}

OUTPUT_SCHEMA = """Return JSON with exactly these fields:
{
  "node_a_contextual_evidence": "...",
  "node_a_structural_evidence": "...",
  "node_a_anomaly_score": 0.0,
  "node_b_contextual_evidence": "...",
  "node_b_structural_evidence": "...",
  "node_b_anomaly_score": 0.0,
  "winner": "A" | "B" | "tie_or_uncertain",
  "confidence": 0.0,
  "reason": "...",
  "uncertainty_type": "none" | "both_normal" | "both_suspicious" | "insufficient_context" | "ambiguous"
}"""


def dataset_specific_rules(dataset):
    """Return dataset-specific prompt rules, falling back to generic behavior."""
    return DATASET_SPECIFIC_RULES.get(dataset, DATASET_SPECIFIC_RULES["default"]).strip()


def render_system_prompt(dataset):
    rules = dataset_specific_rules(dataset)
    return (
        "You are an expert judge for text-attributed graph anomaly detection.\n\n"
        "Compare two nodes from the same text-attributed graph and decide which node has stronger evidence of being anomalous.\n\n"
        "Fuse three judgment angles into one decision: contextual anomaly in the node text, structural anomaly against sampled neighbors, and final integrated credibility of the evidence.\n"
        "A graph-context anomaly is not merely unusual wording or a rare topic; it may be an internal discourse/coherence break, a title-body contradiction, or a mismatch with its local neighborhood and expected citation/topic context.\n"
        "Assign each node an absolute anomaly score from 0.0 (well supported and coherent) to 1.0 (strong contextual or structural anomaly), then compare the scores. Use tie_or_uncertain only when the two scores differ by less than 0.05 or evidence is genuinely insufficient.\n\n"
        f"Dataset-specific rules for {dataset}:\n{rules}\n\n"
        "Do not provide step-by-step reasoning. Return only the final JSON."
    )


def render_user_prompt(dataset, node_a, node_b):
    rules = dataset_specific_rules(dataset)
    return f"""Compare the following two graph nodes.

Decision criterion:
Choose the node that has stronger evidence of being anomalous relative to its own text and sampled local graph context.

Dataset-specific decision rules:
{rules}

Node A:
- Node id: {node_a['id']}
- Model prior level: {node_a['prior_level']}
- Text:
{node_a['text']}
- Sampled neighbor snippets:
{node_a['neighbor_snippets']}

Node B:
- Node id: {node_b['id']}
- Model prior level: {node_b['prior_level']}
- Text:
{node_b['text']}
- Sampled neighbor snippets:
{node_b['neighbor_snippets']}

Instructions:
- First assess contextual evidence for each node: inspect local sentence/discourse continuity, entity and claim consistency, title-body agreement, duplicated fragments, and abrupt semantic transitions before considering broad topic.
- Then assess structural evidence for each node: are the sampled neighbors meaningfully related to the node under the dataset-specific relation rule?
- Finally integrate both angles and choose the node with stronger anomaly evidence.
- Assign node_a_anomaly_score and node_b_anomaly_score independently before choosing the winner. Calibrate 0.0 as coherent/well-supported, 0.5 as ambiguous, and 1.0 as strong anomaly evidence.
- The model prior level is only auxiliary and may be wrong.
- Do not simply choose the node with higher prior level unless textual and structural evidence supports it.
- Do not choose a winner for vague topic differences, rare but coherent content, text length, writing style, or generic domain terminology.
- Even when both nodes look normal or both look suspicious, choose A or B when their anomaly scores differ by at least 0.05.
- Use tie_or_uncertain only when the two anomaly scores differ by less than 0.05 or the available text/neighbors are genuinely insufficient.
- Use confidence >= 0.8 only when the comparison is clear.
- Use confidence 0.6-0.8 when there is a plausible preference but some uncertainty.
- Use confidence < 0.6 when choosing tie_or_uncertain.
- Do not provide step-by-step reasoning. Return only the final JSON.

{OUTPUT_SCHEMA}"""

