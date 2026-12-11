"""A small, hand-labeled sample dataset of corporate disclosure sentences.

This mirrors the FinanceMTEB-style ESG labeling task: each sentence is tagged
as Environmental, Social, Governance, or None. It is intentionally tiny so the
LoRA fine-tuning demo in ``train_lora.py`` runs end-to-end on a laptop CPU in
well under a minute. Swap this out for a full dataset (e.g. a HuggingFace
ESG dataset) for real training.
"""

from __future__ import annotations

LABELS = ["Environmental", "Social", "Governance", "None"]

SAMPLE_DATA: list[dict[str, str]] = [
    {"text": "The company reduced its carbon emissions by 25% through renewable energy investments.", "label": "Environmental"},
    {"text": "We transitioned our fleet of delivery vehicles to fully electric by the end of the fiscal year.", "label": "Environmental"},
    {"text": "The plant upgraded its wastewater treatment facility to cut pollutant discharge.", "label": "Environmental"},
    {"text": "Our packaging is now 90% recyclable, reducing landfill waste significantly.", "label": "Environmental"},
    {"text": "The firm committed to net-zero greenhouse gas emissions by 2040.", "label": "Environmental"},
    {"text": "A new biodiversity program was launched to restore wetlands near our facilities.", "label": "Environmental"},
    {"text": "We launched a paid parental leave policy covering all full-time employees globally.", "label": "Social"},
    {"text": "The company invested in employee reskilling programs to address automation risk.", "label": "Social"},
    {"text": "A new supplier code of conduct enforces fair labor practices across the supply chain.", "label": "Social"},
    {"text": "Workplace diversity initiatives increased representation of women in leadership by 15%.", "label": "Social"},
    {"text": "The organization funded community health clinics in underserved regions.", "label": "Social"},
    {"text": "Employee safety incidents dropped 40% following new training protocols.", "label": "Social"},
    {"text": "The board added two independent directors to improve oversight.", "label": "Governance"},
    {"text": "Executive compensation is now tied to long-term sustainability targets.", "label": "Governance"},
    {"text": "The company adopted a whistleblower protection policy to improve transparency.", "label": "Governance"},
    {"text": "Shareholders approved a proposal to separate the CEO and Chairman roles.", "label": "Governance"},
    {"text": "An independent audit committee now reviews all related-party transactions.", "label": "Governance"},
    {"text": "The firm disclosed a new anti-corruption and bribery prevention framework.", "label": "Governance"},
    {"text": "Quarterly revenue grew 8% driven by strong demand in the Asia-Pacific region.", "label": "None"},
    {"text": "The company announced a new flagship smartphone with improved battery life.", "label": "None"},
    {"text": "Our marketing team launched a rebranding campaign ahead of the holiday season.", "label": "None"},
    {"text": "The merger is expected to close in the third quarter pending regulatory approval.", "label": "None"},
    {"text": "A new data center was opened to support growing cloud computing demand.", "label": "None"},
    {"text": "The company reported earnings per share of $2.14, beating analyst estimates.", "label": "None"},
]


def label2id() -> dict[str, int]:
    return {label: idx for idx, label in enumerate(LABELS)}


def id2label() -> dict[int, str]:
    return {idx: label for idx, label in enumerate(LABELS)}
