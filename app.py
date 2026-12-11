"""Gradio web app for the ESG-BERT Analyzer.

Classifies a sentence of corporate disclosure text into Environmental,
Social, Governance, or None, using a FinBERT-family model (optionally
LoRA fine-tuned via ``src/esg_analyzer/train_lora.py``).

Run with:
    python app.py
"""

from __future__ import annotations

import os

import gradio as gr

from src.esg_analyzer.classifier import get_default_classifier

EXAMPLES = [
    "The company reduced its carbon emissions by 25% through renewable energy investments.",
    "We launched a paid parental leave policy covering all full-time employees globally.",
    "The board added two independent directors to improve oversight.",
    "Quarterly revenue grew 8% driven by strong demand in the Asia-Pacific region.",
]


def classify(text: str) -> dict[str, float]:
    if not text or not text.strip():
        return {}
    classifier = get_default_classifier()
    prediction = classifier.predict(text.strip())
    return prediction.scores


def build_app() -> gr.Blocks:
    classifier = get_default_classifier()
    mode = "LoRA fine-tuned adapter" if classifier.using_fine_tuned_adapter else "pretrained FinBERT-ESG"

    with gr.Blocks(title="ESG-BERT Analyzer") as demo:
        gr.Markdown(
            f"""
            # 🏦 ESG-BERT Analyzer
            Classify corporate disclosure text into **Environmental**, **Social**,
            **Governance**, or **None** using a fine-tuned financial LLM.

            Current model: `{classifier.model_id}` ({mode})
            """
        )
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="Corporate disclosure text",
                    placeholder="e.g. The company reduced its carbon emissions by 25%...",
                    lines=4,
                )
                submit_btn = gr.Button("Classify", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=text_input)
            with gr.Column():
                output_label = gr.Label(label="ESG Classification", num_top_classes=4)

        submit_btn.click(fn=classify, inputs=text_input, outputs=output_label)
        text_input.submit(fn=classify, inputs=text_input, outputs=output_label)

    return demo


if __name__ == "__main__":
    app = build_app()
    # Hugging Face Spaces sets PORT=7860 and expects the app to bind 0.0.0.0;
    # locally we default to 127.0.0.1 on an uncommon port.
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
    port = int(os.environ.get("PORT", "7860" if os.environ.get("SPACE_ID") else "7891"))
    app.launch(server_name=host, server_port=port)
