"""
Gradio Demo for Vision-R1.
"""

import argparse
import os
import sys
from typing import Tuple

import gradio as gr
import torch
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.generation import build_processor_inputs, decode_generated_tokens
from src.model import load_peft_checkpoint
from src.prompting import build_prompt_text
from src.rewards import extract_answer_content
from src.utils import get_device

MODEL = None
PROCESSOR = None
DEVICE = None


def load_model(checkpoint_path: str):
    """Load the model and processor for the Gradio app."""
    global MODEL, PROCESSOR, DEVICE

    DEVICE = get_device()
    print(f"Loading model on {DEVICE}...")
    MODEL, PROCESSOR, DEVICE = load_peft_checkpoint(checkpoint_path, device=DEVICE)
    print("Model loaded successfully!")


def format_response(response: str, show_thinking: bool = True) -> str:
    """Format the model response for display."""
    think_start = response.find("<think>")
    think_end = response.find("</think>")

    thinking = ""
    if think_start >= 0 and think_end > think_start:
        thinking = response[think_start + 7 : think_end].strip()

    answer = extract_answer_content(response)

    output_parts = []
    if show_thinking and thinking:
        output_parts.append("## Reasoning Process\n")
        output_parts.append(f"```\n{thinking}\n```\n")

    output_parts.append("## Final Answer\n")
    if answer:
        output_parts.append(f"**{answer}**")
    else:
        output_parts.append("*Could not extract a clear answer*")
    return "\n".join(output_parts)


@torch.no_grad()
def inference(
    image: Image.Image,
    question: str,
    temperature: float = 0.6,
    max_tokens: int = 1024,
    show_thinking: bool = True,
) -> Tuple[str, str]:
    """Run inference on an image with a question."""
    if MODEL is None:
        return "Error: Model not loaded. Please restart with a valid checkpoint.", ""
    if image is None:
        return "Error: Please upload an image.", ""
    if not question.strip():
        return "Error: Please enter a question.", ""

    if image.mode != "RGB":
        image = image.convert("RGB")

    prompt_text = build_prompt_text(PROCESSOR, question, prime_thinking=True)
    inputs = build_processor_inputs(
        PROCESSOR,
        texts=[prompt_text],
        images=[image],
        device=DEVICE,
    )

    generated_ids = MODEL.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        pad_token_id=PROCESSOR.tokenizer.pad_token_id,
    )

    raw_output = decode_generated_tokens(
        PROCESSOR, generated_ids, inputs.input_ids.shape[1]
    )[0]
    full_response = "<think>" + raw_output
    return format_response(full_response, show_thinking), full_response


def create_demo():
    """Create the Gradio interface."""
    with gr.Blocks(
        title="Vision-R1: Visual System 2 Reasoning",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
        # Vision-R1: Visual System 2 Reasoning

        Upload an image and ask a question. The model will show its reasoning process
        before providing an answer.

        **Tip:** For geometry problems, try questions like:
        - "What is the value of x?"
        - "Find the area of the shaded region."
        - "Calculate the length of side AB."
        """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Upload Image", height=400)
                question_input = gr.Textbox(
                    label="Question",
                    placeholder="Enter your question about the image...",
                    lines=2,
                )

                with gr.Accordion("Advanced Settings", open=False):
                    temperature = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0.6,
                        step=0.1,
                        label="Temperature",
                    )
                    max_tokens = gr.Slider(
                        minimum=256,
                        maximum=2048,
                        value=1024,
                        step=128,
                        label="Max Tokens",
                    )
                    show_thinking = gr.Checkbox(
                        value=True,
                        label="Show Reasoning Process",
                    )

                submit_btn = gr.Button("Submit", variant="primary")

            with gr.Column(scale=1):
                output = gr.Markdown(label="Response")
                with gr.Accordion("Raw Output", open=False):
                    raw_output = gr.Textbox(
                        label="Raw Model Output",
                        lines=10,
                        interactive=False,
                    )

        gr.Examples(
            examples=[
                ["What shapes do you see in this image?"],
                ["Find the value of x in this geometry problem."],
                ["Calculate the area of the triangle."],
                ["What is the relationship between angles A and B?"],
            ],
            inputs=[question_input],
        )

        submit_btn.click(
            fn=inference,
            inputs=[image_input, question_input, temperature, max_tokens, show_thinking],
            outputs=[output, raw_output],
        )
        question_input.submit(
            fn=inference,
            inputs=[image_input, question_input, temperature, max_tokens, show_thinking],
            outputs=[output, raw_output],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Vision-R1 Gradio Demo")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--share", action="store_true", help="Create a public link")
    parser.add_argument("--port", type=int, default=7860, help="Port to run the server on")
    args = parser.parse_args()

    load_model(args.checkpoint)
    demo = create_demo()
    demo.launch(share=args.share, server_port=args.port, server_name="0.0.0.0")


if __name__ == "__main__":
    main()
