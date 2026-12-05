"""
src/chat.py
Grounded question-answering and quick-reply streaming chat powered by
Qwen/Qwen2.5-1.5B-Instruct.

Rules enforced in every prompt:
- Answer strictly from the extracted content (no guessing).
- Always preserve numbers, dates, names, and amounts exactly.
- Stream tokens one by one using TextIteratorStreamer.
"""

from threading import Thread
from typing import Dict, Iterator, List, Optional

from src.utils import clean_text

CHAT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# Cache loaded model & tokenizer so they are only loaded once
_CHAT_CACHE: Dict[str, object] = {}


def get_chat_model(model_id: str = CHAT_MODEL_ID):
    """
    Load and cache Qwen2.5-1.5B-Instruct and its tokenizer.
    """
    if model_id not in _CHAT_CACHE:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()

        _CHAT_CACHE[model_id] = (tokenizer, model)
    return _CHAT_CACHE[model_id]


def build_quick_reply_prompt(
    action: str,
    simplify_level: str = "Medium",
    target_language: str = "English",
) -> str:
    """
    Convert a quick-reply button label into a clear user prompt for the chat model.
    """
    prompts = {
        "Simplify": (
            f"Simplify the extracted content at a {simplify_level} reading level "
            "using shorter sentences and clearer words. Keep every number, date, "
            "name, and amount exact."
        ),
        "Summarize": (
            "Summarize the key points of the extracted content in 2 to 3 short, "
            "clear sentences. Keep every number, date, name, and amount exact."
        ),
        "What do I need to do?": (
            "What do I need to do based on the extracted content? List any exact "
            "action items, deadlines, and amounts. Keep every number, date, name, "
            "and amount exact. If none are stated, say so."
        ),
        "Translate": (
            f"Translate the extracted content into {target_language}. Keep every "
            "number, date, name, and amount exact."
        ),
    }
    if action not in prompts:
        raise ValueError(f"Unknown quick-reply action: '{action}'.")
    return prompts[action]


def build_chat_messages(
    question: str,
    extracted_content: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """
    Build grounded chat messages combining strict accuracy rules, the extracted
    content, recent conversation turns, and the current user question.
    """
    cleaned_context = clean_text(extracted_content)
    if not cleaned_context:
        raise ValueError(
            "No extracted content found yet. Please capture, upload, or record something first."
        )

    system_prompt = (
        "You are AccessAble Studio, a careful accessibility assistant.\n"
        "Follow these strict rules:\n"
        "1. Answer ONLY using the Extracted Content provided below.\n"
        "2. Always preserve ALL numbers, dates, names, and monetary amounts exactly as written.\n"
        "3. If the answer is not in the Extracted Content, reply clearly: "
        "'I could not find that in the provided content.' Do NOT guess or invent details.\n"
        "4. Write in clear, easy-to-read language.\n\n"
        f"--- Extracted Content ---\n{cleaned_context}\n--- End of Content ---"
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    # Include recent user/assistant turns for follow-up context
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role")
            text = (msg.get("content") or "").strip()
            if role in ("user", "assistant") and text:
                messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": question.strip()})
    return messages


def stream_chat_answer(
    question: str,
    extracted_content: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    max_new_tokens: int = 256,
    model_id: str = CHAT_MODEL_ID,
) -> Iterator[str]:
    """
    Stream the assistant's grounded answer token by token for Streamlit's st.write_stream.
    """
    import torch
    from transformers import TextIteratorStreamer

    messages = build_chat_messages(
        question=question,
        extracted_content=extracted_content,
        chat_history=chat_history,
    )
    tokenizer, model = get_chat_model(model_id=model_id)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    generation_kwargs = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,  # Deterministic output helps preserve exact numbers/dates
        "pad_token_id": tokenizer.eos_token_id,
    }

    error_holder: List[BaseException] = []

    def _run_generation():
        try:
            with torch.no_grad():
                model.generate(**generation_kwargs)
        except BaseException as exc:
            error_holder.append(exc)
        finally:
            # Ensure the streamer unblocks even if generation fails
            streamer.end()

    thread = Thread(target=_run_generation, daemon=True)
    thread.start()

    for token_text in streamer:
        if token_text:
            yield token_text

    thread.join()
    if error_holder:
        raise error_holder[0]
