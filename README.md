# AI AccessAble

An AI-powered accessibility assistant built with Python and Streamlit that helps people with visual impairment, dyslexia, or difficulty understanding complex text **read documents**, **simplify language**, and **listen aloud**.

---

## Problem Statement

Everyday documents—such as medical instructions, legal notices, school handouts, and scanned PDFs—are often locked inside images or written in dense, jargon-heavy language. For people with visual impairments, dyslexia, low literacy, or cognitive fatigue, accessing this information requires switching between separate OCR tools, dictionaries, and screen readers.

**AI AccessAble** brings these tools into one accessible, step-by-step interface:
1. Extract text from images and PDFs.
2. Rewrite complex text into clearer language at a chosen reading level.
3. Read the text aloud in **English**, **Tamil**, or **Hindi**—inside a UI that adapts its own font size and contrast for the user.

---

## Features

- **Unified Step-by-Step Workflow (`app.py`)**: Upload a document → extract text → choose a simplification level → simplify → listen aloud, with `st.session_state` preserving results across clicks.
- **Document OCR (`src/ocr.py`)**: Extracts clean text from `.png`, `.jpg`/`.jpeg`, and `.pdf` files using `EasyOCR` and `pdf2image`, marks PDF page breaks (`--- Page N ---`), and catches blank or unreadable files with clear messages.
- **Adjustable Text Simplification (`src/simplify.py`)**: Supports **Light**, **Medium**, and **Very Simple** simplification levels and compares **Flesch-Kincaid Grade Level** before and after using `textstat`.
- **Multilingual Read Aloud (`src/tts.py`)**: Converts text to MP3 audio via `gTTS` in **English**, **Tamil**, or **Hindi**, with a **slower speech speed** toggle and automatic text chunking (`split_text_into_chunks`) so long documents do not fail.
- **Built-in App Accessibility Controls**: Sidebar **Font size slider** (`14–28 px`) and **High-contrast mode** (black background with high-visibility text and borders).
- **Export Options**: Download buttons for **extracted text (`.txt`)**, **simplified text (`.txt`)**, and **generated speech (`.mp3`)**.
- **Fine-Tuning & Evaluation Notebooks (`notebooks/`)**: Google Colab notebooks to QLoRA fine-tune `Qwen2.5-0.5B-Instruct` on WikiLarge Simple Wikipedia pairs and benchmark Base vs. Fine-tuned models and OCR accuracy.

---

## Architecture Diagram

```mermaid
flowchart TD
    U["User Uploads PNG / JPG / PDF or Pastes Text"] --> OCR["src/ocr.py: extract_text() via EasyOCR + pdf2image"]
    OCR --> ED["Editable Extracted Text + Download .txt"]
    ED --> SIMP["src/simplify.py: simplify_text() + textstat Grade Level"]
    SIMP --> LVL["Choose Level: Light / Medium / Very Simple"]
    LVL --> SIMP_OUT["Editable Simplified Text + Download .txt"]
    ED --> TTS["src/tts.py: text_to_speech() via gTTS Chunking"]
    SIMP_OUT --> TTS
    TTS --> AUDIO["Streamlit Audio Player + Download .mp3"]

    SB["Sidebar: Font Size, High-Contrast Mode, Language, Slow Speech"] -.-> ED
    SB -.-> SIMP_OUT
    SB -.-> AUDIO
```

---

## Project Structure

```text
AI project 1/
├── app.py                              # Main Streamlit web application
├── requirements.txt                    # App Python dependencies
├── .gitignore                          # Git ignore rules for Python
├── README.md                           # Project documentation
├── src/
│   ├── __init__.py
│   ├── ocr.py                          # Image & PDF OCR with error handling
│   ├── simplify.py                     # Text simplification & readability metrics
│   ├── tts.py                          # Chunked multilingual gTTS audio output
│   └── utils.py                        # Text cleaning, word count, reading time, WER
├── tests/
│   ├── test_ocr.py                     # OCR unit tests using sample PNG
│   ├── test_simplify.py                # Simplification level & validation tests
│   ├── test_tts.py                     # Chunking & language code unit tests
│   └── test_utils.py                   # Utility function unit tests
├── data/
│   └── sample.png                      # Sample image for quick OCR testing
└── notebooks/
    ├── finetune_simplifier.ipynb       # Colab QLoRA fine-tuning (Qwen2.5-0.5B-Instruct)
    └── evaluate.ipynb                  # Model & OCR evaluation notebook
```

---

## Tech Stack

| Layer | Tools & Libraries |
| :--- | :--- |
| **Web UI & Accessibility** | `Streamlit`, custom CSS (font-size slider & high-contrast theme) |
| **OCR (Images & PDFs)** | `EasyOCR`, `Pillow`, `pdf2image` (+ Poppler for PDFs), `NumPy` |
| **Text Simplification (App)** | `Hugging Face Transformers` (`google/flan-t5-small`), `PyTorch`, `textstat` |
| **Fine-Tuning (Colab Notebook)** | `Qwen/Qwen2.5-0.5B-Instruct`, `PEFT` (LoRA), `TRL` (`SFTTrainer`), `bitsandbytes` (4-bit NF4), `datasets` (`eilamc14/wikilarge-clean`) |
| **Text-to-Speech** | `gTTS` (English, Tamil, Hindi) |
| **Evaluation & Testing** | `evaluate` (SARI, ROUGE-L), `jiwer` (OCR WER), `unittest` |

---

## Setup & Installation

### 1. Clone the repository & create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note for PDF uploads (`pdf2image`):** Installing Poppler on your system and adding its `bin` folder to your `PATH` is required to convert `.pdf` files into images. Image uploads (`.png`, `.jpg`, `.jpeg`) work without Poppler.

### 3. Run the unit tests

```bash
python -m unittest discover -s tests -v
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

*(On Windows, if `streamlit` is not recognized, run `python -m streamlit run app.py`.)*

### 5. Optional: Fine-Tune & Evaluate in Google Colab

1. Open [notebooks/finetune_simplifier.ipynb](notebooks/finetune_simplifier.ipynb) in Google Colab with **Runtime -> Change runtime type -> T4 GPU** and run all cells to save `./qwen2.5-0.5b-simplifier-lora`.
2. Run [notebooks/evaluate.ipynb](notebooks/evaluate.ipynb) in the same runtime to benchmark the base vs. fine-tuned model and OCR accuracy.

---

## Results

Run [notebooks/evaluate.ipynb](notebooks/evaluate.ipynb) in Google Colab and paste its generated Markdown table below:

| Component / Model | Reading Grade Level | SARI | ROUGE-L (%) | Facts Preserved (%) | OCR WER | Speed per Request |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Test Text | *TBD* | — | — | 100.0% | — | — |
| Reference Simplification | *TBD* | — | 100.00 | — | — | — |
| Base Model (`Qwen2.5-0.5B-Instruct`) | *TBD* | *TBD* | *TBD* | *TBD* | — | *TBD* |
| Fine-Tuned Model (LoRA) | *TBD* | *TBD* | *TBD* | *TBD* | — | *TBD* |
| EasyOCR (10 Sample Images) | — | — | — | — | *TBD* | *TBD* |

*(Replace `*TBD*` values after running `notebooks/evaluate.ipynb` on your Colab T4 GPU.)*

---

## Screenshots

> Add your screenshots to a `docs/screenshots/` folder and link them here before submitting or sharing the repo.

| Screen | Description | Preview |
| :--- | :--- | :--- |
| **Step 1: OCR Extraction** | Uploading an image/PDF and editing extracted text | `![OCR Step](docs/screenshots/step1_ocr.png)` |
| **Step 2: Text Simplification** | Selecting a simplify level and comparing reading grade levels | `![Simplify Step](docs/screenshots/step2_simplify.png)` |
| **Step 3: Read Aloud & High Contrast** | High-contrast mode with audio playback in English/Tamil/Hindi | `![High Contrast & Audio](docs/screenshots/step3_read_aloud.png)` |

---

## Limitations

- **Internet Required for Speech (`gTTS`)**: Text-to-speech synthesis calls Google's TTS endpoint and requires an active internet connection.
- **Poppler Dependency for PDFs**: Reading `.pdf` files requires Poppler to be installed separately on the machine running the app.
- **English-Centric Readability & Simplification**: `textstat` grade-level metrics and the default `flan-t5-small` / WikiLarge fine-tuning dataset target English text, even though OCR and TTS also support Tamil and Hindi.
- **CPU Inference Speed**: Running OCR and transformer simplification on a CPU-only laptop takes several seconds per request compared to a GPU.
- **Colab Adapter Separation**: The QLoRA fine-tuned `Qwen2.5-0.5B-Instruct` adapter is trained and evaluated in `notebooks/`, while `app.py` uses `google/flan-t5-small` by default so the app runs easily on student laptops without a GPU.

---

## Future Work

- **Integrate the Fine-Tuned LoRA Model into `app.py`**: Add a model selector in `src/simplify.py` to load the saved `Qwen2.5-0.5B-Instruct` LoRA adapter when a GPU or local weights are present.
- **Offline Text-to-Speech Fallback**: Support offline TTS (such as `pyttsx3` or local neural voices) when internet access is unavailable.
- **Multilingual Simplification**: Fine-tune or prompt multilingual models to simplify Tamil and Hindi text directly.
- **Dyslexia-Friendly Typography**: Add an OpenDyslexic font toggle, adjustable line/letter spacing, and sentence-by-sentence audio highlighting.

---

## 2-Minute Demo Video Script

Use this script when recording your project walkthrough (total time: ~2:00):

- **0:00 – 0:20 | Introduction & Problem**
  - *Show:* Title screen / `app.py` landing view.
  - *Say:* "Hi, I'm [Your Name], and this is **AI AccessAble**, an accessibility assistant for people with visual impairment, dyslexia, or difficulty reading complex documents. Instead of juggling separate OCR, simplification, and screen-reader apps, AI AccessAble puts all three into one accessible workflow."

- **0:20 – 0:45 | Built-In Accessibility & Step 1 (OCR)**
  - *Show:* Move the **Font size** slider, toggle **High-contrast mode**, upload `data/sample.png` (or a multi-line document image), and click **Extract text**.
  - *Say:* "First, users can adjust the app itself using the font-size slider and high-contrast mode in the sidebar. In Step 1, I upload a document image and click Extract text. EasyOCR reads the image, cleans the text, shows word count and reading time, and lets me edit or download the `.txt` file."

- **0:45 – 1:15 | Step 2 (Simplify Text)**
  - *Show:* Paste or use extracted text, move the **Choose simplify level** slider to **Very Simple**, click **Simplify text**, and highlight the Original vs. Simplified Grade Level metrics.
  - *Say:* "Next, in Step 2, the user chooses a simplification level—Light, Medium, or Very Simple—and clicks Simplify text. The app rewrites the text into shorter, clearer language and uses `textstat` to show how much the reading grade level dropped."

- **1:15 – 1:40 | Step 3 (Multilingual Read Aloud)**
  - *Show:* Switch the sidebar **Language** dropdown (e.g., English / Tamil / Hindi), toggle **Slower speech speed**, click **Read aloud**, and press play on the Streamlit audio player.
  - *Say:* "In Step 3, the user picks whether to listen to the simplified or original text, selects English, Tamil, or Hindi, and clicks Read aloud. Long text is automatically split into chunks so `gTTS` generates smooth MP3 audio that plays right in the browser or downloads for offline listening."

- **1:40 – 2:00 | Fine-Tuning, Evaluation & Wrap-Up**
  - *Show:* Briefly scroll through `notebooks/finetune_simplifier.ipynb` (loss plot) and `notebooks/evaluate.ipynb` (results table).
  - *Say:* "Finally, I also built Colab notebooks to QLoRA fine-tune `Qwen2.5-0.5B-Instruct` in 4-bit on Simple Wikipedia pairs with zero data leakage, and evaluate reading level, SARI, fact preservation, and EasyOCR word error rate. Thanks for watching!"
