# Noticewise · Internship Eligibility Assistant (RAG)

Ask a question about an internship PDF and check the answer against the exact passage and page. The web app, command line and [standalone notebook](notebooks/Noticewise_RAG.ipynb) share the same retrieval and answer checks.

> **Can final-year students apply?**<br>
> Yes. Final-year B.Tech students are eligible to apply.<br>
> **Evidence** · “Final-year B.Tech students are eligible to apply.” — [Lakeview.pdf, page 2](samples/Lakeview.pdf#page=2)

The three sample notices are fictional. Switch from Lakeview to Orchid to see the opposite rule. Select Summit to see what happens when the notice omits a final-year requirement.

## Quick start

**Windows** — Install 64-bit Python 3.12. Open the project folder and double-click **Start.cmd**. It creates a local virtual environment, installs the baseline packages on first use and opens [the app](http://127.0.0.1:8000). Stop the server with Ctrl+C. To add the models, run **Enable-Neural.cmd** and select **Neural RAG** in the browser. Later you can use **Start.cmd** for either mode.

**Google Colab** — Open [Colab](https://colab.research.google.com/), upload [Noticewise_RAG.ipynb](notebooks/Noticewise_RAG.ipynb) and choose **Runtime → Run all**. Set `NEURAL_RAG = True` in section 1 for the model pipeline. Change the file and question in section 5. The notebook creates its own sample PDFs.

**Manual setup** — Run these commands from the project root using Python 3.12. The app binds to the local machine.

```bash
python -m venv .venv
# Windows Command Prompt
.venv\Scripts\activate.bat
# macOS or Linux users should run this instead of the line above
# source .venv/bin/activate

python -m pip install -r requirements.txt
python app.py --open
```

For the neural pipeline, stop the app, activate the same environment and run the following commands. No API key is required. First use downloads the model files from Hugging Face. CPU inference works.

```bash
python -m pip install -r requirements-neural.txt
python app.py --open
```

On Linux, installing a CPU build of PyTorch 2.9.1 first can reduce the download size.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

## Try it

Select a notice or upload a text-based PDF. Ask one question at a time. Click the filename and page next to the source passage to open the PDF. Page numbers count from the first PDF page, even when the printed numbering differs.

| Notice | Question | Expected result |
| --- | --- | --- |
| [Lakeview](samples/Lakeview.pdf) | What is the monthly stipend? | INR 15,000 on page 1 |
| [Orchid](samples/Orchid.pdf) | Can final-year students apply? | No, on page 1 |
| [Summit](samples/Summit.pdf) | What is the deadline? | 2 February 2027 on page 1 |
| [Summit](samples/Summit.pdf) | Can final-year students apply? | No matching evidence |

For the command line, activate the environment and use either form below.

```bash
python ask.py samples/Orchid.pdf "Can final-year students apply?"
python ask.py samples/Summit.pdf "What is the deadline?" --mode neural
```

## How the pipeline works

1. **Extract.** pypdf reads each page separately. Each passage keeps its original filename and page. Long passages use 85-word windows with 20 words of overlap.
2. **Retrieve.** An independent index for each PDF prevents another notice from supplying the answer. Both modes normalize common terms such as “last date” and “deadline”.
3. **Filter.** A similarity threshold and checks for the requested topic and common degree or year qualifications reject some misleading matches. If no candidate remains, the assistant returns “Not stated in the retrieved text.”
4. **Answer and cite.** The app uses the best passing passage. It checks explicit final-year rules and numeric details. If a generated answer loses a number, contradicts a recognized rule or fails the text checks, the app uses a rule or quotes the passage. The PDF reader supplies every citation.

| Component | TF-IDF baseline | Neural RAG |
| --- | --- | --- |
| Representation | Word unigrams and bigrams | [MiniLM sentence embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Ranking | Cosine similarity | FAISS inner product on normalized vectors |
| Minimum score | 0.12 | 0.30 |
| Answer | Source sentence or explicit rule | [FLAN-T5-small](https://huggingface.co/google/flan-t5-small) with evidence checks |
| Setup | No model weights | PyTorch and two downloaded models |

## Evaluate

```bash
python evaluate.py
python evaluate.py --mode neural
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

| Run | Result on the included examples |
| --- | --- |
| TF-IDF baseline | 8/8 |
| Neural pipeline including its checks and fallbacks | 8/8 |
| Offline unit and API tests | 19/19 |

The eight cases check the filename, answer text, page number and presence of the quote in the extracted page. Two cases require abstention. On the tested neural run, FLAN-T5 returned only the year for one deadline. The evidence check restored the complete date by using the source sentence. These small regression tests do not measure accuracy on unseen notices. The GitHub Actions workflow runs the offline tests and baseline on each push and pull request.

## Project files

| Path | Purpose |
| --- | --- |
| [rag.py](rag.py) | PDF extraction, retrieval, generation and evidence checks |
| [app.py](app.py), [static/](static/) | FastAPI app and browser interface |
| [ask.py](ask.py) | Single-question command line |
| [evaluate.py](evaluate.py), [tests/](tests/) | Reproducible examples and regression tests |
| [samples/](samples/), [build_samples.py](build_samples.py) | Fictional PDFs and the script that creates them |
| [build_notebook.py](build_notebook.py) | Rebuild the portable notebook after editing the Python modules |

## Limits and troubleshooting

- The local app accepts one searchable English PDF at a time, up to 5 MB, 80 pages and 250,000 extracted characters. Scans need OCR. Tables, exceptions on different pages and unfamiliar wording can lead to incomplete or incorrect answers. Check the original notice before applying.
- “Not stated” means no suitable passage was found. It does not determine whether an applicant qualifies.
- Uploaded files are processed by the local app on each question. The app does not maintain an upload archive. A hosted Colab session processes any files you choose to upload there. Keep private notices out of Git.
- If port 8000 is occupied, use `python app.py --open --port 8010`. If the models fail to load, verify the neural packages and your internet connection. To use pre-downloaded model directories, set `RAG_MODEL_DIR` to the parent containing `sentence-transformers/all-MiniLM-L6-v2/` and `google/flan-t5-small/`.
