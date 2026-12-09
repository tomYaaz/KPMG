# Running instructions

This is the file to follow. Every command below is run from the repository root: the folder that contains this file, `phase1/`, `phase2/`, `assignment/`, and `requirements.txt`.

The assignment text is `assignment/readme.md`. The sample forms are in `assignment/phase1_data/`. The benefit pages are in `assignment/phase2_data/`.

Use Python 3.11. Install once. First move into the repository root (the clone directory, wherever you put it), then:

```bash
cd /path/to/this/repository
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Each new terminal goes back to that same folder and activates the environment again:

```bash
cd /path/to/this/repository
source .venv/bin/activate
```

If Streamlit asks for an email, press Enter.

Stop a running program with Ctrl+C in its terminal.

## Credentials

Paste these into the terminal that starts Phase 1, and into the terminal that starts the Phase 2 service. Use the values from the assignment email or your own. The deployment names are the names in Azure. The usual names are in parentheses. The chat window does not need them.

```bash
export AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT="https://<your-resource>.cognitiveservices.azure.com/"
export AZURE_DOCUMENT_INTELLIGENCE_KEY="<document-intelligence-key>"
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_API_KEY="<azure-openai-key>"
export AZURE_OPENAI_API_VERSION="2024-10-21"
export AZURE_OPENAI_GPT_DEPLOYMENT="<gpt-4o-deployment-name>"          # (gpt-4o)
export AZURE_OPENAI_MINI_DEPLOYMENT="<gpt-4o-mini-deployment-name>"    # (gpt-4o-mini)
export AZURE_OPENAI_EMBEDDING_DEPLOYMENT="<ada-deployment-name>"       # (text-embedding-ada-002)
```

Phase 1 uses Document Intelligence and GPT-4o. Phase 2 uses GPT-4o, GPT-4o mini, and Ada. The values stay in that terminal until you close it.

## Phase 1

In one terminal, from the repository root, after the environment and the exports:

```bash
streamlit run phase1/app.py
```

Open the local URL it prints, usually `http://localhost:8501`.

1. Choose English or Hebrew.
2. Upload a form. The three filled examples are `assignment/phase1_data/283_ex1.pdf`, `assignment/phase1_data/283_ex2.pdf`, and `assignment/phase1_data/283_ex3.pdf`.
3. Click **Extract fields**. The page names the step in progress, then shows the JSON, the detected language of the filled-in values, estimated completeness, estimated accuracy, and any failed check.

Separate PDFs in `phase1/generated_samples/` were created to test different behaviors: a full Hebrew form, an English form, a partial form, signature cases, checkbox cases, unusual field values, and a small unreadable scan. With the environment active and the Azure exports set in that terminal, this command runs all of them, together with the three assignment forms:

```bash
python -m phase1.eval_generated --live
```

That run helped discover some of the OCR weaknesses listed under Limitations.

Phase 1 can stay open while you run Phase 2. If it is still using port 8501, start the Phase 2 chat on another port, as below.

## Phase 2

Phase 2 is two programs: one service, and one chat window per user.

**Terminal 1 — service.** Repository root, environment, and the exports. The current directory must contain the `phase2` folder. Then:

```bash
uvicorn phase2.api:app --port 8000
```

Leave it running. A quick check from another terminal:

```bash
curl http://127.0.0.1:8000/health
```

The reply includes `"benefitCells": xxx`.

**Statistics.** No extra program. With the service still running on port 8000, open:

```text
http://127.0.0.1:8000/stats
```

The page is read from the operational log of this server. The table shows benefit cells, requests, fallbacks, rejected information, provider errors, average latency, and the alert. The alert is `high_error_rate` when errors are at least 25% of the requests and there have been at least 5 requests. Otherwise it is `none`. The explanations are under the table.

**Fallbacks.** A fallback is a question where no particular subject was identified. A high number can show that the knowledge base can be enriched to target more subjects, because the required subject was not found.

**Rejected information.** Rejected information is a discount whose origin could not be traced. It is a price, a percentage, a shekel amount, or a free-of-charge claim in the draft that is not written in the quoted benefit. Unsupported benefit figures are omitted. The member sees the quoted benefit, or a sentence that The knowledge base does not support that query. A high number can help point to hallucinations before they reach the consumer. Citing a discount that does not exist is a poor customer experience.

**Provider errors.** A provider error is a turn that ended because the model service failed. Open a category to read its count and what it means.

The page does not show questions, answers, or the rejected values. Refresh the page after more chats to see the new totals.

**Terminal 2 — first user.** Repository root and environment. This terminal does not need the exports.

```bash
streamlit run phase2/ui.py --server.port 8501
```

If port 8501 is already taken, use `--server.port 8502` and open that URL instead.

Open the URL it prints. The only input is the chat box. The page asks for one detail at a time:

1. First name
2. Last name
3. Identity number — 9 digits that pass the Israeli checksum. `123456782` is valid. Spaces and dashes are accepted.
4. Gender — male, female, or other
5. Age — a whole number from 0 to 120
6. Health fund — Clalit, Maccabi, or Meuhedet
7. HMO card number — any 9 digits, for example `111111111`
8. Tier — gold, silver, or bronze

When the list is complete, the chat repeats the same details. Reply `yes` or `כן` to confirm, or name the correction. After confirmation, ask about that member's benefits, for example:

- `What are my benefits?`
- `What is the discount on fillings?`
- `How much do glasses cost?`

Use the language control at the top for the next replies. **Restart** asks for confirmation, then clears that window's chat.

## Optional: two users at once

Leave the service on port 8000. Start a second chat in a third terminal, again from the repository root (environment only):

```bash
streamlit run phase2/ui.py --server.port 8502
```

Open both addresses, for example `http://localhost:8501` and `http://localhost:8502`. Each address keeps its own chat. Both use the same service.

Give each window a different member, then send messages in both windows without waiting for the other reply to finish.

| | Window 8501 | Window 8502 |
|---|---|---|
| Name | Dana Levi | Noam Cohen |
| Identity number | 123456782 | 000000018 |
| Gender | female | male |
| Age | 34 | 41 |
| Fund | Clalit | Maccabi |
| Card | 111111111 | 222222222 |
| Tier | gold | silver |

A second tab of the same address shares one saved chat. A second user needs a second address.

## Behavior

**Phase 1**

- Credentials come from the terminal that started the page.
- Each file is sent to Document Intelligence once per attempt. A dropped connection is tried once and then up to 3 more times. A refused key, a missing deployment, and a used-up quota are not tried again. The page shows the same connection message for all of them.
- A missing or unreadable field is `""`.
- Estimated completeness and estimated accuracy come from handwriting words and OCR confidence. They are an estimate for that page. A page with no handwriting scores 100% on both. Under 90% on either grade, the page suggests a clearer image.
- A value that fails a check, such as the identity checksum or an impossible date, stays in the JSON and is listed.
- A 10-digit identity number is kept in full so the JSON stays accurate to the text written on the form. It is flagged because that length does not match the format of an Israeli identity number.
- Letters written on the signature line are kept. The printed X beside חתימה is part of the blank form.

**Phase 2**

- The service answers one request and keeps no member. Refreshing a window restores that window's chat. Restart clears it after you confirm.
- Two tabs of one address share one chat. Two users need two ports, as above.
- One invalid answer is asked again. `123456789` fails the identity checksum. A card number is 9 digits with no checksum. Leumit is not one of the three funds.
- A benefit question asked while a detail is still missing is dropped, and the chat continues with the next missing detail.
- During confirmation, an unclear reply, a correction, or a benefit question stays on that step. A clear `yes` or `כן`, after the list is on screen, confirms the saved details. A benefit question asked while that list was already complete is answered by the same confirmation.
- Answers use the confirmed fund and tier. A question about another fund is refused. A price or discount that is not in the quoted benefit is refused. A broad question lists that member's benefits, one per line.
- The benefit text is written in Hebrew and checked against the file. With English selected, the next call translates it, and the checked figures are written back into the English text. If Hebrew letters remain, they are removed and the figures stay.
- After confirmation, the model sees the last 6 turns. The screen keeps the whole chat, and the profile is sent again with every message. This choice is motivated by protecting both cost and context bloating that leads to poorer performance.
- The first benefit questions can be slower while the catalog embeddings are built.

## Limitations

**Phase 1**

- Document Intelligence groups words by line. On `283_ex2` it recognized the family name `הלוי` and placed it on the next line, beside the birth date, instead of on the family-name line. That grouping produced extraction errors. Prompt corrections could not fix them without relying on bad engineering practices, so the extraction follows the OCR line.  
- On the generated Hebrew forms, `ר` in `רטובה` is read as `ב`, and the field comes back as `בטובה`. The pipeline keeps that OCR word.
- Document Intelligence cannot identify Hebrew letters drawn as separate glyphs. It reads those shapes as digits.

**Phase 2**

- Q&A answers can feel repetitive and provide little knowledge. The reply may use only the six HTML files in `assignment/phase2_data/`, so a question such as “what is optometry?” stays inside that short text and does not add a general explanation.
