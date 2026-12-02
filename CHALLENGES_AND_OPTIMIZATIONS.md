# Voice Agent Challenges & Optimizations Log

A summary of the latest telephony, pipeline, and latency challenges encountered in **Vobiz-X-Pipecat** and the optimizations implemented to resolve them.

---

## 1. Inbound Calls Hearing "Line is Busy" (`ERR_NGROK_3200` & Vobiz `8011`)
* **Challenge:** Dialing the Vobiz number (`+91 80715 81621`) immediately returned a carrier busy signal.
* **Root Causes:**
  1. `server.py` (port `7860`) and the `ngrok` tunnel were offline (`ERR_NGROK_3200`).
  2. Vobiz hangup webhook logs showed `HangupCause=USER_BUSY`, `HangupCauseCode=8011 (Invalid Answer XML)` due to an unescaped `&` in `<Stream>` (`...&lang=en`) and a `<Gather>` element placed before `<Stream>` in the same `<Response>` block.
* **Optimization / Fix:**
  * Updated [`server.py`](server.py) (`/answer` and `/gather-language`) to remove the conflicting `<Gather>` tag (since `bot.py` already handles IVR audio and DTMF/voice selection over the WebSocket) and escaped XML query parameters with `&amp;`.

---

## 2. Silent Call on Connect (Startup Race Condition)
* **Challenge:** Calls connected, but the caller heard ~11 seconds of dead silence and disconnected.
* **Root Cause:** `play_greeting()` in [`bot.py`](bot.py) used a fixed `asyncio.sleep(0.30)` and pushed `TTSAudioRawFrame` directly to `transport.output().process_frame(...)` before `StartFrame#0` had propagated past `SarvamSTTService._connect()`. This caused `FastAPIWebsocketOutputTransport#0 destination [None] not registered` and dropped the 84KB IVR prompt.
* **Optimization / Fix:**
  * Triggered `play_greeting()` from `@transport.event_handler("on_client_connected")`.
  * Queued `TTSStartedFrame`, `TTSAudioRawFrame`, and `TTSStoppedFrame` via `task.queue_frame(...)` so audio only plays after pipeline startup completes.
  * Cancelled `greeting_task` and `_fallback_task` cleanly inside `on_client_disconnected`.

---

## 3. Unexpected Hindi Response Before Language Selection
* **Challenge:** An English query (*"Can you give me information about the Nimbus Serum?"*) received a Hindi cached response before any language was selected.
* **Root Cause:**
  1. The IVR prompt (`ivr_select_lang_8k.wav`) begins with Marathi and Hindi before English.
  2. On an English cache miss in `MultilingualSemanticCache` ([`semantic_cache.py`](semantic_cache.py)), the cross-language fallback matched the Hindi cache (`0.8893` similarity) and returned the Hindi overview.

---

## 4. High STT Latency (1.1s – 3.4s) Even on Semantic Cache Hits
* **Challenge:** Even when queries hit the semantic cache (`llm_ttft_ms: 0.0`), total response felt slow because `stt_latency_ms` was `1,100–3,400 ms` across English, Hindi, and Marathi.
* **Root Causes:**
  1. STT runs *before* the text-based semantic cache in the pipeline, so cache hits only skip the LLM, not STT.
  2. `STT_PROVIDER=sarvam` (`saaras:v2.5`) buffered utterances until speech ended instead of streaming word-by-word like Deepgram.
* **Optimization / Fix:**
  * Set `STT_PROVIDER=hybrid` in [`.env`](.env).
  * Implemented `SwitchableSTTProcessor` in [`bot.py`](bot.py) (and added the missing `StartFrame` import):
    * **English (`en`) & Hindi (`hi`)** route to **Deepgram (`nova-3-general`)** for real-time streaming STT.
    * **Marathi (`mr`)** lazily initializes and switches to **Sarvam AI (`saaras:v2.5`)** only when Marathi is selected (avoiding unused WebSocket connections on English/Hindi calls).

---

## 5. High Non-Cache LLM TTFT on Hindi & Marathi
* **Challenge:** Non-cache LLM TTFT was elevated on Indic languages (e.g., `2,141.2 ms` avg for Marathi, `1,203.2–1,521.7 ms` for Hindi) due to prompt prefill overhead and Devanagari token density.
* **Optimization / Fix:**
  * Summarized `_get_language_instructions()` in [`bot.py`](bot.py) for Hindi and Marathi by **~70%** (down to 5 concise lines each, matching English) while preserving Devanagari-only output, native vocabulary rules, numbers-in-words, and mid-call flow guards.
  * Confirmed per-turn RAG context pruning in `SemanticRAGProcessor` strips `[Retrieved Website Knowledge]:` from previous turns and caps history to the system prompt + last 6 messages across all languages.

---

## Measured Results (Latest Post-Optimization Hindi Call)
Comparing pre-optimization Hindi calls ([`0ba786fd`](logs/evals/2026-11-25_15-55-10_0ba786fd-5dba-4467-9e90-b479cd6e5e23_scorecard.json), [`ee724d34`](logs/evals/2026-11-25_15-45-11_ee724d34-46f8-481f-91e1-970672f7ffbc_scorecard.json)) against the latest Hindi call ([`e38e78c8`](logs/evals/2026-11-25_17-14-23_e38e78c8-75d9-49b2-82b1-7cc53aa4852d_scorecard.json)):

| Metric | Before (Sarvam STT + Verbose Prompt) | After (Hybrid Deepgram STT + Summarized Prompt) |
| :--- | :---: | :---: |
| **Avg STT Latency** | 1,555.6 ms – 2,166.6 ms | **0.0 ms** |
| **Avg LLM TTFT (Non-Cache)** | 1,203.2 ms – 1,521.7 ms | **859.5 ms** *(324–336 ms on short turns)* |
| **Avg TTFA (Non-Cache)** | 2,393.5 ms – 3,908.5 ms | **859.5 ms** |
| **Min TTFA** | 1,558.6 ms – 1,742.2 ms | **324.4 ms** |
