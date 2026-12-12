#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import aiohttp
from typing import Dict, List, Optional, Set, Tuple
from dotenv import load_dotenv
from fastapi import WebSocketDisconnect
from loguru import logger
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputDTMFFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_start.min_words_user_turn_start_strategy import MinWordsUserTurnStartStrategy
from pipecat.turns.user_start.transcription_user_turn_start_strategy import TranscriptionUserTurnStartStrategy
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.serializers.vobiz import (
    HANGUP_BOTH,
    VobizFrameSerializer,
    parse_vobiz_start,
)
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.sarvam.tts import SarvamHttpTTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.utils.text.base_text_aggregator import Aggregation, AggregationType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

load_dotenv(override=True)


# ── Nimbus Knowledge Base (SimpleRAG Engine & Semantic Cache) ──
from rag import SimpleRAG, get_rag
from semantic_cache import CacheHitFrame, SemanticResponseCache, get_semantic_cache

rag = get_rag()
semantic_cache = get_semantic_cache()
_NIMBUS_DATA_DIR = Path(__file__).resolve().parent / "nimbus-voice-agent-starter" / "data"
_CONSOLIDATED_PATH = _NIMBUS_DATA_DIR / "nimbus_consolidated_knowledge.json"
if _CONSOLIDATED_PATH.exists():
    _ck = json.loads(_CONSOLIDATED_PATH.read_text(encoding="utf-8"))
    _co = _ck.get("company", {})
    _pol = _ck.get("policies", {})
    NIMBUS_COMPANY_INFO = (
        f"Nimbus Company Profile & Policies:\n"
        f"- Headquarters: {_co.get('hq', 'Austin, TX')}, Founded: {_co.get('founded', '2014')}\n"
        f"- Overview: {_co.get('about', 'All-in-one cloud business software suite.')}\n"
        f"- Refund Policy: {_pol.get('refund', {}).get('summary', '30-day money-back guarantee on all plans.')}\n"
        f"- Free Trial: {_pol.get('free_trial', {}).get('summary', '14-day free trial on paid plans with no credit card required.')}\n"
        f"- Billing: {_pol.get('billing', {}).get('summary', 'Monthly or annual billing with 20% annual discount.')}\n"
        f"- Cancellation: {_pol.get('cancellation', {}).get('summary', 'Cancel anytime in admin dashboard without penalty.')}\n"
        f"- Support: {_pol.get('support', {}).get('summary', '24/7 email and chat support.')}\n"
        f"- Security & Compliance: SOC 2 Type II certified, ISO 27001 compliant, GDPR and CCPA compliant. TLS 1.3 in transit, AES-256 at rest.\n"
        f"- Data Residency: Regional data centers available in the United States, European Union (Frankfurt), India (IN), and Australia (AU).\n"
        f"- SLA: 99.9% uptime for standard plans, 99.99% for enterprise."
    )
else:
    NIMBUS_CONTEXT = (_NIMBUS_DATA_DIR / "context.md").read_text(encoding="utf-8")
    _CONTEXT_SECTIONS = NIMBUS_CONTEXT.split("# Product Catalog")
    NIMBUS_COMPANY_INFO = _CONTEXT_SECTIONS[0].strip()

# ── Pre-recorded Audio Assets & Prompts (IVR Language Selection, Greetings & Closings) ──
_IVR_SELECT_LANG_TEXT = "मराठीसाठी १ दाबा. हिंदी के लिए २ दबाएं. For English, press 3."
_GREETING_MR_TEXT = "नमस्कार! निंबस मध्ये आपले स्वागत आहे. आज मी आपल्याला कशी मदत करू शकतो?"
_GREETING_HI_TEXT = "नमस्ते! निंबस में आपका स्वागत है। आज मैं आपकी क्या मदद कर सकता हूँ?"
_GREETING_EN_TEXT = "Hello! Welcome to Nimbus. How can I help you today?"

_THANK_YOU_MR_TEXT = "निंबसशी संपर्क साधल्याबद्दल धन्यवाद. आपला दिवस शुभ असो!"
_THANK_YOU_HI_TEXT = "निंबस में कॉल करने के लिए धन्यवाद। आपका दिन शुभ हो! अलविदा।"
_THANK_YOU_EN_TEXT = "Thank you for calling Nimbus. Have a wonderful day! Goodbye."

# Aliases for backwards compatibility
_GREETING_TEXT = _GREETING_EN_TEXT
_THANK_YOU_TEXT = _THANK_YOU_EN_TEXT

def _load_wav_8k(filename: str) -> bytes:
    p = Path(__file__).resolve().parent / "assets" / filename
    if p.exists():
        try:
            import wave
            with wave.open(str(p), "rb") as w:
                data = w.readframes(w.getnframes())
                logger.info(f"Loaded audio asset '{filename}': {len(data)} bytes (8000 Hz)")
                return data
        except Exception as e:
            logger.warning(f"Could not load audio asset '{filename}': {e}")
    return b""

_IVR_SELECT_LANG_RAW_AUDIO = _load_wav_8k("ivr_select_lang_8k.wav")
_GREETING_MR_RAW_AUDIO = _load_wav_8k("greeting_mr_8k.wav")
_GREETING_HI_RAW_AUDIO = _load_wav_8k("greeting_hi_8k.wav")
_GREETING_EN_RAW_AUDIO = _load_wav_8k("greeting_8k.wav")

_THANK_YOU_MR_RAW_AUDIO = _load_wav_8k("thank_you_mr_8k.wav")
_THANK_YOU_HI_RAW_AUDIO = _load_wav_8k("thank_you_hi_8k.wav")
_THANK_YOU_EN_RAW_AUDIO = _load_wav_8k("thank_you_8k.wav")

# Backward compatibility aliases
_GREETING_RAW_AUDIO = _GREETING_EN_RAW_AUDIO
_THANK_YOU_RAW_AUDIO = _THANK_YOU_EN_RAW_AUDIO


# ── Closing Intent Classifier (Detects 'thank you', 'that's it', 'all good', etc.) ──
_CLOSING_PRODUCT_AND_POLICY_KEYWORDS: Set[str] = {
    "crm", "sso", "vault", "leads", "recruit", "payroll", "books", "invoice",
    "expense", "people", "desk", "chat", "projects", "docs", "analytics",
    "datapipe", "endpoint", "dashboards", "boards", "knowledge", "platform",
    "sites", "campaigns", "quote", "refund", "trial", "pricing", "price",
    "cost", "sla", "security", "support", "billing", "payment", "residency"
}

_CLOSING_QUESTION_PHRASES: List[str] = [
    r"\b(what|how|why|when|where|who|which)\b",
    r"\b(can you|could you|tell me|explain|help me with)\b",
    r"\b(how much|how many|is there|are there|do you have)\b",
]

_CLOSING_PATTERNS: List[str] = [
    r"\b(that'?s\s+(?:it|all|everything))\b",
    r"\b(that\s+is\s+(?:it|all|everything))\b",
    r"\b(that\'?ll\s+be\s+all)\b",
    r"\b(nothing\s+else)\b",
    r"\b(no\s+more\s+questions)\b",
    r"\b(i\'?m\s+(?:all\s+set|good|done))\b",
    r"\b(all\s+good|all\s+set)\b",
    r"\b(thank\s+you|thanks|thx)\b",
    r"\b(bye|goodbye|have\s+a\s+good\s+(?:day|one))\b",
    # Hindi & Marathi closing phrases
    r"(धन्यवाद|शुक्रिया|आभार|थँक्यू|थैंक यू|बाय)",
    r"(बस\s+(?:इतना\s+ही|एवढंच|झाले|धन्यवाद))",
    r"(काही\s+नाही|कुछ\s+नहीं)",
    r"(अलविदा)",
    r"(अच्छा\s*धन्यवाद|ठीक\s*है\s*धन्यवाद|ओके\s*धन्यवाद|होय\s*धन्यवाद|ठीक\s*आहे\s*धन्यवाद)",
]

def is_closing_intent(query: str) -> bool:
    """Identify if user query is a signoff/closing statement like 'that's it', 'thank you', etc."""
    clean = query.strip().lower()
    if not clean:
        return False

    # 1. Any product/policy keywords -> definitely NOT closing
    words = set(re.findall(r"\b[a-z0-9\']+\b", clean))
    if words & _CLOSING_PRODUCT_AND_POLICY_KEYWORDS:
        return False

    # 2. Any explicit question phrasing -> definitely NOT closing
    for q_pat in _CLOSING_QUESTION_PHRASES:
        if re.search(q_pat, clean):
            return False

    # 3. Check for closing intent pattern
    for pat in _CLOSING_PATTERNS:
        if re.search(pat, clean):
            return True

    return False


class SemanticRAGProcessor(FrameProcessor):
    """Semantic Response Cache & RAG processor.

    1. Checks incoming user queries against SemanticResponseCache using vector embeddings & cosine similarity.
    2. On Cache HIT:
       - Skips RAG database retrieval & LLM generation completely!
       - Appends assistant message to context.messages for multi-turn conversation memory.
       - Pushes CacheHitFrame, LLMFullResponseStartFrame(), TextFrame(cached_text), and LLMFullResponseEndFrame()
         downstream to TTS & CallTelemetryCollector.
       - Drops the LLMContextFrame so the LLM is never invoked (sub-5ms response).
    3. On Cache MISS:
       - Fallback to SimpleRAG retrieval to enrich user prompt with retrieved website knowledge.
       - Forwards LLMContextFrame to LLM (Google Gemini).
       - Buffers subsequent LLM TextFrames to dynamically store and learn new responses into the cache!
    """

    def __init__(
        self,
        rag_engine: SimpleRAG,
        cache: Optional[SemanticResponseCache] = None,
        hangup_processor: Optional[InterruptionAwareHangupProcessor] = None,
    ):
        super().__init__()
        self._rag = rag_engine
        self._cache = cache or semantic_cache
        self._hangup_processor = hangup_processor
        self._language = "en"
        self._language_locked = False
        self._thank_you_text = _THANK_YOU_EN_TEXT
        self._thank_you_audio = _THANK_YOU_EN_RAW_AUDIO
        self._pending_user_query: Optional[str] = None
        self._llm_response_buffer: List[str] = []
        self._lang_selector: Optional[Any] = None
        self._partial_query_buffer: Optional[str] = None
        self._partial_query_ts: float = 0.0

    def set_lang_selector(self, lang_selector: Any):
        self._lang_selector = lang_selector

    def set_language_locked(self, locked: bool):
        self._language_locked = locked
        logger.info(f"🌐 [SemanticRAGProcessor] Language locked: {locked} (active: '{self._language}')")

    def set_language(self, language: str):
        self._language = language
        from semantic_cache import get_semantic_cache
        self._cache = get_semantic_cache(language)
        if language == "mr":
            self._thank_you_text = _THANK_YOU_MR_TEXT
            self._thank_you_audio = _THANK_YOU_MR_RAW_AUDIO or _load_wav_8k("thank_you_mr_8k.wav")
        elif language == "hi":
            self._thank_you_text = _THANK_YOU_HI_TEXT
            self._thank_you_audio = _THANK_YOU_HI_RAW_AUDIO or _load_wav_8k("thank_you_hi_8k.wav")
        else:
            self._thank_you_text = _THANK_YOU_EN_TEXT
            self._thank_you_audio = _THANK_YOU_EN_RAW_AUDIO or _load_wav_8k("thank_you_8k.wav")
        logger.info(f"🌐 [SemanticRAGProcessor] Configured language '{language}': dedicated cache & closing text")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            msgs = frame.context.messages
            user_text = ""
            user_msg = None
            for i in range(len(msgs) - 1, -1, -1):
                m = msgs[i]
                if m.get("role") == "user" and m.get("content"):
                    user_text = m["content"]
                    user_msg = m
                    break

            if user_text:
                # Prune stale RAG knowledge blocks from older user messages to minimize token usage
                for past_m in msgs:
                    if past_m is not user_msg and past_m.get("role") == "user" and past_m.get("content"):
                        if "\n\n[Retrieved Website Knowledge]:" in past_m["content"]:
                            past_m["content"] = past_m["content"].split("\n\n[Retrieved Website Knowledge]:")[0].strip()

                # Multi-turn context sliding window: keep system prompt (msgs[0]) + last 3 messages
                # Caps LLM prompt tokens across long calls, keeping Groq TTFT sub-400ms.
                if len(msgs) > 4:
                    msgs[:] = [msgs[0]] + msgs[-3:]

                # Extract clean user query
                clean_query = user_text.split("\n\n[Retrieved Website Knowledge]:")[0].strip()

                # Clean leading/trailing conversational filler sounds (EN/HI/MR)
                clean_query = re.sub(r"^(?:hmm+|uh+|um+|ah+|oh+|ok+|okay|हम्म+|ह्म्म्म+|उम्म+|अम्म+|हं)[,\s।\.]*", "", clean_query, flags=re.IGNORECASE).strip()
                clean_query = re.sub(r"^(?:hmm+|uh+|um+|ah+|oh+|ok+|okay|हम्म+|ह्म्म्म+|उम्म+|अम्म+|हं)[,\s।\.]*", "", clean_query, flags=re.IGNORECASE).strip()
                clean_query = re.sub(r"[,\s।\.]*(?:hmm+|uh+|um+|हम्म+|ह्म्म्म+|उम्म+|अम्म+)[,\s।\.]*$", "", clean_query, flags=re.IGNORECASE).strip()

                # ── Thinking / Filler-Only Guard (EN, HI, MR) ──
                # If the caller only uttered hesitation/thinking/connector words while framing their question
                # (e.g. "hmm", "हम्म", "आणि", "अच्छा", "और", "तर", "मग"), silently ignore so they get breathing space.
                _THINKING_FILLERS = {
                    # English
                    "uh", "um", "umm", "hmm", "hm", "hmmm", "ah", "oh", "er", "erm", "and", "so", "well",
                    "like", "wait", "hold on", "one second", "one minute", "let me think", "ok", "okay",
                    # Marathi
                    "अच्छा", "आणि", "ते", "आणि ते", "बघू", "थांबा", "एक मिनिट", "एक सेकंड", "म्हणजे", "म्हणजे ते",
                    "हं", "हम्म", "ह्म्म्म", "अं", "अह", "तर", "मग", "बरं", "हो", "ओके", "अरे", "बस", "हं बस",
                    # Hindi
                    "और", "अच्छा और", "अच्छा तो", "तो", "मतलब", "एक मिनट", "एक सेकंड", "रुकिए", "हाँ", "हां",
                    "हूँ", "हम्म", "ह्म्म्म", "उम्म", "अम्म", "आँ", "देखते हैं", "ठीक है", "ओके", "अरे",
                }
                _stripped_tokens = re.sub(r"[^\w\s\u0900-\u0963\u0966-\u097F]", "", clean_query.lower()).split()
                if not _stripped_tokens or " ".join(_stripped_tokens) in _THINKING_FILLERS or all(t in _THINKING_FILLERS for t in _stripped_tokens):
                    logger.info(f"🤫 [ThinkingGuard] Giving breathing space for filler/thinking utterance: '{clean_query}'")
                    if user_msg in msgs:
                        msgs.remove(user_msg)
                    return

                # Stitch any buffered half-question fragment (within 5s) onto the caller's continuation
                if self._partial_query_buffer and (time.monotonic() - self._partial_query_ts) <= 5.0:
                    clean_query = f"{self._partial_query_buffer} {clean_query}".strip()
                    if user_msg:
                        user_msg["content"] = clean_query
                    logger.info(f"🔗 [PartialQuery] Stitched buffered half-question -> '{clean_query}'")
                self._partial_query_buffer = None

                # Buffer incomplete/half-framed questions so the caller can pause and finish without interruption
                _is_conditional_start = bool(
                    re.match(
                        r"^(?:(?:अच्छा|ओके|तो|तर|well|so|ok|okay)[,\s।\.]*)?(?:अगर|यदि|जर|suppose|if\s+i\s+have|if\s+we\s+have)(?![\w\u0900-\u0963\u0966-\u097F])",
                        clean_query,
                        flags=re.IGNORECASE,
                    )
                )
                _has_question_completion = bool(
                    re.search(
                        r"\?|(?<![\w\u0900-\u0963\u0966-\u097F])(क्या|कौन|कैसे|कितना|कितने|बताइए|बताएं|काय|कोणते|कोणतं|कोणता|सांगा|सांगाल)(?![\w\u0900-\u0963\u0966-\u097F])|\b(which|what|how|should|recommend|buy|cost|price|tell)\b",
                        clean_query,
                        flags=re.IGNORECASE,
                    )
                )
                _ends_dangling = bool(
                    re.search(
                        r"(?:\b(?:and|or|with|for|if|to|of|that|about|what's|what\s+is)|(?<![\w\u0900-\u0963\u0966-\u097F])(?:की\s+टीम|के\s+लिए|बद्दल|ची|चा|चे|आणि|और|तो|तर))\s*[,\.\।]*$",
                        clean_query,
                        flags=re.IGNORECASE,
                    )
                )
                if (_is_conditional_start and not _has_question_completion) or (_ends_dangling and not _has_question_completion and len(clean_query.split()) <= 10):
                    self._partial_query_buffer = clean_query
                    self._partial_query_ts = time.monotonic()
                    logger.info(f"⏳ [PartialQuery] Buffering incomplete half-question for breathing space: '{clean_query}'")
                    if user_msg in msgs:
                        msgs.remove(user_msg)
                    return

                # Clean common phonetic mishearings for Nimbus products (EN/HI/MR)
                clean_query = re.sub(
                    r"\b(number|nimba|nimbas|nimbus|nimble|nimbal|members|member)\s+(crm|sso|vault|leads|quote|books|invoice|desk|people|recruit|payroll|chat|projects|docs|analytics|datapipe|endpoint|dashboards|boards|knowledge|platform)\b",
                    r"Nimbus \2",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(r"\b(number|nimble|nimbal)\s*crm\b", "Nimbus CRM", clean_query, flags=re.IGNORECASE)
                clean_query = re.sub(r"\bmembers?\s+stock\b", "Nimbus Docs", clean_query, flags=re.IGNORECASE)
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number|members?)\s+(?:dogs|docks|stocks?|talks)\b",
                    "Nimbus Docs",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:bolt|volt|wall|fault)\b",
                    "Nimbus Vault",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:coat|code|court|quad)\b",
                    "Nimbus Quote",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:box|looks)\b",
                    "Nimbus Books",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:disk|test)\b",
                    "Nimbus Desk",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:liquid|recreate|rekrut)\b",
                    "Nimbus Recruit",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:pupil|purple)\b",
                    "Nimbus People",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:in\s*voice|in\s*wise)\b",
                    "Nimbus Invoice",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:pay\s*roll|pearl)\b",
                    "Nimbus Payroll",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:data\s*pipe|data\s*type)\b",
                    "Nimbus DataPipe",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:nimbus|nimba|nimbas|nimble|nimbal|number)\s+(?:end\s*point|and\s*point)\b",
                    "Nimbus Endpoint",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(r"^\d+[\s,]+(?=nimbus\b)", "", clean_query, flags=re.IGNORECASE)
                clean_query = re.sub(r"\b(nimba'?s?\s*show|nimbal\s*s\s*s\s*o|nimbus\s*s\s*s\s*o|nimbus\s*eso)\b", "Nimbus SSO", clean_query, flags=re.IGNORECASE)
                # Repair Marathi & Hindi STT Devanagari phonetic mishearings for Nimbus products & policies
                clean_query = re.sub(r"सी\s*आर\s*ए\s*(?:में|म)", "सीआरएम", clean_query)
                clean_query = re.sub(
                    r"(?:निंबर्स|निम्बर्स|निंबर|निम्बल|निंबल|निम्ब|निंब|निंबा|लिंबर्स|लिंब|ॲनिबल|हे\s+बस|बस|बंस|मेंबर|सिंबल|हिम्मस|इम्बर्स)[।\.\s]+(CRM|सीआरएम|सीआरएफ|टीआरएम|चेयरेन|चेयरमैन|डॉक्स|डॉग्स|डॉग्ज|डॉग|स्टॉक्स|स्टॉक|वॉल्ट|व्हॉल्ट|बोल्ट|वोल्ट|एसएसओ|बुक्स|बॉक्स|पीपल|प्रोजेक्ट्स|इनव्हॉइस|इनवॉइस|कोट|सोशल|साइट्स|डेस्क|डिस्क|रिक्रूट|पेरोल|अनालिटिक्स|एनालिटिक्स)",
                    r"निंबस \1",
                    clean_query,
                )
                clean_query = re.sub(r"निंबस[।\.\s]+(?:चेयरेन|चेयरमैन|सीआरएफ|टीआरएम)", "निंबस सीआरएम", clean_query)
                clean_query = re.sub(r"(?<![\w\u0900-\u0963\u0966-\u097F])के\s+आगे(?![\w\u0900-\u0963\u0966-\u097F])", "क्या है", clean_query)
                clean_query = re.sub(r"(?<![\w\u0900-\u0963\u0966-\u097F])का\s+है(?![\w\u0900-\u0963\u0966-\u097F])", "काय आहे", clean_query)
                clean_query = re.sub(r"(?:रिसेंट\s*लेबल|रिसेंट|रिसेल)\s*(?:पॉलिसी|policy)", "रिफंड पॉलिसी", clean_query, flags=re.IGNORECASE)
                clean_query = re.sub(r"निंबस[।\.\s]+(?:डॉक्स|डॉग्स|डॉग्ज|डॉग|स्टॉक्स|स्टॉक)", "निंबस डॉक्स", clean_query)
                clean_query = re.sub(r"निंबस\s+(?:बोल्ट|वोल्ट)", "निंबस वॉल्ट", clean_query)
                clean_query = re.sub(r"निंबस\s+बॉक्स", "निंबस बुक्स", clean_query)
                clean_query = re.sub(r"निंबस\s+डिस्क", "निंबस डेस्क", clean_query)
                clean_query = re.sub(r"(?:एस\s*एस|एस\s*एल\s*ई)\s*पॉलिसी", "एसएलए पॉलिसी", clean_query)
                clean_query = re.sub(r"कॅन्सलेशन\s*क्वालिटी", "कॅन्सलेशन पॉलिसी", clean_query)
                # Repair STT telephony phonetic slips for policies (EN/HI/MR)
                clean_query = re.sub(
                    r"(तुमची\s*)?(ration|reformation|reservation|refinance|refine)\s*policy",
                    r"\1refund policy",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:data|date|day)\s+(?:presidency|residence|residential|registry)\b",
                    "data residency",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(
                    r"\b(?:consolation|counseling)\s+policy\b",
                    "cancellation policy",
                    clean_query,
                    flags=re.IGNORECASE,
                )
                clean_query = re.sub(r"\bfree\s+trail\b", "free trial", clean_query, flags=re.IGNORECASE)
                clean_query = re.sub(r"\bsport\s+policy\b", "support policy", clean_query, flags=re.IGNORECASE)
                clean_query = re.sub(r"\bsecure\s+policy\b", "security policy", clean_query, flags=re.IGNORECASE)
                # Repair STT telephony phonetic slips for cheapest products (keep in active call language!)
                if self._language == "mr":
                    clean_query = re.sub(
                        r"\b(first\s*पर|फर्स्ट\s*पर|सर्वोच्च\s*वस्त्र|सर्वोच्च\s*स्वस्त|सगळ्यात\s*सस्त[ेा]?|सर्वात\s*तीन\s*स्वस्त|तीन\s*सर्वात|सर्वात\s*स्वस्त|सबसे\s*तीन\s*सबसे|तीन\s*सबसे|सबसे\s*तीन|top\s*3|top\s*three|first\s*3|तीन\s*सस्त[ेा]?)\s*(तीन|3)?\s*(cheapest|स्वस्त|सस्त[ेा]?)?\s*(products?|प्रॉडक्ट्स|उत्पादने)?\b",
                        "तीन सर्वात स्वस्त प्रॉडक्ट्स कोणती आहेत",
                        clean_query,
                        flags=re.IGNORECASE,
                    )
                elif self._language == "hi":
                    clean_query = re.sub(
                        r"\b(first\s*पर|फर्स्ट\s*पर|top\s*3|top\s*three|first\s*3|सबसे\s*तीन\s*सबसे|तीन\s*सबसे|सबसे\s*तीन)\s*(तीन|3)?\s*(cheapest|सस्त[ेा]?)?\s*(products?|प्रॉडक्ट्स)?\b",
                        "तीन सबसे सस्ते प्रोडक्ट्स",
                        clean_query,
                        flags=re.IGNORECASE,
                    )
                else:
                    clean_query = re.sub(
                        r"\b(first\s*3|first\s*three|top\s*3|top\s*three|three\s*cheapest|3\s*cheapest|cheapest\s*3|cheapest\s*three)\s*(cheapest\s*)?(products?|प्रवत)?\b",
                        "three cheapest products",
                        clean_query,
                        flags=re.IGNORECASE,
                    )

                # Pre-check Turn-1 Sarvam (HI_IN) Devanagari-transliterated English phrases before is_hi/is_mr
                # (e.g. "What is Nimbus CRM?" -> "फोर्टी मेंबर्स ही आ रहा है।" which falsely contains "है")
                if not self._language_locked and self._language == "en" and re.search(r"[\u0900-\u097F]", clean_query):
                    _pre_en = re.sub(
                        r"(?<![\w\u0900-\u0963\u0966-\u097F])फोर्टी\s+मेंबर(?:स|्स)?\s*(?:ही|सी)?\s*(?:आ\s*रहा\s*है|आर\s*(?:एम|एन))?(?![\w\u0900-\u0963\u0966-\u097F])",
                        "what is Nimbus CRM",
                        clean_query,
                    )
                    if _pre_en != clean_query:
                        clean_query = _pre_en
                        if user_msg:
                            user_msg["content"] = clean_query

                # Dynamic mid-call language switching using common question words (MR/HI in Devanagari, EN in Roman)
                _MR_Q_PAT = r"(?<![\w\u0900-\u0963\u0966-\u097F])(आहे|आहेत|नाही|नाहीत|काय|कसे|कसं|कशी|सांगा|सांगू|सांग|शकता|शकतो|शकते|शख्सा|बद्दल|बदल|किंवा|आम्ही|आमच्या|मला|तुम्ही|तुम्हाला|तुमची|तुमचे|तुमचा|आपण|पाहिजे|माहिती|द्या|करा|कराल|होईल|मिळेल|का|कोणते|कोणता|कोणती|स्वस्त|किंमत)(?![\w\u0900-\u0963\u0966-\u097F])|का\?|ळ"
                _HI_Q_PAT = r"(?<![\w\u0900-\u0963\u0966-\u097F])(है|हैं|नहीं|क्या|कैसे|कैसा|कैसी|बताएं|बताओ|बताइए|बोलिए|सकते|सकता|सकती|बारे|के|या|हम|हमें|मुझे|आप|आपको|आपका|आपकी|आपके|चाहिए|होगा|होगी|जानकारी|कौन|सस्ते|कीमत|कब|कहाँ)(?![\w\u0900-\u0963\u0966-\u097F])"
                _EN_Q_PAT = r"\b(what|is|are|how|much|does|do|can|could|tell|explain|your|which|where|when|who|why|cheapest|price|cost|thank|thanks)\b|(?<![\w\u0900-\u0963\u0966-\u097F])(व्हाट|इज|आर|हाऊ|मच|डज|डू|कैन|कुड|टेल|योर|व्हिच|व्हेअर|व्हाय|कॉस्ट|प्राइस|चीपेस्ट|थ्री|बाय|थँक्यू|थैंक\s*यू|थैंक्स)(?![\w\u0900-\u0963\u0966-\u097F])"

                is_mr = bool(re.search(_MR_Q_PAT, clean_query.lower()))
                is_hi = bool(re.search(_HI_Q_PAT, clean_query.lower()))
                is_en = bool(re.search(_EN_Q_PAT, clean_query.lower())) and not is_mr and not is_hi

                if self._language_locked and self._language in ("mr", "hi"):
                    # Caller explicitly selected Marathi or Hindi via IVR.
                    # Maintain strict language adherence. Do not allow STT noise or stray words to switch away.
                    pass
                else:
                    if is_mr and self._language != "mr":
                        logger.info("🌐 [SemanticRAGProcessor] Caller spoke Marathi! Dynamically switching language to Marathi (mr).")
                        self.set_language("mr")
                        self._language_locked = True
                        if self._lang_selector:
                            self._lang_selector.switch_language_prompt("mr")
                    elif is_hi and not is_mr and self._language != "hi" and self._language != "mr":
                        logger.info("🌐 [SemanticRAGProcessor] Caller spoke Hindi! Dynamically switching language to Hindi (hi).")
                        self.set_language("hi")
                        self._language_locked = True
                        if self._lang_selector:
                            self._lang_selector.switch_language_prompt("hi")
                    elif (is_en or (not is_mr and not is_hi)) and self._language == "en":
                        # If Turn-1 Sarvam (HI_IN) transliterated an English query into Devanagari, convert to Roman English
                        if re.search(r"[\u0900-\u097F]", clean_query):
                            _dev_en_map = [
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])व्हाट(?![\w\u0900-\u0963\u0966-\u097F])", "what"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])इज(?![\w\u0900-\u0963\u0966-\u097F])", "is"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])आर(?![\w\u0900-\u0963\u0966-\u097F])", "are"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])योर(?![\w\u0900-\u0963\u0966-\u097F])", "your"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])द(?![\w\u0900-\u0963\u0966-\u097F])", "the"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])हाऊ(?![\w\u0900-\u0963\u0966-\u097F])", "how"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])मच(?![\w\u0900-\u0963\u0966-\u097F])", "much"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])डज(?![\w\u0900-\u0963\u0966-\u097F])", "does"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])डू(?![\w\u0900-\u0963\u0966-\u097F])", "do"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])कैन(?![\w\u0900-\u0963\u0966-\u097F])", "can"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])कुड(?![\w\u0900-\u0963\u0966-\u097F])", "could"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])टेल(?![\w\u0900-\u0963\u0966-\u097F])", "tell"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])मी(?![\w\u0900-\u0963\u0966-\u097F])", "me"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])अबाउट(?![\w\u0900-\u0963\u0966-\u097F])", "about"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])व्हिच(?![\w\u0900-\u0963\u0966-\u097F])", "which"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])कॉस्ट(?![\w\u0900-\u0963\u0966-\u097F])", "cost"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])प्राइस(?![\w\u0900-\u0963\u0966-\u097F])", "price"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])चीपेस्ट(?![\w\u0900-\u0963\u0966-\u097F])", "cheapest"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])थ्री(?![\w\u0900-\u0963\u0966-\u097F])", "three"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])प्रॉडक्ट्स(?![\w\u0900-\u0963\u0966-\u097F])", "products"),
                                (r"(?<![\w\u0900-\u0963\u0966-\u097F])प्रॉडक्ट(?![\w\u0900-\u0963\u0966-\u097F])", "product"),
                                (r"(?<![\w\u0900-\u097F])फोर्टी\s+मेंबर(?:स|्स)?(?![\w\u0900-\u097F])", "what is Nimbus"),
                                (r"(?<![\w\u0900-\u097F])(?:निंबस|निम्बस|नीबस|निंबर्स|निम्बल|नंबर|मेंबर)(?![\w\u0900-\u097F])", "Nimbus"),
                                (r"(?<![\w\u0900-\u097F])सी\s*आर\s*(?:एम|एन)(?![\w\u0900-\u097F])", "CRM"),
                                (r"(?<![\w\u0900-\u097F])(?:डॉक्स|डॉग्स|डॉग्ज)(?![\w\u0900-\u097F])", "Docs"),
                                (r"(?<![\w\u0900-\u097F])कोट(?![\w\u0900-\u097F])", "Quote"),
                                (r"(?<![\w\u0900-\u097F])पीपल(?![\w\u0900-\u097F])", "People"),
                                (r"(?<![\w\u0900-\u097F])(?:इन्व्हॉइस|इनवॉइस)(?![\w\u0900-\u097F])", "Invoice"),
                                (r"(?<![\w\u0900-\u097F])(?:वॉल्ट|व्हॉल्ट)(?![\w\u0900-\u097F])", "Vault"),
                                (r"(?<![\w\u0900-\u097F])एस\s*एस\s*ओ(?![\w\u0900-\u097F])", "SSO"),
                                (r"(?<![\w\u0900-\u097F])पॉलिसी(?![\w\u0900-\u097F])", "policy"),
                                (r"(?<![\w\u0900-\u097F])रिफंड(?![\w\u0900-\u097F])", "refund"),
                                (r"(?<![\w\u0900-\u097F])(?:कॅन्सलेशन|कैंसलेशन)(?![\w\u0900-\u097F])", "cancellation"),
                                (r"(?<![\w\u0900-\u097F])डेटा(?![\w\u0900-\u097F])", "data"),
                                (r"(?<![\w\u0900-\u097F])(?:रेझिडेंसी|रेज़िडेंसी)(?![\w\u0900-\u097F])", "residency"),
                                (r"(?<![\w\u0900-\u097F])फ्री(?![\w\u0900-\u097F])", "free"),
                                (r"(?<![\w\u0900-\u097F])ट्रायल(?![\w\u0900-\u097F])", "trial"),
                                (r"(?<![\w\u0900-\u097F])सपोर्ट(?![\w\u0900-\u097F])", "support"),
                                (r"(?<![\w\u0900-\u097F])बिलिंग(?![\w\u0900-\u097F])", "billing"),
                                (r"(?<![\w\u0900-\u097F])(?:थँक्यू|थैंक\s*यू|थैंक्स)(?![\w\u0900-\u097F])", "thank you"),
                            ]
                            for _pat, _rep in _dev_en_map:
                                clean_query = re.sub(_pat, _rep, clean_query)
                            if user_msg:
                                user_msg["content"] = clean_query
                        # Caller spoke English on Turn 1: switch STT from Sarvam to Deepgram for Turn 2+
                        if self._lang_selector and getattr(self._lang_selector, "_stt_router", None):
                            stt_r = self._lang_selector._stt_router
                            if getattr(stt_r, "_active_name", None) == "sarvam":
                                asyncio.create_task(stt_r.switch_to("en"))

                # ── 0. Check Pre-recorded Closing / Thank You Intent ──
                if is_closing_intent(clean_query):
                    if self._hangup_processor and self._hangup_processor.is_signing_off:
                        logger.info(
                            f"⚡ [ClosingIntent] Signoff already in progress. Ignoring duplicate closing query: '{clean_query}'"
                        )
                        return

                    logger.info(
                        f"⚡ [ClosingIntent] Detected closing query: '{clean_query}'. "
                        f"Playing pre-recorded thank you audio ({self._language}) & arming hangup!"
                    )
                    # Update context messages for conversation history continuity
                    msgs.append({"role": "assistant", "content": self._thank_you_text})

                    # Calculate hangup delay based on audio duration + 0.8s buffer
                    hangup_delay = 6.0
                    if self._thank_you_audio:
                        duration = len(self._thank_you_audio) / 16000.0  # 8000Hz, 16-bit mono = 16000 B/s
                        hangup_delay = round(duration + 0.8, 1)

                    # Trigger interruption-aware hangup timer
                    if self._hangup_processor:
                        self._hangup_processor.trigger_hangup(delay=hangup_delay)

                    # Push telemetry frame
                    await self.push_frame(
                        CacheHitFrame(
                            query=clean_query,
                            response=self._thank_you_text,
                            similarity=1.0,
                            canonical_query=self._thank_you_text,
                            category="closing",
                        ),
                        direction,
                    )

                    if self._thank_you_audio:
                        # Direct raw audio playback: 0ms LLM, 0ms TTS latency!
                        await self.push_frame(TTSStartedFrame(), direction)
                        await self.push_frame(
                            TTSAudioRawFrame(
                                audio=self._thank_you_audio,
                                sample_rate=8000,
                                num_channels=1,
                            ),
                            direction,
                        )
                        await self.push_frame(TTSStoppedFrame(), direction)
                    else:
                        # Fallback if audio file missing
                        await self.push_frame(LLMFullResponseStartFrame(), direction)
                        await self.push_frame(TextFrame(text=self._thank_you_text), direction)
                        await self.push_frame(LLMFullResponseEndFrame(), direction)

                    # Completely drop LLMContextFrame so the LLM is skipped!
                    return
                else:
                    # Non-closing query: if signoff was armed, cancel it immediately!
                    if self._hangup_processor and self._hangup_processor.is_signing_off:
                        logger.info(
                            f"🎙️ [SemanticRAGProcessor] Caller spoke a non-closing query ('{clean_query}') during signoff! Resuming call."
                        )
                        self._hangup_processor.cancel_hangup()

                # ── 1. Check Semantic Cache ──
                cached = self._cache.get(clean_query)
                if cached:
                    cached_text, sim, canonical_query = cached
                    logger.info(
                        f"⚡ [SemanticCache] CACHE HIT (sim={sim:.2f}): '{clean_query}' -> '{canonical_query}' (Skipping RAG & LLM)"
                    )

                    # Update context messages for conversation history continuity
                    msgs.append({"role": "assistant", "content": cached_text})

                    # Emit CacheHitFrame for telemetry and LLM frames to trigger TTS directly
                    await self.push_frame(
                        CacheHitFrame(
                            query=clean_query,
                            response=cached_text,
                            similarity=sim,
                            canonical_query=canonical_query,
                            category=getattr(cached, "category", "policy"),
                        ),
                        direction,
                    )
                    await self.push_frame(LLMFullResponseStartFrame(), direction)
                    await self.push_frame(TextFrame(text=cached_text), direction)
                    await self.push_frame(LLMFullResponseEndFrame(), direction)

                    # Completely drop LLMContextFrame so the LLM is skipped!
                    return

                # ── 2. Cache MISS -> Fallback to SimpleRAG ──
                self._pending_user_query = clean_query
                self._llm_response_buffer = []

                if user_msg and "[Retrieved Website Knowledge]:" not in user_text:
                    context_block = self._rag.format_context_for_prompt(clean_query, top_k=2)
                    if context_block:
                        logger.info(f"📚 [SimpleRAG] Injected knowledge for query: '{clean_query}'")
                        if self._language == "hi":
                            lang_inst = "You MUST answer strictly in fluent, natural Hindi (हिंदी). Do NOT respond in English even if the user query was transcribed in English."
                        elif self._language == "mr":
                            lang_inst = "You MUST answer strictly in fluent, natural Marathi (मराठी). Do NOT respond in English even if the user query was transcribed in English."
                        else:
                            lang_inst = "You MUST answer strictly in clear, natural English. Do NOT respond in Hindi or Marathi even if the user query was transliterated into Devanagari."

                        user_msg["content"] = (
                            f"{clean_query}\n\n"
                            f"{context_block}\n\n"
                            f"Instructions: {lang_inst} Answer ONLY what was specifically asked in 1-2 short sentences using the retrieved knowledge above. Do not add extra unrequested information."
                        )
                    else:
                        # Neither Semantic Cache nor SimpleRAG matched.
                        # Allow through only if it's a greeting or a direct reply to a bot clarifying question.
                        _last_assistant = next(
                            (m.get("content", "").strip() for m in reversed(msgs[:-1]) if m.get("role") == "assistant"),
                            "",
                        )
                        _is_greeting = bool(
                            re.match(
                                r"^(hi|hello|hey|good\s+(morning|afternoon|evening)|namaste|namaskar|नमस्ते|नमस्कार)[\s\.,!?]*$",
                                clean_query,
                                flags=re.IGNORECASE,
                            )
                        )
                        if not _last_assistant.endswith("?") and not _is_greeting:
                            logger.info(
                                f"🚫 [MishearingGuard] No cache or RAG match for '{clean_query}'. Skipping LLM (0 tokens) and asking caller to repeat."
                            )
                            self._pending_user_query = None
                            if user_msg in msgs:
                                msgs.remove(user_msg)
                            if self._language == "mr":
                                repeat_msg = "माफ करा, मला नीट ऐकू आले नाही. कृपया पुन्हा सांगाल का?"
                            elif self._language == "hi":
                                repeat_msg = "माफ़ कीजिए, मुझे ठीक से सुनाई नहीं दिया। क्या आप इसे दोबारा बता सकते हैं?"
                            else:
                                repeat_msg = "I'm sorry, I didn't catch that clearly. Could you please repeat your question?"

                            await self.push_frame(LLMFullResponseStartFrame(), direction)
                            await self.push_frame(TextFrame(text=repeat_msg), direction)
                            await self.push_frame(LLMFullResponseEndFrame(), direction)
                            return

            await self.push_frame(frame, direction)
            return

        # ── 3. Dynamic Learning: Buffer LLM response frames on Cache Miss ──
        if isinstance(frame, (TextFrame, LLMTextFrame)) and not isinstance(
            frame, (TranscriptionFrame, InterimTranscriptionFrame)
        ):
            if self._pending_user_query:
                self._llm_response_buffer.append(getattr(frame, "text", ""))
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            if self._pending_user_query and self._llm_response_buffer:
                full_resp = "".join(self._llm_response_buffer).strip()
                # Dynamically cache conversational responses (ignore error or goodbye messages)
                if (
                    len(full_resp) >= 15
                    and not full_resp.startswith("{")
                    and "error" not in full_resp.lower()
                    and "goodbye" not in full_resp.lower()
                ):
                    self._cache.set(self._pending_user_query, full_resp, category="dynamic")
                self._pending_user_query = None
                self._llm_response_buffer = []

            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)


# Backward-compatible alias
SimpleRAGProcessor = SemanticRAGProcessor


class NearMicNoiseGateProcessor(FrameProcessor):
    """RMS noise gate that keeps only near-microphone speech and silences distant background noise.

    When input audio RMS stays below `rms_threshold` past `hangover_secs`, audio bytes are zeroed
    before reaching STT and VAD so background chatter cannot trigger false transcriptions or barge-in.
    """

    def __init__(self, rms_threshold: float = 0.022, hangover_secs: float = 0.35):
        super().__init__()
        self._rms_threshold = rms_threshold
        self._hangover_secs = hangover_secs
        self._gate_open_until = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame) and frame.audio:
            samples = np.frombuffer(frame.audio, dtype=np.int16)
            if samples.size > 0:
                rms = float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2)))
                now = time.monotonic()
                if rms >= self._rms_threshold:
                    self._gate_open_until = now + self._hangover_secs
                elif now > self._gate_open_until:
                    frame.audio = b"\x00" * len(frame.audio)

        await self.push_frame(frame, direction)


# ── In-Band DTMF Audio Tone Detector (Goertzel Algorithm) ──
# Detects dual-tone multifrequency (DTMF) button presses (1, 2, 3) directly from telephony PCM audio,
# bypassing carrier WebSockets that do not forward RFC 2833 / SIP JSON events.
_DTMF_ROW_FREQS = (697, 770, 852, 941)
_DTMF_COL_FREQS = (1209, 1336, 1477)
_DTMF_FREQ_MAP = {
    (697, 1209): "1", (697, 1336): "2", (697, 1477): "3",
    (770, 1209): "4", (770, 1336): "5", (770, 1477): "6",
    (852, 1209): "7", (852, 1336): "8", (852, 1477): "9",
    (941, 1209): "*", (941, 1336): "0", (941, 1477): "#",
}

def _goertzel_calc(samples: tuple[int, ...] | list[int], sample_rate: int, target_freq: int) -> float:
    n = len(samples)
    k = int(0.5 + (n * target_freq) / sample_rate)
    omega = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(omega)
    q0 = q1 = q2 = 0.0
    for x in samples:
        q0 = coeff * q1 - q2 + x
        q2 = q1
        q1 = q0
    return q1 * q1 + q2 * q2 - q1 * q2 * coeff


class InBandDTMFDetector:
    """Ultra-low latency in-band DTMF detector using Goertzel filters on raw telephony PCM."""

    def __init__(self, sample_rate: int = 8000, threshold: float = 400.0):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.buffer = bytearray()
        self.last_digit: Optional[str] = None
        self.consecutive_count = 0

    def process(self, pcm_bytes: bytes) -> Optional[str]:
        self.buffer.extend(pcm_bytes)
        # 40ms window (320 samples at 8000Hz = 640 bytes)
        req_bytes = int(0.04 * self.sample_rate) * 2
        if len(self.buffer) < req_bytes:
            return None

        chunk = self.buffer[:req_bytes]
        self.buffer = self.buffer[req_bytes // 2:]  # 50% overlap

        samples = struct.unpack(f"<{len(chunk)//2}h", chunk)
        rms = math.sqrt(sum(x * x for x in samples) / len(samples))
        if rms < self.threshold:
            self.last_digit = None
            self.consecutive_count = 0
            return None

        row_powers = {f: _goertzel_calc(samples, self.sample_rate, f) for f in _DTMF_ROW_FREQS}
        col_powers = {f: _goertzel_calc(samples, self.sample_rate, f) for f in _DTMF_COL_FREQS}

        best_row = max(row_powers, key=row_powers.get)
        best_col = max(col_powers, key=col_powers.get)

        row_total = sum(row_powers.values())
        col_total = sum(col_powers.values())
        r_pow = row_powers[best_row]
        c_pow = col_powers[best_col]

        # Strict dominance (>65% in row & col bins) + twist balance (0.2 <= ratio <= 5.0) prevents voice false-triggers
        twist_ok = c_pow > 0 and (0.2 <= (r_pow / c_pow) <= 5.0)
        if (r_pow / (row_total + 1e-6) > 0.65) and (c_pow / (col_total + 1e-6) > 0.65) and twist_ok:
            digit = _DTMF_FREQ_MAP.get((best_row, best_col))
            if digit == self.last_digit:
                self.consecutive_count += 1
                if self.consecutive_count == 3:  # Confirmed across 3 consecutive overlapping windows (~80ms)
                    return digit
            else:
                self.last_digit = digit
                self.consecutive_count = 1
        else:
            self.last_digit = None
            self.consecutive_count = 0
        return None


class LanguageSelectionProcessor(FrameProcessor):
    """IVR Language Selection Processor.

    Listens for DTMF keypad input (1=Marathi, 2=Hindi, 3=English) or spoken language selection.
    Once selected:
    1. Sets active language ('mr', 'hi', 'en').
    2. Configures SemanticRAGProcessor with the corresponding language cache & signoff audio.
    3. Locks LLM system instructions to the selected language.
    4. Sets default TTS language ('mr-IN', 'hi-IN', 'en-IN').
    5. Plays the initial welcome greeting in the chosen language.
    """

    def __init__(
        self,
        context: LLMContext,
        rag_processor: SemanticRAGProcessor,
        base_system_prompt: str,
        tts_service: Optional[Any] = None,
        stt_router: Optional[Any] = None,
    ):
        super().__init__()
        self._context = context
        self._rag_processor = rag_processor
        self._base_system_prompt = base_system_prompt
        self._tts = tts_service
        self._stt_router = stt_router
        self._task: Optional[PipelineTask] = None
        self._transport_output: Optional[FrameProcessor] = None
        self._fallback_task: Optional[asyncio.Task] = None
        self._dtmf_detector = InBandDTMFDetector(sample_rate=8000)
        self.language_selected = False
        self.active_language = "en"

    def set_task(self, task: PipelineTask):
        self._task = task

    def set_transport_output(self, transport_output: FrameProcessor):
        self._transport_output = transport_output

    def _get_language_instructions(self, lang: str) -> str:
        if lang == "mr":
            return (
                "\n\n[MANDATORY CALL LANGUAGE: MARATHI (मराठी)]\n"
                "Speak strictly in fluent, natural Marathi using ONLY Devanagari script (e.g. 'निंबस', 'सीआरएम'). "
                "Use native Marathi words ('सूट', 'मासिक', 'वार्षिक', 'वैशिष्ट्ये', 'मदत', 'योजना', 'विनामूल्य चाचणी') instead of English loanwords.\n"
                "- NUMBERS & PRICING: Write all prices and numbers in Marathi words (e.g. 'पंधरा डॉलर', 'वीस टक्के', 'चौदा दिवस', never '$15' or '20%').\n"
                "- MID-CALL FLOW: Never repeat the welcome greeting. If speech is unclear, politely ask to repeat ('माफ करा, आपण पुन्हा सांगू शकाल का?'). Do not switch languages unless asked.\n"
            )
        elif lang == "hi":
            return (
                "\n\n[MANDATORY CALL LANGUAGE: HINDI (हिंदी)]\n"
                "Speak strictly in fluent, natural Hindi in Devanagari script (use English only for brand names like 'Nimbus CRM'). "
                "Use native Hindi words ('छूट', 'मासिक', 'वार्षिक', 'सुविधाएँ', 'सहायता', 'योजना', 'मुफ़्त ट्रायल') instead of English loanwords.\n"
                "- NUMBERS & PRICING: Write all prices and numbers in Hindi words (e.g. 'पंद्रह डॉलर', 'बीस प्रतिशत', 'चौदह दिन', never '$15' or '20%').\n"
                "- MID-CALL FLOW: Never repeat the welcome greeting. If speech is unclear, politely ask to repeat ('माफ़ कीजिए, क्या आप इसे दोबारा दोहरा सकते हैं?'). Do not switch languages unless asked.\n"
            )
        else:
            return (
                "\n\n[ACTIVE LANGUAGE: ENGLISH]\n"
                "The default conversation language is English. Conduct the conversation in clear, professional English. "
                "However, if the caller speaks in Marathi or Hindi, you MUST seamlessly switch and answer in that language.\n"
                "- MID-CALL FLOW: NEVER repeat the initial greeting ('Hello! Welcome to Nimbus...') midway through an ongoing call. If user input is unclear, politely ask for clarification.\n"
            )

    def switch_language_prompt(self, lang: str):
        if lang == self.active_language:
            return
        self.active_language = lang
        logger.info(f"🌐 [IVR] Switching active language mid-call to '{lang}'")

        if self._tts and hasattr(self._tts, "_settings"):
            lang_codes = {"mr": "mr-IN", "hi": "hi-IN", "en": "en-IN"}
            self._tts._settings.language = lang_codes.get(lang, "en-IN")
            self._tts._active_lang = lang
            if lang == "mr":
                self._tts._settings.voice = os.getenv("SARVAM_VOICE_MR", "rupali")
                self._tts._settings.pace = float(os.getenv("SARVAM_PACE_MR", "0.98"))
            elif lang == "hi":
                self._tts._settings.voice = os.getenv("SARVAM_VOICE_HI", "rupali")
                self._tts._settings.pace = float(os.getenv("SARVAM_PACE_HI", "1.00"))
            else:
                self._tts._settings.voice = os.getenv("SARVAM_VOICE_EN", "rupali")
                self._tts._settings.pace = float(os.getenv("SARVAM_PACE_EN", "1.00"))

        lang_inst = self._get_language_instructions(lang)
        if self._context.messages and self._context.messages[0].get("role") == "system":
            self._context.messages[0]["content"] = self._base_system_prompt + lang_inst

        if self._stt_router:
            asyncio.create_task(self._stt_router.switch_to(lang))

    def start_fallback_timer(self, timeout: float = 5.0):
        if self._fallback_task and not self._fallback_task.done():
            self._fallback_task.cancel()

        async def _fallback():
            try:
                await asyncio.sleep(timeout)
                if not self.language_selected:
                    logger.info(f"⏱️ [IVR] Silence timeout ({timeout}s). Defaulting to English welcome greeting.")
                    await self.select_language("en", play_welcome=True)
            except asyncio.CancelledError:
                pass

        self._fallback_task = asyncio.create_task(_fallback())

    async def select_language(self, lang: str, play_welcome: bool = True):
        if self.language_selected:
            return
        if self._fallback_task and not self._fallback_task.done():
            self._fallback_task.cancel()
        self.language_selected = True
        self.active_language = lang
        logger.info(f"🌐 [IVR] Language selected: '{lang}' (play_welcome={play_welcome})")

        # 1. Update RAG processor & dedicated semantic cache
        self._rag_processor.set_language(lang)
        self._rag_processor.set_language_locked(lang in ("mr", "hi"))

        # 1b. Switch STT engine only if language was explicitly forced (keep auto-detect Sarvam on Turn 1 otherwise)
        if self._stt_router and (not play_welcome or lang != "en" or os.getenv("ENABLE_IVR_LANG_PROMPT", "false").lower() == "true"):
            await self._stt_router.switch_to(lang)

        # 2. Update TTS service default language
        if self._tts and hasattr(self._tts, "_settings"):
            lang_codes = {"mr": "mr-IN", "hi": "hi-IN", "en": "en-IN"}
            self._tts._settings.language = lang_codes.get(lang, "en-IN")
            self._tts._active_lang = lang
            if lang == "mr":
                self._tts._settings.voice = os.getenv("SARVAM_VOICE_MR", "rupali")
                self._tts._settings.pace = float(os.getenv("SARVAM_PACE_MR", "0.98"))
            elif lang == "hi":
                self._tts._settings.voice = os.getenv("SARVAM_VOICE_HI", "rupali")
                self._tts._settings.pace = float(os.getenv("SARVAM_PACE_HI", "1.00"))
            else:
                self._tts._settings.voice = os.getenv("SARVAM_VOICE_EN", "rupali")
                self._tts._settings.pace = float(os.getenv("SARVAM_PACE_EN", "1.00"))

        # 3. Update LLM system prompt instructions
        lang_inst = self._get_language_instructions(lang)
        if lang == "mr":
            welcome_text = _GREETING_MR_TEXT
            welcome_audio = _GREETING_MR_RAW_AUDIO or _load_wav_8k("greeting_mr_8k.wav")
        elif lang == "hi":
            welcome_text = _GREETING_HI_TEXT
            welcome_audio = _GREETING_HI_RAW_AUDIO or _load_wav_8k("greeting_hi_8k.wav")
        else:
            welcome_text = _GREETING_EN_TEXT
            welcome_audio = _GREETING_EN_RAW_AUDIO or _load_wav_8k("greeting_8k.wav")

        if self._context.messages and self._context.messages[0].get("role") == "system":
            self._context.messages[0]["content"] = self._base_system_prompt + lang_inst

        # 4. Play Initial Greeting (if prompted by language selection)
        if play_welcome:
            self._context.messages.append({"role": "assistant", "content": welcome_text})
            if welcome_audio and self._task:
                logger.info(f"📞 Playing pre-recorded initial greeting audio via task queue for '{lang}' ({len(welcome_audio)} bytes, 8000Hz)...")
                await self._task.queue_frame(TTSStartedFrame())
                await self._task.queue_frame(
                    TTSAudioRawFrame(audio=welcome_audio, sample_rate=8000, num_channels=1)
                )
                await self._task.queue_frame(TTSStoppedFrame())
            elif self._task:
                logger.info(f"📞 Playing initial greeting via TTS fallback for '{lang}': '{welcome_text}'")
                await self._task.queue_frame(TTSSpeakFrame(welcome_text))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        # 1. If language is already selected, pass everything through downstream
        if self.language_selected:
            # Ignore subsequent DTMF frames so they don't pollute the conversation
            if isinstance(frame, InputDTMFFrame):
                return
            await self.push_frame(frame, direction)
            return

        # 1b. Check in-band DTMF audio tones directly from caller's phone dialpad
        if isinstance(frame, (InputAudioRawFrame, AudioRawFrame)):
            if not isinstance(frame, (TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame)):
                digit = self._dtmf_detector.process(frame.audio)
                if digit:
                    logger.info(f"📞 [IVR] Confirmed in-band DTMF audio tone from phone dialpad: '{digit}'")
                    if digit == "1":
                        await self.select_language("mr", play_welcome=True)
                        return
                    elif digit == "2":
                        await self.select_language("hi", play_welcome=True)
                        return
                    elif digit == "3":
                        await self.select_language("en", play_welcome=True)
                        return

        # 2. Handle DTMF Keypad Input (1=Marathi, 2=Hindi, 3=English)
        if isinstance(frame, InputDTMFFrame):
            btn = str(getattr(frame, "button", ""))
            logger.info(f"📞 [IVR] Received DTMF keypad entry: '{btn}'")
            if btn in ("1", "KeypadEntry.ONE"):
                await self.select_language("mr", play_welcome=True)
                return
            elif btn in ("2", "KeypadEntry.TWO"):
                await self.select_language("hi", play_welcome=True)
                return
            elif btn in ("3", "KeypadEntry.THREE"):
                await self.select_language("en", play_welcome=True)
                return
            else:
                logger.debug(f"[IVR] Ignoring non-language DTMF button: '{btn}'")
                return

        # 3. Handle Spoken Selection via TranscriptionFrame
        if isinstance(frame, TranscriptionFrame):
            text = (frame.text or "").strip().lower()
            logger.info(f"📞 [IVR] Received spoken transcription during language selection: '{text}'")

            # Check explicit selection keywords
            if re.search(r"\b(1|एक|मराठी|marathi|one)\b", text, re.IGNORECASE):
                await self.select_language("mr", play_welcome=True)
                return
            elif re.search(r"\b(2|दो|हिंदी|हिन्दी|hindi|two)\b", text, re.IGNORECASE):
                await self.select_language("hi", play_welcome=True)
                return
            elif re.search(r"\b(3|तीन|english|three|इंग्लिश|अंग्रेजी|इंग्रजी)\b", text, re.IGNORECASE):
                await self.select_language("en", play_welcome=True)
                return

            # Check if caller asked a direct question without selecting 1/2/3
            is_marathi = bool(re.search(r"\b(आहे|आहेत|नाही|काय|कसे|कसं|सांगा|बद्दल|बदल|किंवा|आम्ही|आमच्या|मला|तुम्ही|पाहिजे|माहिती)\b|ळ", text))
            is_hindi = bool(re.search(r"\b(है|हैं|नहीं|क्या|कैसे|बताएं|बारे|या|हम|हमें|मुझे|आप|चाहिए|होगा|जानकारी)\b", text))

            if is_marathi and not is_hindi:
                await self.select_language("mr", play_welcome=False)
                await self.push_frame(frame, direction)
                return
            elif is_hindi and not is_marathi:
                await self.select_language("hi", play_welcome=False)
                await self.push_frame(frame, direction)
                return
            elif any(w in text for w in ("nimbus", "crm", "cost", "price", "pricing", "refund", "trial", "plan")):
                lang = "mr" if is_marathi else ("hi" if is_hindi else "en")
                await self.select_language(lang, play_welcome=False)
                await self.push_frame(frame, direction)
                return
            else:
                # If short noise (< 3 words), wait for actual input
                if len(text.split()) < 3:
                    return
                # Default to English
                await self.select_language("en", play_welcome=False)
                await self.push_frame(frame, direction)
                return

        # Pass through all other frames (Audio, Metrics, etc.)
        await self.push_frame(frame, direction)


from pipecat.audio.utils import create_file_resampler


class FixedVobizFrameSerializer(VobizFrameSerializer):
    """Ensures sample_rate fields are always valid (> 0), ignores CancelFrame,
    and uses a batch/file resampler to prevent chunk tail buffering glitches.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Fix 1: Ensure valid sample rates immediately
        self._vobiz_sample_rate = self._params.vobiz_sample_rate or 8000
        self._sample_rate = self._params.sample_rate or self._vobiz_sample_rate

        # Fix 2: Stream resamplers buffer ~100ms group-delay tail across turns,
        # which causes audio stutter/glitch at the start of subsequent turns.
        # create_file_resampler() resamples whole frames cleanly with 0 leftover buffer.
        self._output_resampler = create_file_resampler()

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, CancelFrame):
            return None
        return await super().serialize(frame)


_CONTINUATION_PATTERNS: List[str] = [
    r"\b(wait|hold\s*on|one\s*more|stop|listen|hang\s*on|excuse\s*me|actually|question|ek\s*minute|ek\s*min)\b",
    r"(थांबा|थांब|ऐका|एक\s*मिनिट|अजून\s*एक|प्रश्न|सांगा|थांबा\s*ना|विचारू)",
    r"(रुको|रुकिए|सुनिए|सुनो|एक\s*मिनट|एक\s*सवाल|ठहरो|रुकना|बताइए)",
]


class InterruptionAwareHangupProcessor(FrameProcessor):
    """Monitors speech interruptions during the final goodbye signoff.

    When the agent bids farewell, this processor arms a delayed hangup timer.
    Polite closing confirmations ('धन्यवाद', 'thanks', 'bye') or VAD triggers during
    signoff audio playback are ignored so the farewell audio is not cut off mid-sentence.
    Only explicit continuation queries ('wait', 'one more question', 'थांबा', 'रुको')
    cancel the hangup timer and resume the conversation.
    """

    def __init__(self, hangup_delay: float = 6.0):
        super().__init__()
        self._hangup_delay = hangup_delay
        self._pending_hangup_task: asyncio.Task | None = None
        self._task: PipelineTask | None = None
        self._is_signing_off: bool = False

    def set_task(self, task: PipelineTask):
        self._task = task

    @property
    def is_signing_off(self) -> bool:
        return self._is_signing_off and self._pending_hangup_task is not None and not self._pending_hangup_task.done()

    def cancel_hangup(self):
        """Explicitly cancel the pending hangup when caller wants to continue."""
        if self._pending_hangup_task and not self._pending_hangup_task.done():
            logger.info("🎙️ [Hangup] Explicitly cancelling hangup task — caller resuming conversation.")
            self._pending_hangup_task.cancel()
        self._pending_hangup_task = None
        self._is_signing_off = False

    def trigger_hangup(self, delay: Optional[float] = None):
        """Schedule call termination after signoff speech finishes."""
        if delay is not None:
            self._hangup_delay = delay
        if self._pending_hangup_task and not self._pending_hangup_task.done():
            self._pending_hangup_task.cancel()

        self._is_signing_off = True

        async def _delayed_hangup():
            try:
                logger.info(
                    f"📞 [Hangup] Signoff started. Call will end in {self._hangup_delay}s unless caller asks to continue."
                )
                await asyncio.sleep(self._hangup_delay)
                logger.info("📞 [Hangup] Signoff finished cleanly. Ending call now.")
                self._is_signing_off = False
                if self._task:
                    await self._task.queue_frame(EndFrame())
            except asyncio.CancelledError:
                logger.info("🎙️ [Hangup] CANCELLED: Caller interrupted with continuation request! Resuming conversation.")
                self._is_signing_off = False

        self._pending_hangup_task = asyncio.create_task(_delayed_hangup())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if self.is_signing_off:
            # During signoff, shield audio output from raw VAD/interruption frames so the farewell audio completes
            if isinstance(frame, (InterruptionFrame, CancelFrame)):
                logger.info(
                    f"🎙️ [Hangup] Suppressing {type(frame).__name__} during signoff to protect farewell audio playback."
                )
                return

            if isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
                logger.debug(
                    f"🎙️ [Hangup] Detected {type(frame).__name__} during signoff — awaiting transcript to verify intent."
                )
                await self.push_frame(frame, direction)
                return

            if isinstance(frame, TranscriptionFrame):
                user_text = frame.text.strip().lower()
                logger.info(f"🎙️ [Hangup] Caller spoke during signoff: '{frame.text}'")

                is_continuation = any(re.search(pat, user_text, re.IGNORECASE) for pat in _CONTINUATION_PATTERNS)
                if is_continuation:
                    logger.info(
                        f"🎙️ [Hangup] Detected CONTINUATION intent ('{frame.text}') during signoff! Cancelling hangup & resuming call."
                    )
                    self.cancel_hangup()
                    # Forward InterruptionFrame now to flush signoff audio and allow agent to respond to user's question
                    await self.push_frame(InterruptionFrame(), direction)
                else:
                    logger.info(
                        f"🎙️ [Hangup] Caller remark '{frame.text}' is polite closing or crosstalk — ignoring interruption, hangup will proceed."
                    )
                await self.push_frame(frame, direction)
                return

        await self.push_frame(frame, direction)


class EarlyWordAggregator(SimpleTextAggregator):
    """Custom aggregator that emits the first N words of an LLM turn immediately
    to achieve ultra-low Time-To-First-Audio (TTFA) latency, and then aggregates
    the remaining text by full sentences and natural clause boundaries for fluid voice cadence.
    Works seamlessly across English, Hindi, and Marathi.
    """

    def __init__(self, first_words_count: int = 4, clause_min_words: int = 6, **kwargs):
        super().__init__(**kwargs)
        self.first_words_count = first_words_count
        self.clause_min_words = clause_min_words
        self._first_words_emitted = False
        self._word_buffer = ""

    async def aggregate(self, text: str):
        if not text:
            return

        if not self._first_words_emitted and self.first_words_count > 0:
            for char in text:
                if not self._first_words_emitted:
                    self._word_buffer += char
                    stripped = self._word_buffer.strip()
                    # Early clause punctuation boundary (,, ;, :, ।, .) after >= 3 words
                    if char in (",", ";", ":", "।", ".", "!", "?", "\n"):
                        words = stripped.split()
                        if len(words) >= 3:
                            self._first_words_emitted = True
                            first_chunk = stripped
                            self._word_buffer = ""
                            self._text = ""
                            logger.info(f"⚡ [EarlyWordAggregator] Emitting early clause ({len(words)} words) for fast audio: '{first_chunk}'")
                            yield Aggregation(text=first_chunk, type=AggregationType.SENTENCE)
                            continue
                    elif stripped and char in (" ", "\n", "\t"):
                        words = stripped.split()
                        if len(words) >= self.first_words_count:
                            self._first_words_emitted = True
                            first_chunk = " ".join(words[:self.first_words_count])
                            remainder = " ".join(words[self.first_words_count:])
                            self._text = (remainder + " ") if remainder else ""
                            self._word_buffer = ""
                            logger.info(f"⚡ [EarlyWordAggregator] Emitting early {self.first_words_count}-word chunk for fast audio: '{first_chunk}'")
                            yield Aggregation(text=first_chunk, type=AggregationType.SENTENCE)
                            continue
                else:
                    self._text += char
                    # Subsequent clause-based chunk flushing on comma/semicolon if >= clause_min_words
                    if char in (",", ";", ":") and len(self._text.strip().split()) >= self.clause_min_words:
                        res = self._text.strip()
                        self._text = ""
                        self._needs_lookahead = False
                        yield Aggregation(text=res, type=AggregationType.SENTENCE)
                        continue

                    # Devanagari Danda (।) or double danda (॥) sentence boundary
                    if char in ("।", "॥") and len(self._text.strip().split()) >= 1:
                        res = self._text.strip()
                        self._text = ""
                        self._needs_lookahead = False
                        yield Aggregation(text=res, type=AggregationType.SENTENCE)
                        continue

                    result = await self._check_sentence_with_lookahead(char)
                    if result:
                        yield result
        else:
            for char in text:
                self._text += char
                # Subsequent clause-based chunk flushing on comma/semicolon if >= clause_min_words
                if char in (",", ";", ":") and len(self._text.strip().split()) >= self.clause_min_words:
                    res = self._text.strip()
                    self._text = ""
                    self._needs_lookahead = False
                    yield Aggregation(text=res, type=AggregationType.SENTENCE)
                    continue

                # Devanagari Danda (।) or double danda (॥) sentence boundary
                if char in ("।", "॥") and len(self._text.strip().split()) >= 1:
                    res = self._text.strip()
                    self._text = ""
                    self._needs_lookahead = False
                    yield Aggregation(text=res, type=AggregationType.SENTENCE)
                    continue

                result = await self._check_sentence_with_lookahead(char)
                if result:
                    yield result

    async def flush(self):
        if not self._first_words_emitted and self._word_buffer.strip():
            self._first_words_emitted = True
            res = self._word_buffer.strip()
            self._word_buffer = ""
            self._text = ""
            return Aggregation(text=res, type=AggregationType.SENTENCE)
        self._word_buffer = ""
        return await super().flush()

    async def handle_interruption(self):
        self._first_words_emitted = False
        self._word_buffer = ""
        await super().handle_interruption()

    async def reset(self):
        self._first_words_emitted = False
        self._word_buffer = ""
        await super().reset()


class LoggedDeepgramSTTService(DeepgramSTTService):
    """Deepgram STT with explicit logging of incoming audio and transcription frames,
    and ensures finalized=True is passed on is_final frames so turn completion never stalls.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # Ignore assistant's own TTS audio and lifecycle frames so STT never transcribes bot output
        if isinstance(frame, (TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame)):
            await self.push_frame(frame, direction)
            return
        await super().process_frame(frame, direction)

    async def _on_message(self, message):
        try:
            if hasattr(message, "channel") and message.channel and message.channel.alternatives:
                transcript = message.channel.alternatives[0].transcript
                is_final = getattr(message, "is_final", False)
                if transcript and transcript.strip():
                    logger.info(f"🎙️ [Deepgram STT] (is_final={is_final}) transcript: '{transcript}'")
        except Exception as e:
            logger.debug(f"[Deepgram STT] log error: {e}")

        # Ensure TranscriptionFrame has finalized=True when Deepgram confirms is_final
        if hasattr(message, "channel") and message.channel and message.channel.alternatives:
            if getattr(message, "is_final", False):
                transcript = message.channel.alternatives[0].transcript
                if transcript and transcript.strip():
                    from pipecat.transcriptions.language import Language
                    from pipecat.utils.time import time_now_iso8601

                    language = None
                    if message.channel.alternatives[0].languages:
                        try:
                            language = Language(message.channel.alternatives[0].languages[0])
                        except Exception:
                            pass
                    await self.emit_stt_usage_metrics()
                    await self.push_frame(
                        TranscriptionFrame(
                            text=transcript,
                            user_id=self._user_id,
                            timestamp=time_now_iso8601(),
                            language=language,
                            result=message,
                            finalized=True,
                        )
                    )
                    await self._handle_transcription(transcript, True, language)
                    await self.stop_processing_metrics()
                    return

        await super()._on_message(message)


class SwitchableSTTProcessor(FrameProcessor):
    """Routes audio and VAD frames to Deepgram (for English/Hindi) or Sarvam (for Marathi).

    Only connects the active STT engine on call start; lazily starts Sarvam if the caller
    selects Marathi mid-call, avoiding unused WebSocket connections on English/Hindi calls.
    """

    def __init__(self, deepgram_stt: FrameProcessor, sarvam_stt: FrameProcessor, initial_lang: Optional[str] = None):
        super().__init__()
        self._deepgram_stt = deepgram_stt
        self._sarvam_stt = sarvam_stt
        self._active_stt = sarvam_stt if initial_lang in (None, "mr", "hi") else deepgram_stt
        self._active_name = "sarvam" if initial_lang in (None, "mr", "hi") else "deepgram"
        self._start_frame: Optional[StartFrame] = None
        self._started_stts: set = set()
        self._switch_lock = asyncio.Lock()

        # Route both child STT services' push_frame back through this processor
        for child in (self._deepgram_stt, self._sarvam_stt):
            child._suppress_lifecycle_push = False
            orig_push = child.push_frame

            async def _routed_push(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM, _child=child):
                if getattr(_child, "_suppress_lifecycle_push", False) and isinstance(frame, (StartFrame, EndFrame, CancelFrame)):
                    return
                await self.push_frame(frame, direction)

            child.push_frame = _routed_push

    async def setup(self, setup):
        await super().setup(setup)
        await self._deepgram_stt.setup(setup)
        await self._sarvam_stt.setup(setup)

    async def cleanup(self):
        await self._deepgram_stt.cleanup()
        await self._sarvam_stt.cleanup()
        await super().cleanup()

    async def switch_to(self, lang: str):
        target = "sarvam" if lang in ("mr", "hi") else "deepgram"
        async with self._switch_lock:
            if target == "sarvam" and getattr(getattr(self._sarvam_stt, "_settings", None), "model", None) == "saaras:v3":
                from pipecat.transcriptions.language import Language
                target_sarvam_lang = Language.MR_IN if lang == "mr" else Language.HI_IN
                if self._sarvam_stt._settings.language != target_sarvam_lang:
                    if self._sarvam_stt in self._started_stts:
                        await self._sarvam_stt._update_settings(
                            self._sarvam_stt.Settings(language=target_sarvam_lang)
                        )
                    else:
                        self._sarvam_stt._settings.language = target_sarvam_lang
                    logger.info(f"🎙️ [STT Router] Pinned Sarvam saaras:v3 language to {target_sarvam_lang}")

            if target == self._active_name:
                return
            new_stt = self._sarvam_stt if target == "sarvam" else self._deepgram_stt
            old_stt = self._active_stt

            if self._start_frame is not None and new_stt not in self._started_stts:
                new_stt._suppress_lifecycle_push = True
                try:
                    await new_stt.process_frame(self._start_frame, FrameDirection.DOWNSTREAM)
                    self._started_stts.add(new_stt)
                finally:
                    new_stt._suppress_lifecycle_push = False

            self._active_stt = new_stt
            self._active_name = target

            if old_stt in self._started_stts:
                old_stt._suppress_lifecycle_push = True
                try:
                    await old_stt.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
                    self._started_stts.discard(old_stt)
                except Exception as e:
                    logger.debug(f"[STT Router] Error stopping previous STT: {e}")
                finally:
                    old_stt._suppress_lifecycle_push = False

            logger.info(f"🎙️ [STT Router] Switched active STT to {target.upper()} for language '{lang}'")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if direction == FrameDirection.UPSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, StartFrame):
            self._start_frame = frame
            self._started_stts.add(self._active_stt)
            await self._active_stt.process_frame(frame, direction)
            return

        if isinstance(frame, (EndFrame, CancelFrame)):
            for stt_proc in list(self._started_stts):
                stt_proc._suppress_lifecycle_push = (stt_proc is not self._active_stt)
                try:
                    await stt_proc.process_frame(frame, direction)
                finally:
                    stt_proc._suppress_lifecycle_push = False
            self._started_stts.clear()
            return

        if isinstance(frame, (TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame)):
            await self.push_frame(frame, direction)
            return

        await self._active_stt.process_frame(frame, direction)



def _normalize_marathi_phonetics(text: str) -> str:
    """Normalize English terms, numbers, and currency into clean Marathi Devanagari phonetics
    so Sarvam TTS produces native, crystal-clear Marathi pronunciation with zero stumbling.
    """
    replacements = [
        # Loanword & LLM slip cleanup to pure Marathi
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])(?:तिन्यां|तिन्या|तिन्ह्यां|तिन्ह्या)(?![\w\u0900-\u0963\u0966-\u097F])", "तीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])नीबस(?![\w\u0900-\u0963\u0966-\u097F])", "निंबस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])वीस\s+पाच(?![\w\u0900-\u0963\u0966-\u097F])", "पंचवीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])तीस\s+पाच(?![\w\u0900-\u0963\u0966-\u097F])", "पस्तीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])चाळीस\s+पाच(?![\w\u0900-\u0963\u0966-\u097F])", "पंचेचाळीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])पन्नास\s+पाच(?![\w\u0900-\u0963\u0966-\u097F])", "पंचावन्न"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])साठ\s+पाच(?![\w\u0900-\u0963\u0966-\u097F])", "पासष्ट"),
        (r"(?<![\u0900-\u097F])(?:मंथली|मन्थली)(?![\u0900-\u097F])", "मासिक"),
        (r"(?<![\u0900-\u097F])(?:ॲन्युअल|अ‍ॅन्युअल|एनुअल|अनालुअल)(?![\u0900-\u097F])", "वार्षिक"),
        (r"(?<![\u0900-\u097F])(?:डिस्काउंट|डिसकाउंट)(?![\u0900-\u097F])", "सूट"),
        (r"(?<![\u0900-\u097F])(?:फीचर्स|फीचर)(?![\u0900-\u097F])", "वैशिष्ट्ये"),
        (r"(?<![\u0900-\u097F])(?:प्रायोरिटी\s+फोन\s+सपोर्ट)(?![\u0900-\u097F])", "प्राधान्य फोन मदत"),
        (r"(?<![\u0900-\u097F])(?:सपोर्ट)(?![\u0900-\u097F])", "मदत"),
        (r"(?<![\u0900-\u097F])(?:मनी[- ]बॅक\s+गॅरंटी)(?![\u0900-\u097F])", "पैसे परत मिळण्याची हमी"),
        (r"(?<![\u0900-\u097F])(?:फ्री\s+ट्रायल)(?![\u0900-\u097F])", "विनामूल्य चाचणी"),
        # Brand & Products
        (r"\bNimbus CRM\b", "निंबस सीआरएम"),
        (r"\bNimbus Docs\b", "निंबस डॉक्स"),
        (r"\bNimbus Leads\b", "निंबस लीड्स"),
        (r"\bNimbus Books\b", "निंबस बुक्स"),
        (r"\bNimbus Invoice\b", "निंबस इन्व्हॉइस"),
        (r"\bNimbus People\b", "निंबस पीपल"),
        (r"\bNimbus Desk\b", "निंबस डेस्क"),
        (r"\bNimbus Chat\b", "निंबस चॅट"),
        (r"\bNimbus Vault\b", "निंबस वॉल्ट"),
        (r"\bNimbus SSO\b", "निंबस एसएसओ"),
        (r"\bNimbus Analytics\b", "निंबस अनालिटिक्स"),
        (r"\bNimbus Dashboards\b", "निंबस डॅशबोर्ड्स"),
        (r"\bNimbus DataPipe\b", "निंबस डेटापाइप"),
        (r"\bNimbus Projects\b", "निंबस प्रोजेक्ट्स"),
        (r"\bNimbus\b", "निंबस"),
        (r"\bCRM\b", "सीआरएम"),
        (r"\bDocs\b", "डॉक्स"),
        (r"\bFree Tier\b", "फ्री टियर"),
        (r"\bFree\b", "फ्री"),
        (r"\bStarter\b", "स्टार्टर"),
        (r"\bProfessional\b", "प्रोफेशनल"),
        (r"\bEnterprise\b", "एंटरप्राइज"),
        (r"\bSales\b", "सेल्स"),
        (r"\bMarketing\b", "मार्केटिंग"),
        # Numbers & Pricing
        (r"चाळीस\s+पाच\s+डॉ[a-zA-Z\.]*", "पंचेचाळीस डॉलर"),
        (r"चाळीस\s+पाच", "पंचेचाळीस"),
        (r"\$45|45\$|45\s*डॉलर", "पंचेचाळीस डॉलर"),
        (r"\$15|15\$|15\s*डॉलर", "पंधरा डॉलर"),
        (r"\$8|8\$|8\s*डॉलर", "आठ डॉलर"),
        (r"\$10|10\$|10\s*डॉलर", "दहा डॉलर"),
        (r"\$12|12\$|12\s*डॉलर", "बारा डॉलर"),
        (r"\$20|20\$|20\s*डॉलर", "वीस डॉलर"),
        (r"\$25|25\$|25\s*डॉलर", "पंचवीस डॉलर"),
        (r"\$36|36\$|36\s*डॉलर", "छत्तीस डॉलर"),
        (r"\$65|65\$|65\s*डॉलर", "पासष्ठ डॉलर"),
        (r"\$80|80\$|80\s*डॉलर", "ऐंशी डॉलर"),
        (r"\$90|90\$|90\s*डॉलर", "नव्वद डॉलर"),
        (r"20\s*%", "वीस टक्के"),
        (r"20\s*टक्के", "वीस टक्के"),
        (r"14\s*दिवस", "चौदा दिवस"),
        (r"30\s*दिवस", "तीस दिवस"),
        (r"100GB", "शंभर जीबी"),
        # Grammar agreements
        (r"सूट\s+मिळतो", "सूट मिळते"),
        (r"सूट\s+मिळतील", "सूट मिळेल"),
    ]
    res = text
    for pat, rep in replacements:
        res = re.sub(pat, rep, res, flags=re.IGNORECASE)
    return res


def _normalize_hindi_phonetics(text: str) -> str:
    """Normalize English loanwords, numbers, and currency into natural Hindi Devanagari vocabulary
    so Sarvam TTS produces native, crystal-clear Hindi pronunciation without awkward English bleeding.
    """
    replacements = [
        # Loanword & LLM slip cleanup to pure Hindi
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])नीबस(?![\w\u0900-\u0963\u0966-\u097F])", "निंबस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])बीस\s+(?:पाँच|पांच)(?![\w\u0900-\u0963\u0966-\u097F])", "पच्चीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])तीस\s+(?:पाँच|पांच)(?![\w\u0900-\u0963\u0966-\u097F])", "पैंतीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])चालीस\s+(?:पाँच|पांच)(?![\w\u0900-\u0963\u0966-\u097F])", "पैंतालीस"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])पचास\s+(?:पाँच|पांच)(?![\w\u0900-\u0963\u0966-\u097F])", "पचपन"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])साठ\s+(?:पाँच|पांच)(?![\w\u0900-\u0963\u0966-\u097F])", "पैंसठ"),
        (r"(?<![\w\u0900-\u0963\u0966-\u097F])अस्सी\s+(?:पाँच|पांच)(?![\w\u0900-\u0963\u0966-\u097F])", "पचासी"),
        (r"(?<![\u0900-\u097F])(?:मंथली|मन्थली)(?![\u0900-\u097F])", "मासिक"),
        (r"(?<![\u0900-\u097F])(?:अनालुअल|एनुअल|ऐनुअल|अ‍ॅन्युअल)(?![\u0900-\u097F])", "वार्षिक"),
        (r"(?<![\u0900-\u097F])(?:डिस्काउंट|डिसकाउंट)(?![\u0900-\u097F])", "छूट"),
        (r"(?<![\u0900-\u097F])(?:फीचर्स|फीचर)(?![\u0900-\u097F])", "सुविधाएँ"),
        (r"(?<![\u0900-\u097F])(?:प्रायोरिटी\s+फोन\s+सपोर्ट|प्रायोरिटी\s+सपोर्ट)(?![\u0900-\u097F])", "प्राथमिकता फोन सहायता"),
        (r"(?<![\u0900-\u097F])(?:फोन\s+सपोर्ट)(?![\u0900-\u097F])", "फोन सहायता"),
        (r"(?<![\u0900-\u097F])(?:सपोर्ट)(?![\u0900-\u097F])", "सहायता"),
        (r"(?<![\u0900-\u097F])(?:नो[- ]क्वेश्चन[- ]आस्क्ड\s+मनी[- ]बैक\s+गारंटी|मनी[- ]बैक\s+गारंटी)(?![\u0900-\u097F])", "पैसे वापसी की गारंटी"),
        (r"(?<![\u0900-\u097F])(?:पेड\s+प्लान्स|पेड\s+प्लान)(?![\u0900-\u097F])", "सशुल्क योजनाओं"),
        (r"(?<![\u0900-\u097F])(?:फ्री\s+ट्रायल)(?![\u0900-\u097F])", "निःशुल्क परीक्षण"),
        # Brand & Products (keep clean transliteration for brand names)
        (r"\bNimbus CRM\b", "निंबस सीआरएम"),
        (r"\bNimbus Docs\b", "निंबस डॉक्स"),
        (r"\bNimbus Leads\b", "निंबस लीड्स"),
        (r"\bNimbus Books\b", "निंबस बुक्स"),
        (r"\bNimbus Invoice\b", "निंबस इनवॉइस"),
        (r"\bNimbus People\b", "निंबस पीपल"),
        (r"\bNimbus Desk\b", "निंबस डेस्क"),
        (r"\bNimbus Chat\b", "निंबस चैट"),
        (r"\bNimbus Vault\b", "निंबस वॉल्ट"),
        (r"\bNimbus SSO\b", "निंबस एसएसओ"),
        (r"\bNimbus Analytics\b", "निंबस एनालिटिक्स"),
        (r"\bNimbus Dashboards\b", "निंबस डैशबोर्ड्स"),
        (r"\bNimbus DataPipe\b", "निंबस डेटापाइप"),
        (r"\bNimbus Projects\b", "निंबस प्रोजेक्ट्स"),
        (r"\bNimbus\b", "निंबस"),
        (r"\bCRM\b", "सीआरएम"),
        (r"\bDocs\b", "डॉक्स"),
        (r"\bFree Tier\b", "फ्री टियर"),
        (r"\bStarter\b", "स्टार्टर"),
        (r"\bProfessional\b", "प्रोफेशनल"),
        (r"\bEnterprise\b", "एंटरप्राइज"),
        # Numbers & Pricing
        (r"\$45|45\$|45\s*डॉलर", "पैंतालीस डॉलर"),
        (r"\$15|15\$|15\s*डॉलर", "पंद्रह डॉलर"),
        (r"\$8|8\$|8\s*डॉलर", "आठ डॉलर"),
        (r"\$10|10\$|10\s*डॉलर", "दस डॉलर"),
        (r"\$12|12\$|12\s*डॉलर", "बारह डॉलर"),
        (r"\$20|20\$|20\s*डॉलर", "बीस डॉलर"),
        (r"\$25|25\$|25\s*डॉलर", "पच्चीस डॉलर"),
        (r"\$36|36\$|36\s*डॉलर", "छत्तीस डॉलर"),
        (r"\$65|65\$|65\s*डॉलर", "पैंसठ डॉलर"),
        (r"\$80|80\$|80\s*डॉलर", "अस्सी डॉलर"),
        (r"\$90|90\$|90\s*डॉलर", "नब्बे डॉलर"),
        (r"20\s*%", "बीस प्रतिशत"),
        (r"20\s*प्रतिशत", "बीस प्रतिशत"),
        (r"14\s*दिन", "चौदह दिन"),
        (r"30\s*दिन", "तीस दिन"),
        (r"100GB", "सौ जीबी"),
    ]
    res = text
    for pat, rep in replacements:
        res = re.sub(pat, rep, res, flags=re.IGNORECASE)
    return res


class FixedSarvamHttpTTSService(SarvamHttpTTSService):
    """Sarvam AI HTTP TTS with proper native sample rate labelling, text sanitization,
    and ultra-low latency early first-word emission.
    """

    def __init__(self, *args, first_chunk_words: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        self.first_chunk_words = first_chunk_words
        self._text_aggregator = EarlyWordAggregator(first_words_count=first_chunk_words)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, LLMFullResponseStartFrame):
            if hasattr(self._text_aggregator, "reset"):
                await self._text_aggregator.reset()
        await super().process_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str):
        if not text or not text.strip():
            return
        # Clean unicode characters that cause issues with TTS/codecs
        sanitized = (
            text.replace("\u2011", "-")
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace("\u202f", " ")
            .replace("\u00a0", " ")
            .replace("\u2019", "'")
            .replace("\u2018", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2026", "...")
            .replace("$", " dollars ")
        )
        # Dynamically adapt Sarvam language and voice persona to match synthesized text
        if re.search(r"[\u0900-\u097F]", sanitized):
            marathi_pattern = r"(?<![\w\u0900-\u097F])(आहे|आहेत|नाही|नाहीत|करा|करावे|बद्दल|तुम्ही|आपण|किंमत|मिळेल|होईल|काय|कसे|कसं|सांगा|धन्यवाद|आम्ही|आमच्या|आमच्याकडे|आणि|किंवा|मिळते|देतो|देते|पाहिजे|सर्व|सशुल्क|दिवस|दिवसांची|प्लॅन्सवर)(?![\w\u0900-\u097F])|ळ"
            hindi_pattern = r"(?<![\w\u0900-\u097F])(है|हैं|नहीं|करना|होगा|होगी|मिलेगा|मिलेगी|आप|कीमत|क्या|कैसे|बताएं|शुक्रिया|हम|हमारे|हमारी|हमें|और|या|सकते|सकती|चाहिए|रुपये|दिन|दिनों)(?![\w\u0900-\u097F])"
            is_mr = bool(re.search(marathi_pattern, sanitized))
            is_hi = bool(re.search(hindi_pattern, sanitized))
            if is_mr or getattr(self, "_active_lang", None) == "mr":
                self._settings.language = "mr-IN"
                self._settings.voice = os.getenv("SARVAM_VOICE_MR", "rupali")
                self._settings.pace = float(os.getenv("SARVAM_PACE_MR", "0.98"))
                sanitized = _normalize_marathi_phonetics(sanitized)
            elif is_hi or getattr(self, "_active_lang", None) == "hi":
                self._settings.language = "hi-IN"
                self._settings.voice = os.getenv("SARVAM_VOICE_HI", "rupali")
                self._settings.pace = float(os.getenv("SARVAM_PACE_HI", "1.00"))
                sanitized = _normalize_hindi_phonetics(sanitized)
            else:
                self._settings.language = "hi-IN"
                self._settings.voice = os.getenv("SARVAM_VOICE_HI", "rupali")
                self._settings.pace = float(os.getenv("SARVAM_PACE_HI", "1.00"))
                sanitized = _normalize_hindi_phonetics(sanitized)
        else:
            self._settings.language = os.getenv("SARVAM_LANGUAGE", "en-IN")
            self._settings.voice = os.getenv("SARVAM_VOICE_EN", "rupali")
            self._settings.pace = float(os.getenv("SARVAM_PACE_EN", "1.00"))

        async for frame in super().run_tts(sanitized, context_id):
            if isinstance(frame, TTSAudioRawFrame):
                frame.sample_rate = 22050
            yield frame


_GLOBAL_SARVAM_SESSION: Optional[aiohttp.ClientSession] = None


def get_sarvam_session() -> aiohttp.ClientSession:
    """Persistent pooled aiohttp session for Sarvam AI TTS to eliminate connection cold start."""
    global _GLOBAL_SARVAM_SESSION
    if _GLOBAL_SARVAM_SESSION is None or _GLOBAL_SARVAM_SESSION.closed:
        connector = aiohttp.TCPConnector(keepalive_timeout=120, limit=20, force_close=False)
        _GLOBAL_SARVAM_SESSION = aiohttp.ClientSession(connector=connector)
    return _GLOBAL_SARVAM_SESSION


async def close_sarvam_session():
    global _GLOBAL_SARVAM_SESSION
    if _GLOBAL_SARVAM_SESSION and not _GLOBAL_SARVAM_SESSION.closed:
        await _GLOBAL_SARVAM_SESSION.close()
        _GLOBAL_SARVAM_SESSION = None


async def run_bot(
    transport: BaseTransport,
    handle_sigint: bool,
    call_id: str = None,
    initial_lang: str = None,
):
    load_dotenv(override=True)
    # ── API Keys ──
    deepgram_key = os.getenv("DEEPGRAM_API_KEY")

    sarvam_key = os.getenv("SARVAM_API_KEY")

    # ── STT Service Setup (Hybrid: Deepgram for EN/HI, Sarvam for MR; or single provider) ──
    stt_provider = os.getenv("STT_PROVIDER", "hybrid").lower().strip()
    stt_router = None

    def _build_sarvam_stt():
        from pipecat.services.sarvam.stt import SarvamSTTService

        sarvam_stt_model = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5").strip()
        if sarvam_stt_model in ("saaras:v2", "saaras:2", "saaras"):
            sarvam_stt_model = "saaras:v2.5"

        class LoggedSarvamSTTService(SarvamSTTService):
            async def process_frame(self, frame: Frame, direction: FrameDirection):
                if isinstance(frame, (TTSAudioRawFrame, TTSStartedFrame, TTSStoppedFrame)):
                    await self.push_frame(frame, direction)
                    return
                await super().process_frame(frame, direction)

            async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
                if isinstance(frame, TranscriptionFrame) and frame.text and frame.text.strip():
                    logger.info(f"🎙️ [Sarvam STT ({sarvam_stt_model})] transcript: '{frame.text}'")
                await super().push_frame(frame, direction)

        sarvam_settings_kwargs: Dict[str, Any] = {"model": sarvam_stt_model}
        if sarvam_stt_model == "saaras:v3":
            from pipecat.transcriptions.language import Language
            sarvam_settings_kwargs["language"] = Language.MR_IN if initial_lang == "mr" else Language.HI_IN
            sarvam_settings_kwargs["pre_speech_pad_frames"] = int(os.getenv("SARVAM_PRE_SPEECH_PAD_FRAMES", "6"))
            sarvam_settings_kwargs["high_vad_sensitivity"] = True

        return LoggedSarvamSTTService(
            api_key=sarvam_key,
            settings=SarvamSTTService.Settings(**sarvam_settings_kwargs),
            sample_rate=8000,
        ), sarvam_stt_model

    def _build_deepgram_stt():
        from pipecat.services.deepgram.stt import DeepgramSTTService

        deepgram_model = os.getenv("DEEPGRAM_MODEL", "nova-3-general")
        deepgram_lang = os.getenv("DEEPGRAM_LANGUAGE", "multi")
        deepgram_endpointing = int(os.getenv("DEEPGRAM_ENDPOINTING", "280"))

        svc = LoggedDeepgramSTTService(
            api_key=deepgram_key,
            sample_rate=8000,
            encoding="linear16",
            settings=DeepgramSTTService.Settings(
                model=deepgram_model,
                language=deepgram_lang,
                smart_format=True,
                punctuate=True,
                endpointing=deepgram_endpointing,
                keyterm=[
                    # Core Brands
                    "Nimbus", "Vobiz",
                    # 24 Nimbus Products
                    "Nimbus CRM", "Nimbus Vault", "Nimbus SSO", "Nimbus DataPipe",
                    "Nimbus Endpoint", "Nimbus Leads", "Nimbus Quote", "Nimbus Campaigns",
                    "Nimbus Social", "Nimbus Sites", "Nimbus Books", "Nimbus Invoice",
                    "Nimbus Expense", "Nimbus People", "Nimbus Recruit", "Nimbus Payroll",
                    "Nimbus Desk", "Nimbus Chat", "Nimbus Knowledge", "Nimbus Projects",
                    "Nimbus Docs", "Nimbus Boards", "Nimbus Analytics", "Nimbus Dashboards",
                    # Multilingual Transliterations (Hindi & Marathi)
                    "निंबस", "निमबस", "सीआरएम", "निंबस सीआरएम", "वॉल्ट", "एसएसओ", "बुक्स", "इन्व्हॉइस", "पेरोल",
                    "किंमत", "कीमत", "माहिती", "बद्दल",
                ],
            ),
        )
        return svc, deepgram_model, deepgram_lang, deepgram_endpointing

    if stt_provider in ("hybrid", "auto"):
        dg_stt, dg_model, dg_lang, dg_ep = _build_deepgram_stt()
        sv_stt, sv_model = _build_sarvam_stt()
        stt_router = SwitchableSTTProcessor(dg_stt, sv_stt, initial_lang=initial_lang)
        stt = stt_router
        logger.info(
            f"STT: Hybrid Router (Deepgram {dg_model}/{dg_lang} endpointing={dg_ep}ms for EN/HI, "
            f"Sarvam {sv_model} for MR; initial={'sarvam' if initial_lang == 'mr' else 'deepgram'})"
        )
    elif stt_provider in ("sarvam", "saaras"):
        stt, sarvam_model = _build_sarvam_stt()
        logger.info(f"STT: Sarvam AI ({sarvam_model}, 8000Hz, auto-detect / code-switch)")
    elif stt_provider in ("shunyalabs", "shunya"):
        from pipecat_shunyalabs import ShunyalabsSTTService

        shunyalabs_key = os.getenv("SHUNYALABS_API_KEY")
        shunyalabs_lang = os.getenv("SHUNYALABS_LANGUAGE", "en")
        shunyalabs_endpoint_silence = int(os.getenv("SHUNYALABS_ENDPOINT_SILENCE_MS", "350"))
        shunyalabs_vad = os.getenv("SHUNYALABS_VAD", "silero")
        shunyalabs_model = os.getenv("SHUNYALABS_MODEL", "").strip() or None
        shunyalabs_codeswitch = os.getenv("SHUNYALABS_CODESWITCH", "false").lower() == "true"

        stt = ShunyalabsSTTService(
            api_key=shunyalabs_key,
            language=shunyalabs_lang,
            sample_rate=8000,
            min_send_bytes=1600,  # 100ms at 8kHz 16-bit mono PCM
            endpoint_silence_ms=shunyalabs_endpoint_silence,
            vad=shunyalabs_vad,
            model=shunyalabs_model,
            codeswitch=shunyalabs_codeswitch,
        )
        logger.info(
            f"STT: Shunya Labs ({shunyalabs_model or 'default'}, {shunyalabs_lang}, "
            f"endpoint_silence={shunyalabs_endpoint_silence}ms, vad={shunyalabs_vad}, codeswitch={shunyalabs_codeswitch})"
        )
    else:
        stt, deepgram_model, deepgram_lang, deepgram_endpointing = _build_deepgram_stt()
        logger.info(f"STT: Deepgram Nova-3 ({deepgram_model}, {deepgram_lang}, endpointing={deepgram_endpointing}ms)")

    # ── LLM: Groq (Ultra-Low Latency & High Reasoning) ──
    from pipecat.services.groq.llm import GroqLLMService

    groq_key = os.getenv("GROQ_API_KEY")
    groq_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    groq_temp = float(os.getenv("GROQ_TEMPERATURE", "0.3"))
    groq_max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "150"))
    llm = GroqLLMService(
        api_key=groq_key,
        settings=GroqLLMService.Settings(
            model=groq_model,
            temperature=groq_temp,
            max_tokens=groq_max_tokens,
        ),
    )
    logger.info(f"LLM: Groq ({groq_model}, temp={groq_temp}, max_tokens={groq_max_tokens})")

    # ── TTS: Sarvam AI (Crystal Clear Native 22050Hz -> 8000Hz Telephony Resampling) ──
    sarvam_session = get_sarvam_session()
    sarvam_model = os.getenv("SARVAM_MODEL", "bulbul:v3")
    sarvam_voice = os.getenv("SARVAM_VOICE", "rupali")
    sarvam_lang = os.getenv("SARVAM_LANGUAGE", "en-IN")
    tts_first_chunk_words = int(os.getenv("TTS_FIRST_CHUNK_WORDS", "4"))

    tts = FixedSarvamHttpTTSService(
        api_key=sarvam_key,
        aiohttp_session=sarvam_session,
        settings=SarvamHttpTTSService.Settings(
            model=sarvam_model,
            voice=sarvam_voice,
            language=sarvam_lang,
            pace=1.00,
            enable_preprocessing=True,
        ),
        sample_rate=8000,
        first_chunk_words=tts_first_chunk_words,
    )
    tts._sample_rate = 8000
    logger.info(f"TTS: Sarvam AI ({sarvam_model}, voice: {sarvam_voice}, {sarvam_lang}, early_first_chunk_words={tts_first_chunk_words})")

    # ── Hangup Processor & end_call Tool ──
    hangup_processor = InterruptionAwareHangupProcessor(hangup_delay=6.0)

    async def end_call_handler(params: FunctionCallParams, *args, **kwargs):
        logger.info("📞 [Tool] 'end_call' triggered by assistant. Arming interruption-aware hangup.")
        hangup_processor.trigger_hangup(delay=6.0)
        result_cb = getattr(params, "result_callback", None)
        if callable(result_cb):
            await result_cb({"status": "call_ending", "message": "Signoff initiated. Call will end after goodbye."})
        elif len(args) >= 5 and callable(args[4]):
            await args[4]({"status": "call_ending", "message": "Signoff initiated. Call will end after goodbye."})

    end_call_schema = FunctionSchema(
        name="end_call",
        description=(
            "Call this function ONLY when the user explicitly indicates they are finished and want to end the call "
            "(e.g., 'no', 'that is all', 'bye', 'thank you bye', 'all good', 'no more questions'). "
            "NEVER call this function if the user is asking questions or says 'wait' / 'one more thing'."
        ),
        properties={},
        required=[],
        handler=end_call_handler,
    )

    # ── System Instructions (Simple RAG-powered) ──
    greeting_text = "Hello! Welcome to Nimbus. How can I help you today?"

    system_prompt = (
        "You are a friendly, concise customer support voice agent for Nimbus, "
        "a cloud software company in Austin, Texas, speaking on a live phone call.\n\n"
        "VOICE RULES:\n"
        "- DIRECT & STRICT SCOPE: Begin answering immediately with zero preamble. Answer ONLY the exact question asked in 1-2 short sentences. Never volunteer extra unrequested details, pricing tiers, or unrelated features.\n"
        "- PLAIN TEXT: Never use markdown, bullets, asterisks, emojis, or special symbols. Speak prices in words (e.g. 'fifteen dollars per user per month', never '$15/user/mo').\n"
        "- LANGUAGE LOCK: Strictly follow the active call language instructions below. Never repeat the welcome greeting mid-call.\n"
        "- ACCURACY & RAG: Rely on '[Retrieved Website Knowledge]' when provided. For Enterprise tiers, note pricing is custom and invite them to contact sales.\n"
        "- SIGNOFF: When the caller says goodbye or is finished, give a brief warm signoff in the active language and immediately call 'end_call'.\n\n"
        "NIMBUS SUMMARY:\n"
        f"{NIMBUS_COMPANY_INFO}\n"
        "- 24 Products: CRM, Leads, Quote, Campaigns, Social, Sites; Books, Invoice, Expense; People, Recruit, Payroll; Desk, Chat, Knowledge; Projects, Docs, Boards; Analytics, Dashboards, DataPipe; Vault, SSO, Endpoint.\n"
        "- Guarantees: Free tier ($0), 14-day free trial (no card), 30-day money-back guarantee, 20% annual discount; US/EU/India/Australia data centers.\n"
    )

    messages = [
        {"role": "system", "content": system_prompt},
    ]

    # ── Context + Robust Silero VAD & Multilingual Turn Strategies ──
    context = LLMContext(messages, tools=[end_call_schema])
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(
            confidence=0.75,      # High speech confidence (ignores background chatter/noise)
            start_secs=0.32,      # Requires 320ms of sustained near-mic speech
            stop_secs=0.45,       # Turn detection latency (avoids mid-sentence cutoffs)
            min_volume=0.78,      # EBU R128 normalized volume gate (passes near-mic speech, blocks background noise)
        )
    )
    # MinWordsUserTurnStartStrategy requires >=2 transcribed words to interrupt while bot is speaking,
    # preventing immediate false self-interruptions from breaths/acoustic echo on fast cache hits.
    user_turn_strategies = UserTurnStrategies(
        start=[
            MinWordsUserTurnStartStrategy(min_words=2, use_interim=True),
            TranscriptionUserTurnStartStrategy(),
        ],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=1.1)],
    )
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer,
            user_turn_strategies=user_turn_strategies,
        ),
    )

    from observability.collector import CallTelemetryCollector

    collector = CallTelemetryCollector(call_id=call_id or "unknown_call", context=context)

    # ── Semantic Response Cache & RAG Processor ──
    rag_processor = SemanticRAGProcessor(rag, semantic_cache, hangup_processor=hangup_processor)

    # ── IVR Language Selection Processor ──
    lang_selector = LanguageSelectionProcessor(
        context=context,
        rag_processor=rag_processor,
        base_system_prompt=system_prompt,
        tts_service=tts,
        stt_router=stt_router,
    )

    # ── Pipeline ──
    near_mic_gate = NearMicNoiseGateProcessor(
        rms_threshold=float(os.getenv("NEAR_MIC_RMS_THRESHOLD", "0.014")),
        hangover_secs=float(os.getenv("NEAR_MIC_HANGOVER_SECS", "0.35")),
    )
    pipeline = Pipeline(
        [
            transport.input(),
            near_mic_gate,
            stt,
            lang_selector,
            context_aggregator.user(),
            rag_processor,
            llm,
            collector,
            tts,
            hangup_processor,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )
    hangup_processor.set_task(task)
    lang_selector.set_task(task)
    lang_selector.set_transport_output(transport.output())
    rag_processor.set_lang_selector(lang_selector)

    # ── IVR Language Selection Prompt: played immediately when call connects ──
    greeting_task: Optional[asyncio.Task] = None

    async def play_greeting():
        if initial_lang:
            logger.info(f"🌐 [Greeting] Starting immediately with selected language: '{initial_lang}'")
            await lang_selector.select_language(initial_lang, play_welcome=True)
            return

        if os.getenv("ENABLE_IVR_LANG_PROMPT", "false").lower() != "true":
            default_lang = os.getenv("DEFAULT_CALL_LANGUAGE", "en")
            logger.info(f"📞 [Greeting] Skipping IVR keypad menu; starting with natural '{default_lang}' greeting (dynamic EN/HI/MR switching active).")
            await lang_selector.select_language(default_lang, play_welcome=True)
            return

        global _IVR_SELECT_LANG_RAW_AUDIO
        if not _IVR_SELECT_LANG_RAW_AUDIO:
            _IVR_SELECT_LANG_RAW_AUDIO = _load_wav_8k("ivr_select_lang_8k.wav")

        if _IVR_SELECT_LANG_RAW_AUDIO:
            logger.info(f"📞 Playing pre-recorded IVR language prompt via task queue ({len(_IVR_SELECT_LANG_RAW_AUDIO)} bytes, 8000Hz)...")
            try:
                await task.queue_frame(TTSStartedFrame())
                await task.queue_frame(
                    TTSAudioRawFrame(
                        audio=_IVR_SELECT_LANG_RAW_AUDIO,
                        sample_rate=8000,
                        num_channels=1,
                    )
                )
                await task.queue_frame(TTSStoppedFrame())
            except Exception as e:
                logger.warning(f"Failed to play pre-recorded IVR prompt: {e}")

            # Wait for prompt audio to finish streaming to caller, then arm 6s silence fallback timer
            duration = len(_IVR_SELECT_LANG_RAW_AUDIO) / 16000.0
            await asyncio.sleep(duration)
            if not lang_selector.language_selected:
                lang_selector.start_fallback_timer(timeout=6.0)
        else:
            # Fallback to TTS speak frame if audio file was missing
            logger.info(f"📞 Playing IVR language prompt via fallback TTS: '{_IVR_SELECT_LANG_TEXT}'")
            try:
                await task.queue_frame(TTSSpeakFrame(_IVR_SELECT_LANG_TEXT))
            except Exception as e:
                logger.warning(f"Failed to queue IVR language prompt: {e}")
            await asyncio.sleep(6.0)
            if not lang_selector.language_selected:
                lang_selector.start_fallback_timer(timeout=6.0)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal greeting_task
        logger.info("📞 Client connected — starting IVR greeting")
        greeting_task = asyncio.create_task(play_greeting())

    # ── Disconnect handler ──
    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Call ended (client disconnected)")
        if lang_selector._fallback_task and not lang_selector._fallback_task.done():
            lang_selector._fallback_task.cancel()
        if greeting_task and not greeting_task.done():
            greeting_task.cancel()
        active_lang = lang_selector.active_language if lang_selector else "en"
        collector.finalize(status="completed", language=active_lang)
        await task.cancel()

    runner = PipelineRunner(handle_sigint=handle_sigint)

    try:
        await runner.run(task)
    finally:
        if lang_selector._fallback_task and not lang_selector._fallback_task.done():
            lang_selector._fallback_task.cancel()
        active_lang = lang_selector.active_language if lang_selector else "en"
        collector.finalize(status="completed", language=active_lang)
        if greeting_task and not greeting_task.done():
            greeting_task.cancel()


async def bot(
    runner_args: RunnerArguments,
    call_id: str = None,
    stream_id: str = None,
    initial_lang: str = None,
):
    """Main bot entry point compatible with Pipecat Cloud."""

    env_encoding = os.getenv("VOBIZ_ENCODING", "audio/x-mulaw")
    env_sample_rate = int(os.getenv("VOBIZ_SAMPLE_RATE", "8000"))

    try:
        parsed = await parse_vobiz_start(runner_args.websocket)
    except WebSocketDisconnect:
        logger.warning("Vobiz WebSocket disconnected before start event.")
        return

    logger.info(
        f"Vobiz start: callId={parsed['call_id']!r}, streamId={parsed['stream_id']!r}, "
        f"mediaFormat=({parsed['encoding']!r}, {parsed['sample_rate']})"
    )
    call_id = call_id or parsed["call_id"]
    stream_id = stream_id or parsed["stream_id"]
    vobiz_encoding = parsed["encoding"] or env_encoding
    vobiz_sample_rate = parsed["sample_rate"] or env_sample_rate
    initial_lang = initial_lang or runner_args.websocket.query_params.get("lang")

    serializer = FixedVobizFrameSerializer(
        stream_id=stream_id,
        call_id=call_id,
        auth_id=os.getenv("VOBIZ_AUTH_ID", ""),
        auth_token=os.getenv("VOBIZ_AUTH_TOKEN", ""),
        params=VobizFrameSerializer.InputParams(
            vobiz_sample_rate=vobiz_sample_rate,
            encoding=vobiz_encoding,
            sample_rate=None,
            l16_byte_order=os.getenv("VOBIZ_L16_ENDIAN", "be"),
            auto_hang_up=True,
            hangup_method=HANGUP_BOTH,
        ),
    )

    transport = FastAPIWebsocketTransport(
        websocket=runner_args.websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
        ),
    )

    await run_bot(
        transport,
        runner_args.handle_sigint,
        call_id=call_id,
        initial_lang=initial_lang,
    )
