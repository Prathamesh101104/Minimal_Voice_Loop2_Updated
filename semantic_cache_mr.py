"""semantic_cache_mr.py

Semantic Response & Vector Embedding Cache in Marathi for Nimbus voice agent.
Stores and reuses voice-ready Marathi responses using normalized vector embeddings and
cosine similarity, skipping database (RAG) lookups and LLM generation entirely.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from loguru import logger

from semantic_cache import CacheHitFrame, CacheHitResult, CacheEntry, VectorEmbeddingEngine, DEVANAGARI_ENTITY_MAP


SYNONYM_REPLACEMENTS = [
    # Pricing intent
    (r"\b(किंमत|दर|भाव|खर्च|प्राइस|दरपत्रक|फी|price|pricing|cost|rate|fee)\b", "price"),
    (r"\b(किती आहे|किती खर्च येईल|काय शुल्क आहे|kiti aahe|kiti lagel|kay charge)\b", "price"),
    # Billing & Payment intent
    (r"\b(बिलिंग|पेमेंट|पैसे भरणे|बिल भरणा|बिल|billing policy|billing policies|billing|payment|payment methods|payment options|kiti payment|kasa bill)\b", "billing payment"),
    # Refund intent
    (r"\b(रिफंड|पैसे परत|परतावा|पैसे माघारी|refund|money back|return)\b", "refund"),
    # Trial intent
    (r"\b(फ्री ट्रायल|मोफत चाचणी|फ्री टेस्ट|trial|free trial|test drive)\b", "trial"),
    # Free tier
    (r"\b(फ्री टियर|मोफत प्लॅन|फ्री प्लॅन|काय मोफत आहे|free tier|free plan)\b", "freetier free plan"),
    # Headquarters / Location
    (r"\b(मुख्यालय|मुख्य कार्यालय|कार्यालय|ऑफिस|कुठे आहे|headquarters|location|office|kuthe aahe)\b", "headquarters location"),
    # Cheapest
    (r"\b(सगळ्यात स्वस्त|सर्वात स्वस्त|सगळ्यात|स्वस्त|कमी किंमत|किफायतशीर|सगळ्यात कमी|cheapest|low cost|affordable|swasta|saglyat)\b", "cheapest affordable"),
    # Most Expensive
    (r"\b(सर्वात महाग|महाग|जास्त किंमत|expensive|costly|highest price|mahag)\b", "most expensive"),
    # Cancellation
    (r"\b(रद्द|कॅनसेल|बंद करणे|थांबवणे|सबस्क्रिप्शन बंद|cancel|cancellation|stop subscription)\b", "cancel cancellation"),
    # Discount / Annual
    (r"\b(वार्षिक सूट|वार्षिक सवलत|वार्षिक डिस्काउंट|annual discount|yearly discount|annual billing discount)\b", "annual discount"),
    (r"\b(सवलत|डिस्काउंट|सूट|ऑफर|discount|concession|offer)\b", "discount annual"),
    # Support
    (r"\b(समर्थन|सपोर्ट|मदत|कस्टमर केअर|support|help|helpdesk|customer care)\b", "support"),
    # Security
    (r"\b(सुरक्षा|सिक्युरिटी|सुरक्षित|सेफ|security|secure|safe|privacy)\b", "security compliance"),
    # SLA & Uptime
    (r"\b(अपटाइम|एसटीए|uptime|sla|availability)\b", "sla uptime"),
    # Data
    (r"\b(डेटा|डेटा केंद्र|डेटा साठवण|data|data center|server)\b", "data residency"),
    # Conversational fillers
    (r"\b(hmm+|uh+|um+|ah+|oh+)\b", ""),
    # Product phonetic repairs (English / Marathi-English / STT mishearings)
    (r"\b(number|nimba|nimbas|nimble|members|member)\s*(crm|sso|vault|leads|quote|books|invoice|desk|people|recruit|payroll|chat|projects|docs|analytics|datapipe|endpoint|dashboards|boards|knowledge|platform)\b", r"nimbus \2"),
    (r"\b(number|nimble)\s*crm\b", "nimbus crm"),
    (r"\b(nimba'?s?\s*show|nimbal\s*s\s*s\s*o)\b", "nimbus sso"),
    # Overview & information intent (English, Marathi-English, Marathi)
    (r"\b(can you give me information about|give me information about|tell me about|can you tell me about|information about|info about|details about|what is|overview of)\b", "overview"),
    (r"(काय आहे|बद्दल सांगा|माहिती द्या|माहिती सांगा|kay aahe|sanga|mahiti)", "overview"),
    # Catalog
    (r"\b(कॅटलॉग|सर्व उत्पादने|सॉफ्टवेअर यादी|catalog|products list)\b", "catalog products"),
]



class MarathiVectorEmbeddingEngine(VectorEmbeddingEngine):
    """Vector embedding engine tailored for Marathi intent normalization."""

    def normalize_intent(self, text: str) -> str:
        s = text.lower()
        for pattern, replacement in SYNONYM_REPLACEMENTS:
            s = re.sub(pattern, replacement, s)
        # Cross-script transliteration mapping for Devanagari entities
        for dev_w, eng_w in DEVANAGARI_ENTITY_MAP.items():
            if dev_w in s:
                s = s.replace(dev_w, f" {eng_w} ")
        return s


class SemanticResponseCacheMarathi:
    """In-memory semantic cache with persistent JSON backing in Marathi."""

    def __init__(self, cache_file: Optional[Path] = None, threshold: float = 0.68):
        if cache_file is None:
            cache_file = (
                Path(__file__).resolve().parent
                / "nimbus-voice-agent-starter"
                / "data"
                / "semantic_cache_mr.json"
            )
        self.cache_file = cache_file
        self.threshold = threshold
        self.engine = MarathiVectorEmbeddingEngine(dim=384)
        self.entries: Dict[str, CacheEntry] = {}
        self._cached_vectors: Dict[str, np.ndarray] = {}
        self._example_vectors: Dict[str, List[np.ndarray]] = {}

        self._load_or_initialize()

    def _extract_entities(self, text: str) -> Set[str]:
        tokens = set(re.findall(r"\b[a-zA-Z]{3,}\b", text.lower()))
        # Check Devanagari entities
        devanagari_words = re.findall(r"[\u0900-\u097F]+", text)
        for dw in devanagari_words:
            if dw in DEVANAGARI_ENTITY_MAP:
                tokens.add(DEVANAGARI_ENTITY_MAP[dw])
        from semantic_cache import PRODUCT_ENTITIES, POLICY_ENTITIES
        return (tokens & PRODUCT_ENTITIES) | (tokens & POLICY_ENTITIES)

    def _load_or_initialize(self):
        # 1. Initialize pre-warmed entries
        self._initialize_prewarmed_entries()

        # 2. Merge from persistent file
        if self.cache_file.exists():
            try:
                data = json.loads(self.cache_file.read_text(encoding="utf-8"))
                raw_entries = data.get("entries", [])
                for item in raw_entries:
                    entry_id = item.get("id")
                    if entry_id and entry_id not in self.entries and "examples" in item:
                        entry = CacheEntry(**item)
                        self.entries[entry.id] = entry
                        self._cached_vectors[entry.id] = np.array(entry.embedding, dtype=np.float32)
                        self._example_vectors[entry.id] = [
                            np.array(ex_v, dtype=np.float32) for ex_v in entry.example_embeddings
                        ]
            except Exception as e:
                logger.warning(f"Failed to load semantic cache from {self.cache_file}: {e}")

        self.persist()
        logger.info(f"⚡ [SemanticCacheMarathi] Loaded {len(self.entries)} Marathi entries")

    def _initialize_prewarmed_entries(self):
        seed_data: List[Dict[str, Any]] = [
            {
                        "id": "policy_refund",
                        "canonical_query": "तुमची रिफंड पॉलिसी काय आहे?",
                        "category": "policy",
                        "required_entities": [
                                    "refund"
                        ],
                        "examples": [
                                    "तुमची रिफंड पॉलिसी काय आहे?",
                                    "रिफंडचे नियम काय आहेत?",
                                    "मला पैसे परत मिळतील का?",
                                    "रिफंड पॉलिसी सांगा",
                                    "पैसे परत मिळण्याची हमी आहे का?",
                                    "refund policy kay aahe?",
                                    "paise parat miltil ka?",
                                    "refund che rules kay ahet?"
                        ],
                        "response": "आमच्या सर्व सशुल्क प्लॅन्सवर तीस दिवसांची विनाअट मनी-बॅक गॅरंटी मिळते."
            },
            {
                        "id": "policy_trial",
                        "canonical_query": "फ्री ट्रायल उपलब्ध आहे का?",
                        "category": "policy",
                        "required_entities": [
                                    "trial"
                        ],
                        "examples": [
                                    "फ्री ट्रायल उपलब्ध आहे का?",
                                    "मी हे मोफत वापरून पाहू शकतो का?",
                                    "फ्री ट्रायल किती दिवसांचे आहे?",
                                    "ट्रायलसाठी क्रेडिट कार्ड आवश्यक आहे का?",
                                    "free trial milte ka?",
                                    "kiti divasanchi free trial aahe?",
                                    "credit card lagel ka trial sathi?"
                        ],
                        "response": "होय, सर्व सशुल्क उत्पादनांवर चौदा दिवसांची मोफत चाचणी मिळते, ज्यासाठी क्रेडिट कार्डची आवश्यकता नसते."
            },
            {
                        "id": "policy_free_trial",
                        "canonical_query": "मोफत चाचणी उपलब्ध आहे का?",
                        "category": "policy",
                        "required_entities": [
                                    "trial"
                        ],
                        "examples": [
                                    "What is your free trial policy?",
                                    "and what is your free trial policy?",
                                    "tell me about your trial periods",
                                    "free trial policy",
                                    "trial policy",
                                    "is there a free trial?",
                                    "do you offer a free trial?",
                                    "विनामूल्य चाचणी आहे का?",
                                    "मोफत चाचणी उपलब्ध आहे का?",
                                    "ट्रायल किती दिवसांची असते?",
                                    "ट्रायलसाठी क्रेडिट कार्ड लागते का?",
                                    "विनामूल्य चाचणीबद्दल सांगा",
                                    "free trial aahe ka?",
                                    "trial kiti divasanchi aste?",
                                    "credit card lagte ka?"
                        ],
                        "response": "होय, सर्व सशुल्क उत्पादनांवर चौदा दिवसांची मोफत चाचणी मिळते, ज्यासाठी क्रेडिट कार्डची आवश्यकता नसते."
            },
            {
                        "id": "company_overview",
                        "canonical_query": "निंबस काय आहे आणि कंपनी काय करते?",
                        "category": "company",
                        "required_entities": [
                                    "headquarters"
                        ],
                        "examples": [
                                    "What does Nimbus do?",
                                    "Tell me about Nimbus company",
                                    "Who is Nimbus?",
                                    "Where is Nimbus located?",
                                    "What is Nimbus?",
                                    "Tell me about Nimbus",
                                    "निंबस काय आहे?",
                                    "निंबस कंपनी काय काम करते?",
                                    "निंबस बद्दल सांगा",
                                    "निंबस कंपनीची माहिती द्या",
                                    "निंबस काय करते?",
                                    "nimbus kay aahe?",
                                    "nimbus company baddal sanga",
                                    "nimbus kay karte?"
                        ],
                        "response": "निंबस 2014 मध्ये स्थापन झालेली ऑस्टिन, टेक्सास येथील आघाडीची क्लाउड सॉफ्टवेअर कंपनी असून, जगभरातील 50,000 पेक्षा जास्त व्यवसायांना 24 क्लाउड उत्पादने पुरवते."
            },
            {
                        "id": "policy_hq",
                        "canonical_query": "निंबसचे मुख्यालय कुठे आहे?",
                        "category": "company",
                        "required_entities": [
                                    "headquarters",
                                    "location"
                        ],
                        "examples": [
                                    "निंबसचे मुख्यालय कुठे आहे?",
                                    "तुमचे मुख्य कार्यालय कुठे आहे?",
                                    "निंबसची कंपनी कुठे स्थित आहे?",
                                    "तुमचे ऑफिस कुठे आहे?",
                                    "nimbus che headquarters kuthe aahe?",
                                    "tumche office kuthe aahe?"
                        ],
                        "response": "निंबसचे मुख्यालय ऑस्टिन, टेक्सास येथे आहे आणि त्याची स्थापना 2014 मध्ये झाली होती."
            },
            {
                        "id": "policy_annual_discount",
                        "canonical_query": "वार्षिक प्लॅनवर काही सवलत आहे का?",
                        "category": "policy",
                        "required_entities": [
                                    "discount"
                        ],
                        "examples": [
                                    "वार्षिक प्लॅनवर किती डिस्काउंट आहे?",
                                    "वर्षाच्या बिलिंगवर सवलत मिळते का?",
                                    "annual discount kiti aahe?",
                                    "yearly plan var discount ahe ka?"
                        ],
                        "response": "होय, वार्षिक बिलिंग निवडल्यास तुम्हाला संपूर्ण वीस टक्के सवलत मिळते."
            },
            {
                        "id": "policy_data_residency",
                        "canonical_query": "आमचा डेटा कुठे साठवला जातो?",
                        "category": "policy",
                        "required_entities": [
                                    "data"
                        ],
                        "examples": [
                                    "What is your data residency policy?",
                                    "डेटा रेसिडेन्सी पॉलिसी काय आहे?",
                                    "data residency policy",
                                    "आमचा डेटा कुठे साठवला जातो?",
                                    "डेटा सेंटर कुठे आहेत?",
                                    "भारतात डेटा सेंटर उपलब्ध आहे का?",
                                    "आमचा डेटा कुठे ठेवला जातो?",
                                    "tell me about your data residency policy",
                                    "okay what is your data residency policy?",
                                    "data kuthe store hoto?",
                                    "data centers kuthe ahet?"
                        ],
                        "response": "तुम्ही डेटा अमेरिका, युरोप, भारत किंवा ऑस्ट्रेलियातील सुरक्षित डेटा सेंटर्समध्ये ठेवू शकता."
            },
            {
                        "id": "policy_billing",
                        "canonical_query": "तुमची बिलिंग आणि पेमेंट पॉलिसी काय आहे?",
                        "category": "policy",
                        "required_entities": [
                                    "billing"
                        ],
                        "examples": [
                                    "What is the billing policy?",
                                    "Yes, what is the billing policy?",
                                    "तुमची बिलिंग पॉलिसी काय आहे?",
                                    "पेमेंटचे कोणते पर्याय उपलब्ध आहेत?",
                                    "क्रेडिट कार्ड किंवा पेपैल चालते का?",
                                    "billing policy kay aahe?",
                                    "payment options konte ahet?",
                                    "billing policy काय आहे?",
                                    "तुमची billing policy बताएंगी?",
                                    "tumchi billing policy sanga",
                                    "billing आणि payment details"
                        ],
                        "response": "आम्ही मासिक आणि वीस टक्के सवलतीसह वार्षिक बिलिंग ऑफर करतो, ज्यामध्ये कार्ड, पेपैल आणि वायर ट्रान्सफर स्वीकारले जातात."
            },
            {
                        "id": "policy_cancellation",
                        "canonical_query": "सबस्क्रिप्शन रद्द करण्याचे नियम काय आहेत?",
                        "category": "policy",
                        "required_entities": [
                                    "cancel"
                        ],
                        "examples": [
                                    "सबस्क्रिप्शन कसे रद्द करावे?",
                                    "कॅनसेलेशन पॉलिसी काय आहे?",
                                    "मी कधीही रद्द करू शकतो का?",
                                    "subscription cancel kase karave?",
                                    "cancellation policy kay ahe?"
                        ],
                        "response": "तुम्ही कोणत्याही शुल्काशिवाय अॅडमिन डॅशबोर्डवरून तुमचा प्लॅन कधीही रद्द करू शकता."
            },
            {
                        "id": "policy_support",
                        "canonical_query": "ग्राहक समर्थन कसे उपलब्ध आहे?",
                        "category": "policy",
                        "required_entities": [
                                    "support"
                        ],
                        "examples": [
                                    "कस्टमर सपोर्ट कसा मिळेल?",
                                    "सपोर्टची वेळ काय आहे?",
                                    "customer support kase milel?",
                                    "support timing kay aahe?"
                        ],
                        "response": "आम्ही ईमेल आणि थेट चॅटद्वारे चोवीस तास सातही दिवस ग्राहक सेवा प्रदान करतो."
            },
            {
                        "id": "policy_security",
                        "canonical_query": "निंबसची सुरक्षा धोरणे काय आहेत?",
                        "category": "policy",
                        "required_entities": [
                                    "security"
                        ],
                        "examples": [
                                    "What is your security policy?",
                                    "सुरक्षा पॉलिसी काय आहे?",
                                    "सुरक्षा धोरणे काय आहेत?",
                                    "security policy",
                                    "tell me about security policy",
                                    "निंबसची सुरक्षा पॉलिसी काय आहे?",
                                    "निंबस किती सुरक्षित आहे?",
                                    "डेटा सुरक्षेची काय व्यवस्था आहे?",
                                    "security policy kay aahe?",
                                    "data security kashi ahe?"
                        ],
                        "response": "निंबस एसओसी-टू आणि आयएसओ प्रमाणित असून सर्व डेटा संपूर्ण एन्क्रिप्शनने सुरक्षित राहतो."
            },
            {
                        "id": "policy_sla",
                        "canonical_query": "तुमची अपटाईम गॅरंटी काय आहे?",
                        "category": "policy",
                        "required_entities": [
                                    "sla"
                        ],
                        "examples": [
                                    "अपटाईम गॅरंटी किती आहे?",
                                    "एसएलए पॉलिसी काय आहे?",
                                    "uptime guarantee kiti ahe?",
                                    "sla policy kay ahe?"
                        ],
                        "response": "आम्ही मानक प्लॅन्सवर नव्याण्णव पूर्णांक नऊ टक्के आणि एंटरप्राइजवर नव्याण्णव पूर्णांक नव्याण्णव टक्के अपटाईमची हमी देतो."
            },
            {
                        "id": "comp_cheapest_single",
                        "canonical_query": "निंबसचे सर्वात स्वस्त प्रॉडक्ट कोणते आहे?",
                        "category": "comparison",
                        "required_entities": [
                                    "cheapest"
                        ],
                        "examples": [
                                    "निंबसचे सर्वात स्वस्त प्रॉडक्ट कोणते आहे?",
                                    "सर्वात स्वस्त प्रॉडक्ट कोणते आहे?",
                                    "सगळ्यात स्वस्त प्रॉडक्ट कोणते आहे?",
                                    "निंबसचे सर्वात कमी किमतीचे टूल कोणते आहे?",
                                    "सगळ्यात कमी किमतीचे प्रॉडक्ट कोणते आहे?",
                                    "sarvat swasta product konte ahe?",
                                    "saglyat swasta product konte ahe?",
                                    "lowest price product konte?"
                        ],
                        "response": "आमचे सर्वात स्वस्त सशुल्क उत्पादन निंबस डॉक्स आहे, जे प्रति वापरकर्ता प्रति महिना आठ डॉलर्सपासून सुरू होते. तसेच सर्व प्रॉडक्ट्समध्ये विनामूल्य बेसिक प्लॅन उपलब्ध आहे."
            },
            {
                        "id": "comp_cheapest_plural",
                        "canonical_query": "निंबसची तीन सर्वात स्वस्त प्रॉडक्ट्स कोणती आहेत?",
                        "category": "comparison",
                        "required_entities": [
                                    "cheapest"
                        ],
                        "examples": [
                                    "निंबसची तीन सर्वात स्वस्त प्रॉडक्ट्स कोणती आहेत?",
                                    "तीन सर्वात स्वस्त प्रॉडक्ट्स कोणती आहेत?",
                                    "तुमचे सगळ्यात तीन स्वस्त प्रॉडक्ट कोणते आहेत?",
                                    "आणि तुमचे सगळ्यात तीन स्वस्त प्रॉडक्ट कोणते आहेत?",
                                    "सगळ्यात तीन स्वस्त प्रॉडक्ट कोणते आहेत?",
                                    "सगळ्यात स्वस्त प्रॉडक्ट कोणते आहेत?",
                                    "सगळ्यात स्वस्त तीन प्रॉडक्ट्स कोणती आहेत?",
                                    "सर्वात कमी किमतीचे प्लॅन्स कोणते आहेत?",
                                    "कमी किमतीचे तीन प्रॉडक्ट्स कोणती आहेत?",
                                    "सर्वोत स्वस्त प्रॉडक्ट्स कोणते आहेत?",
                                    "teen sarvat swasta products konte ahet?",
                                    "saglyat teen swasta products konte?",
                                    "saglyat swasta product konte?",
                                    "top three cheapest products in nimbus?",
                                    "cheapest 3 products"
                        ],
                        "response": "आमची तीन सर्वात स्वस्त उत्पादने म्हणजे निंबस डॉक्स आठ डॉलर्स, तसेच निंबस इनव्हॉइस, निंबस पीपल आणि निंबस प्रोजेक्ट्स प्रत्येकी दहा डॉलर्स प्रति महिना आहेत. याव्यतिरिक्त सर्व प्रॉडक्ट्समध्ये मोफत प्लॅनही उपलब्ध आहे."
            },
            {
                        "id": "comp_expensive_single",
                        "canonical_query": "निंबसचे सर्वात महाग प्रॉडक्ट कोणते आहे?",
                        "category": "comparison",
                        "required_entities": [
                                    "expensive"
                        ],
                        "examples": [
                                    "सर्वात महाग प्रॉडक्ट कोणते आहे?",
                                    "sarvat mahag product konte ahe?"
                        ],
                        "response": "आमची सर्वात महाग स्टार्टर उत्पादने निंबस लीड्स आणि निंबस डेटापाइप आहेत, जी पंचवीस डॉलर्स प्रति वापरकर्ता प्रति महिना पासून सुरू होतात."
            },
            {
                        "id": "comp_expensive_plural",
                        "canonical_query": "निंबसची सर्वात महाग प्रॉडक्ट्स कोणती आहेत?",
                        "category": "comparison",
                        "required_entities": [
                                    "expensive"
                        ],
                        "examples": [
                                    "सर्वात महाग प्रॉडक्ट्स कोणती आहेत?",
                                    "sarvat mahag products konte ahet?"
                        ],
                        "response": "आमची सर्वोच्च किमतीची उत्पादने निंबस लीड्स, डेटापाइप, साइट्स आणि रिक्रूट आहेत, जी पंचवीस डॉलर्स प्रति वापरकर्ता मासिक पासून सुरू होतात."
            },
            {
                        "id": "comp_free_tier",
                        "canonical_query": "निंबस फ्री टियर ऑफर करते का?",
                        "category": "comparison",
                        "required_entities": [
                                    "free"
                        ],
                        "examples": [
                                    "काही फ्री प्लॅन आहे का?",
                                    "फ्री टियर मिळते का?",
                                    "free plan ahe ka?",
                                    "free tier milte ka?"
                        ],
                        "response": "होय, सर्व चोवीस निंबस उत्पादनांमध्ये कायमस्वरूपी मोफत टियर आणि सशुल्क प्लॅन्सवर चौदा दिवसांची मोफत चाचणी समाविष्ट आहे."
            },
            {
                        "id": "comp_catalog_overview",
                        "canonical_query": "निंबस कोणती प्रॉडक्ट्स ऑफर करते?",
                        "category": "comparison",
                        "required_entities": [
                                    "catalog"
                        ],
                        "examples": [
                                    "निंबसकडे कोणते सॉफ्टवेअर आहेत?",
                                    "तुमच्या कॅटलॉगमध्ये काय आहे?",
                                    "nimbus kade konte products ahet?",
                                    "catalog madhe kay ahe?"
                        ],
                        "response": "निंबस चोवीस क्लाउड अॅप्लिकेशन्स ऑफर करते, ज्यामध्ये सेल्स, फायनान्स, एचआर, सपोर्ट, प्रोजेक्ट्स आणि अॅनालिटिक्स टूल्स समाविष्ट आहेत."
            },
            {
                        "id": "info_crm",
                        "canonical_query": "निंबस सीआरएम काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "crm"
                        ],
                        "examples": [
                                    "निंबस सीआरएम काय आहे?",
                                    "सीआरएम बद्दल सांगा",
                                    "nimbus crm kay ahe?",
                                    "crm mahiti sanga",
                                    "Can you give me information about Nimbus CRM?",
                                    "Can you tell me about Nimbus CRM?",
                                    "Tell me about Nimbus CRM",
                                    "What is Nimbus CRM?",
                                    "What does Nimbus CRM do?",
                                    "Tell me about CRM",
                                    "Give me information about Nimbus CRM",
                                    "Can you give me information about Nimble CRM?",
                                    "Can you tell me about Nimble CRM?",
                                    "Tell me about Nimble CRM"
                        ],
                        "response": "निंबस सीआरएम ग्राहक डेटा एकत्रित करते, विक्री पाइपलाइन ट्रॅक करते आणि व्यवहार जलद पूर्ण करण्यास मदत करते."
            },
            {
                        "id": "info_leads",
                        "canonical_query": "निंबस लीड्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "leads"
                        ],
                        "examples": [
                                    "निंबस लीड्स काय आहे?",
                                    "लीड्स टूल बद्दल सांगा",
                                    "nimbus leads kay ahe?",
                                    "Can you give me information about Nimbus Leads?",
                                    "Can you tell me about Nimbus Leads?",
                                    "Tell me about Nimbus Leads",
                                    "What is Nimbus Leads?",
                                    "What does Nimbus Leads do?",
                                    "Tell me about Leads",
                                    "Give me information about Nimbus Leads"
                        ],
                        "response": "निंबस लीड्स मल्टी-चॅनल आउटरीच, ईमेल सीक्वेन्स आणि इनबिल्ट पॉवर डायलरद्वारे आउटबाउंड सेल्स स्वयंचलित करते."
            },
            {
                        "id": "info_quote",
                        "canonical_query": "निंबस कोट काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "quote"
                        ],
                        "examples": [
                                    "निंबस कोट काय आहे?",
                                    "कोटेशन टूल बद्दल सांगा",
                                    "nimbus quote kay ahe?",
                                    "Can you give me information about Nimbus Quote?",
                                    "Can you tell me about Nimbus Quote?",
                                    "Tell me about Nimbus Quote",
                                    "What is Nimbus Quote?",
                                    "What does Nimbus Quote do?",
                                    "Tell me about Quote",
                                    "Give me information about Nimbus Quote"
                        ],
                        "response": "निंबस कोट स्वयंचलित प्रपोजल्स, ई-स्वाक्षरी आणि डायनॅमिक सवलत मंजुरीसह कोटेशन प्रक्रिया वेगवान बनवते."
            },
            {
                        "id": "info_campaigns",
                        "canonical_query": "निंबस कॅम्पेन्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "campaigns"
                        ],
                        "examples": [
                                    "निंबस कॅम्पेन्स काय आहे?",
                                    "ईमेल मार्केटिंग टूल काय आहे?",
                                    "nimbus campaigns kay ahe?",
                                    "Can you give me information about Nimbus Campaigns?",
                                    "Can you tell me about Nimbus Campaigns?",
                                    "Tell me about Nimbus Campaigns",
                                    "What is Nimbus Campaigns?",
                                    "What does Nimbus Campaigns do?",
                                    "Tell me about Campaigns",
                                    "Give me information about Nimbus Campaigns"
                        ],
                        "response": "निंबस कॅम्पेन्स हे एक ईमेल मार्केटिंग प्लॅटफॉर्म आहे जे ड्रॅग-अँड-ड्रॉप बिल्डर आणि स्वयंचलित ड्रिप सीक्वेन्स प्रदान करते."
            },
            {
                        "id": "info_social",
                        "canonical_query": "निंबस सोशल काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "social"
                        ],
                        "examples": [
                                    "निंबस सोशल काय आहे?",
                                    "सोशल मीडिया शेड्यूलर काय आहे?",
                                    "nimbus social kay ahe?",
                                    "Can you give me information about Nimbus Social?",
                                    "Can you tell me about Nimbus Social?",
                                    "Tell me about Nimbus Social",
                                    "What is Nimbus Social?",
                                    "What does Nimbus Social do?",
                                    "Tell me about Social",
                                    "Give me information about Nimbus Social"
                        ],
                        "response": "निंबस सोशल तुम्हाला अनेक प्लॅटफॉर्म्सवर सोशल मीडिया पोस्ट्स शेड्यूल करण्याची आणि अॅनालिटिक्स पाहण्याची सुविधा देते."
            },
            {
                        "id": "info_sites",
                        "canonical_query": "निंबस साईट्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "sites"
                        ],
                        "examples": [
                                    "निंबस साईट्स काय आहे?",
                                    "वेबसाइट बिल्डर बद्दल सांगा",
                                    "nimbus sites kay ahe?",
                                    "Can you give me information about Nimbus Sites?",
                                    "Can you tell me about Nimbus Sites?",
                                    "Tell me about Nimbus Sites",
                                    "What is Nimbus Sites?",
                                    "What does Nimbus Sites do?",
                                    "Tell me about Sites",
                                    "Give me information about Nimbus Sites"
                        ],
                        "response": "निंबस साईट्स विना कोडिंग व्हिज्युअल लँडिंग पेज बिल्डर, होस्टिंग आणि एबी टेस्टिंग प्रदान करते."
            },
            {
                        "id": "info_books",
                        "canonical_query": "निंबस बुक्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "books"
                        ],
                        "examples": [
                                    "निंबस बुक्स काय आहे?",
                                    "अकाउंटिंग सॉफ्टवेअर काय आहे?",
                                    "nimbus books kay ahe?",
                                    "Can you give me information about Nimbus Books?",
                                    "Can you tell me about Nimbus Books?",
                                    "Tell me about Nimbus Books",
                                    "What is Nimbus Books?",
                                    "What does Nimbus Books do?",
                                    "Tell me about Books",
                                    "Give me information about Nimbus Books"
                        ],
                        "response": "निंबस बुक्स बँक रिकॉन्सिलिएशन, आर्थिक स्टेटमेंट्स आणि बहु-चलन समर्थनासह व्यवसाय अकाउंटिंग हाताळते."
            },
            {
                        "id": "info_invoice",
                        "canonical_query": "निंबस इनव्हॉइस काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "invoice"
                        ],
                        "examples": [
                                    "निंबस इनव्हॉइस काय आहे?",
                                    "इनव्हॉइसिंग टूल बद्दल सांगा",
                                    "nimbus invoice kay ahe?",
                                    "Can you give me information about Nimbus Invoice?",
                                    "Can you tell me about Nimbus Invoice?",
                                    "Tell me about Nimbus Invoice",
                                    "What is Nimbus Invoice?",
                                    "What does Nimbus Invoice do?",
                                    "Tell me about Invoice",
                                    "Give me information about Nimbus Invoice"
                        ],
                        "response": "निंबस इनव्हॉइस व्यावसायिक इनव्हॉइस तयार करते, नियमित बिलिंग स्वयंचलित करते आणि ऑनलाइन पेमेंट्स स्वीकारते."
            },
            {
                        "id": "info_expense",
                        "canonical_query": "निंबस एक्सपेंस काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "expense"
                        ],
                        "examples": [
                                    "निंबस एक्सपेंस काय आहे?",
                                    "खर्च मॅनेजमेंट टूल काय आहे?",
                                    "nimbus expense kay ahe?",
                                    "Can you give me information about Nimbus Expense?",
                                    "Can you tell me about Nimbus Expense?",
                                    "Tell me about Nimbus Expense",
                                    "What is Nimbus Expense?",
                                    "What does Nimbus Expense do?",
                                    "Tell me about Expense",
                                    "Give me information about Nimbus Expense"
                        ],
                        "response": "निंबस एक्सपेंस स्मार्ट पावती स्कॅनिंग, मंजुरी वर्कफ्लो आणि कर्मचाऱ्यांच्या खर्चाची परतफेड सुलभ करते."
            },
            {
                        "id": "info_people",
                        "canonical_query": "निंबस पीपल काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "people"
                        ],
                        "examples": [
                                    "निंबस पीपल काय आहे?",
                                    "एचआर टूल काय आहे?",
                                    "nimbus people kay ahe?",
                                    "Can you give me information about Nimbus People?",
                                    "Can you tell me about Nimbus People?",
                                    "Tell me about Nimbus People",
                                    "What is Nimbus People?",
                                    "What does Nimbus People do?",
                                    "Tell me about People",
                                    "Give me information about Nimbus People"
                        ],
                        "response": "निंबस पीपल ही एक केंद्रीकृत एचआर प्रणाली आहे जी कर्मचारी ऑनबोर्डिंग, सुट्टी ट्रॅकिंग आणि ऑर्ग चार्ट्स व्यवस्थापित करते."
            },
            {
                        "id": "info_recruit",
                        "canonical_query": "निंबस रिक्रूट काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "recruit"
                        ],
                        "examples": [
                                    "निंबस रिक्रूट काय आहे?",
                                    "भरती प्रक्रिया टूल काय आहे?",
                                    "nimbus recruit kay ahe?",
                                    "Can you give me information about Nimbus Recruit?",
                                    "Can you tell me about Nimbus Recruit?",
                                    "Tell me about Nimbus Recruit",
                                    "What is Nimbus Recruit?",
                                    "What does Nimbus Recruit do?",
                                    "Tell me about Recruit",
                                    "Give me information about Nimbus Recruit"
                        ],
                        "response": "निंबस रिक्रूट उमेदवार पाइपलाइन, जॉब पोस्टिंग, रेझ्युमे पार्सिंग आणि मुलाखत शेड्यूलिंगसह भरती सुलभ करते."
            },
            {
                        "id": "info_payroll",
                        "canonical_query": "निंबस पेरोल काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "payroll"
                        ],
                        "examples": [
                                    "निंबस पेरोल काय आहे?",
                                    "पगार व्यवस्थापन टूल काय आहे?",
                                    "nimbus payroll kay ahe?",
                                    "Can you give me information about Nimbus Payroll?",
                                    "Can you tell me about Nimbus Payroll?",
                                    "Tell me about Nimbus Payroll",
                                    "What is Nimbus Payroll?",
                                    "What does Nimbus Payroll do?",
                                    "Tell me about Payroll",
                                    "Give me information about Nimbus Payroll"
                        ],
                        "response": "निंबस पेरोल थेट बँक डिपॉझिट, स्वयंचलित कर फाइलिंग आणि कंत्राटदार पेमेंट्स संपूर्ण नियमांचे पालन करून हाताळते."
            },
            {
                        "id": "info_desk",
                        "canonical_query": "निंबस डेस्क काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "desk"
                        ],
                        "examples": [
                                    "निंबस डेस्क काय आहे?",
                                    "तिकिटिंग सिस्टीम काय आहे?",
                                    "nimbus desk kay ahe?",
                                    "Can you give me information about Nimbus Desk?",
                                    "Can you tell me about Nimbus Desk?",
                                    "Tell me about Nimbus Desk",
                                    "What is Nimbus Desk?",
                                    "What does Nimbus Desk do?",
                                    "Tell me about Desk",
                                    "Give me information about Nimbus Desk"
                        ],
                        "response": "निंबस डेस्क हा एक ग्राहक समर्थन हेल्पडेस्क आहे ज्यामध्ये सामायिक तिकीट इनबॉक्स, एसएलए ट्रॅकिंग आणि इंटेलिजंट रूटिंग समाविष्ट आहे."
            },
            {
                        "id": "info_chat",
                        "canonical_query": "निंबस चॅट काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "chat"
                        ],
                        "examples": [
                                    "निंबस चॅट काय आहे?",
                                    "लाइव्ह चॅट टूल काय आहे?",
                                    "nimbus chat kay ahe?",
                                    "Can you give me information about Nimbus Chat?",
                                    "Can you tell me about Nimbus Chat?",
                                    "Tell me about Nimbus Chat",
                                    "What is Nimbus Chat?",
                                    "What does Nimbus Chat do?",
                                    "Tell me about Chat",
                                    "Give me information about Nimbus Chat"
                        ],
                        "response": "निंबस चॅट वेबसाइट थेट चॅट आणि एआय बॉट्सद्वारे अभ्यागतांना २४ तास त्वरित समर्थन प्रदान करते."
            },
            {
                        "id": "info_knowledge",
                        "canonical_query": "निंबस नॉलेज काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "knowledge"
                        ],
                        "examples": [
                                    "निंबस नॉलेज काय आहे?",
                                    "नॉलेज बेस टूल काय आहे?",
                                    "nimbus knowledge kay ahe?",
                                    "Can you give me information about Nimbus Knowledge?",
                                    "Can you tell me about Nimbus Knowledge?",
                                    "Tell me about Nimbus Knowledge",
                                    "What is Nimbus Knowledge?",
                                    "What does Nimbus Knowledge do?",
                                    "Tell me about Knowledge",
                                    "Give me information about Nimbus Knowledge"
                        ],
                        "response": "निंबस नॉलेज तुम्हाला शोधण्यायोग्य सेल्फ-सर्व्हिस मदत केंद्र आणि ग्राहक नॉलेज बेस तयार करण्यास मदत करते."
            },
            {
                        "id": "info_projects",
                        "canonical_query": "निंबस प्रोजेक्ट्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "projects"
                        ],
                        "examples": [
                                    "निंबस प्रोजेक्ट्स काय आहे?",
                                    "प्रोजेक्ट मॅनेजमेंट टूल काय आहे?",
                                    "nimbus projects kay ahe?",
                                    "Can you give me information about Nimbus Projects?",
                                    "Can you tell me about Nimbus Projects?",
                                    "Tell me about Nimbus Projects",
                                    "What is Nimbus Projects?",
                                    "What does Nimbus Projects do?",
                                    "Tell me about Projects",
                                    "Give me information about Nimbus Projects"
                        ],
                        "response": "निंबस प्रोजेक्ट्स टास्क ट्रॅकिंग, गँट चार्ट्स, स्प्रिंट प्लॅनिंग आणि टीम वर्कलोड मॅनेजमेंटची सुविधा देते."
            },
            {
                        "id": "info_docs",
                        "canonical_query": "निंबस डॉक्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "docs"
                        ],
                        "examples": [
                                    "निंबस डॉक्स काय आहे?",
                                    "डॉक्युमेंट टूल काय आहे?",
                                    "nimbus docs kay ahe?",
                                    "Can you give me information about Nimbus Docs?",
                                    "Can you tell me about Nimbus Docs?",
                                    "Tell me about Nimbus Docs",
                                    "What is Nimbus Docs?",
                                    "What does Nimbus Docs do?",
                                    "Tell me about Docs",
                                    "Give me information about Nimbus Docs"
                        ],
                        "response": "निंबस डॉक्स टीम डॉक्युमेंटेशन आणि कंपनी विकीसाठी रिअल-टाइम संपादन कार्यक्षेत्र प्रदान करते."
            },
            {
                        "id": "info_boards",
                        "canonical_query": "निंबस बोर्ड्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "boards"
                        ],
                        "examples": [
                                    "निंबस बोर्ड्स काय आहे?",
                                    "कानबान बोर्ड काय आहे?",
                                    "nimbus boards kay ahe?",
                                    "Can you give me information about Nimbus Boards?",
                                    "Can you tell me about Nimbus Boards?",
                                    "Tell me about Nimbus Boards",
                                    "What is Nimbus Boards?",
                                    "What does Nimbus Boards do?",
                                    "Tell me about Boards",
                                    "Give me information about Nimbus Boards"
                        ],
                        "response": "निंबस बोर्ड्स अजाइल कानबान स्प्रिंट बोर्ड्स आणि डिजिटल व्हाइटबोर्ड्स एकत्र आणते."
            },
            {
                        "id": "info_analytics",
                        "canonical_query": "निंबस अॅनालिटिक्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "analytics"
                        ],
                        "examples": [
                                    "निंबस अॅनालिटिक्स काय आहे?",
                                    "बीआय रिपोर्टिंग टूल काय आहे?",
                                    "nimbus analytics kay ahe?",
                                    "Can you give me information about Nimbus Analytics?",
                                    "Can you tell me about Nimbus Analytics?",
                                    "Tell me about Nimbus Analytics",
                                    "What is Nimbus Analytics?",
                                    "What does Nimbus Analytics do?",
                                    "Tell me about Analytics",
                                    "Give me information about Nimbus Analytics"
                        ],
                        "response": "निंबस अॅनालिटिक्स हे सेल्फ-सर्व्ह बीआय टूल आहे, जे कोडिंगशिवाय व्हिज्युअल रिपोर्ट्स आणि इनसाइट्स तयार करते."
            },
            {
                        "id": "info_dashboards",
                        "canonical_query": "निंबस डॅशबोर्ड्स काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "dashboards"
                        ],
                        "examples": [
                                    "निंबस डॅशबोर्ड्स काय आहे?",
                                    "लाईव्ह डॅशबोर्ड काय आहे?",
                                    "nimbus dashboards kay ahe?",
                                    "Can you give me information about Nimbus Dashboards?",
                                    "Can you tell me about Nimbus Dashboards?",
                                    "Tell me about Nimbus Dashboards",
                                    "What is Nimbus Dashboards?",
                                    "What does Nimbus Dashboards do?",
                                    "Tell me about Dashboards",
                                    "Give me information about Nimbus Dashboards"
                        ],
                        "response": "निंबस डॅशबोर्ड्स रिअल-टाइम ऑपरेशनल मेट्रिक्स, टीम केपीआय आणि थेट स्टेटस मॉनिटर्स दाखवते."
            },
            {
                        "id": "info_datapipe",
                        "canonical_query": "निंबस डेटापाइप काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "datapipe"
                        ],
                        "examples": [
                                    "निंबस डेटापाइप काय आहे?",
                                    "ईटीएल डेटा सिंक टूल काय आहे?",
                                    "nimbus datapipe kay ahe?",
                                    "Can you give me information about Nimbus Datapipe?",
                                    "Can you tell me about Nimbus Datapipe?",
                                    "Tell me about Nimbus Datapipe",
                                    "What is Nimbus Datapipe?",
                                    "What does Nimbus Datapipe do?",
                                    "Tell me about Datapipe",
                                    "Give me information about Nimbus Datapipe"
                        ],
                        "response": "निंबस डेटापाइप नो-कोड ईटीएल प्लॅटफॉर्म आहे जे क्लाउड अॅप्स आणि डेटा वेअरहाऊस एकत्रित करते."
            },
            {
                        "id": "info_vault",
                        "canonical_query": "निंबस व्हॉल्ट काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "vault"
                        ],
                        "examples": [
                                    "निंबस व्हॉल्ट काय आहे?",
                                    "पासवर्ड मॅनेजर काय आहे?",
                                    "nimbus vault kay ahe?",
                                    "Can you give me information about Nimbus Vault?",
                                    "Can you tell me about Nimbus Vault?",
                                    "Tell me about Nimbus Vault",
                                    "What is Nimbus Vault?",
                                    "What does Nimbus Vault do?",
                                    "Tell me about Vault",
                                    "Give me information about Nimbus Vault"
                        ],
                        "response": "निंबस व्हॉल्ट एईएस-256 एन्क्रिप्शनसह पासवर्ड्स, एपीआय कीज आणि गुपिते सुरक्षितपणे व्यवस्थापित करते."
            },
            {
                        "id": "info_sso",
                        "canonical_query": "निंबस एसएसओ काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "sso"
                        ],
                        "examples": [
                                    "What is Nimbus SSO?",
                                    "Tell me about Nimbus SSO",
                                    "Can you give information about Nimbus SSO?",
                                    "nimbal s s o can you give information about the product?",
                                    "what is nimba's show?",
                                    "nimbus sso",
                                    "single sign on",
                                    "sso बद्दल सांगा",
                                    "निंबस एसएसओ काय आहे?",
                                    "सिंगल साइन ऑन काय आहे?",
                                    "nimbus sso kay ahe?",
                                    "Can you give me information about Nimbus SSO?",
                                    "Can you tell me about Nimbus SSO?",
                                    "What does Nimbus SSO do?",
                                    "Tell me about SSO",
                                    "Give me information about Nimbus SSO",
                                    "Can you give me information about Nimble SSO?",
                                    "Nimbal S S O Can you give information about the product?",
                                    "What is Nimba's show?"
                        ],
                        "response": "निंबस एसएसओ एंटरप्राइज सिंगल साइन-ऑन, मल्टी-फॅक्टर ऑथेंटिकेशन आणि सुरक्षित ओळख व्यवस्थापन देते."
            },

            {
                        "id": "info_endpoint",
                        "canonical_query": "निंबस एंडपॉइंट काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "endpoint"
                        ],
                        "examples": [
                                    "निंबस एंडपॉइंट काय आहे?",
                                    "डिव्हाइस मॅनेजमेंट काय आहे?",
                                    "nimbus endpoint kay ahe?",
                                    "Can you give me information about Nimbus Endpoint?",
                                    "Can you tell me about Nimbus Endpoint?",
                                    "Tell me about Nimbus Endpoint",
                                    "What is Nimbus Endpoint?",
                                    "What does Nimbus Endpoint do?",
                                    "Tell me about Endpoint",
                                    "Give me information about Nimbus Endpoint"
                        ],
                        "response": "निंबस एंडपॉइंट कंपनीचे लॅपटॉप आणि मोबाईल डिव्हाइसेस अँटीव्हायरस आणि रिमोट वाइपसह सुरक्षित करते."
            },
            {
                        "id": "pricing_crm",
                        "canonical_query": "निंबस सीआरएम ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "crm",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस सीआरएम ची किंमत काय आहे?",
                                    "सीआरएमचे प्लॅन्स कितीचे आहेत?",
                                    "nimbus crm chi kimat kay ahe?",
                                    "crm pricing sanga",
                                    "How much does Nimbus CRM cost?",
                                    "What is the price of Nimbus CRM?",
                                    "Nimbus CRM pricing",
                                    "What are the CRM plans?",
                                    "Tell me about CRM pricing",
                                    "How much is CRM?",
                                    "How much does Nimble CRM cost?",
                                    "Nimble CRM pricing"
                        ],
                        "response": "निंबस सीआरएम पंधरा डॉलर्स मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पंचेचाळीस डॉलर्सपासून सुरू होते, सोबत फ्री टियरही आहे."
            },
            {
                        "id": "pricing_leads",
                        "canonical_query": "निंबस लीड्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "leads",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस लीड्स ची किंमत काय आहे?",
                                    "nimbus leads chi kimat kay ahe?",
                                    "How much does Nimbus Leads cost?",
                                    "What is the price of Nimbus Leads?",
                                    "Nimbus Leads pricing",
                                    "What are the Leads plans?",
                                    "Tell me about Leads pricing",
                                    "How much is Leads?"
                        ],
                        "response": "निंबस लीड्स पंचवीस डॉलर्स प्रति वापरकर्ता मासिक, वीस डॉलर्स वार्षिक आणि प्रोफेशनलवर पासष्ट डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_quote",
                        "canonical_query": "निंबस कोट ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "quote",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस कोट ची किंमत काय आहे?",
                                    "nimbus quote price kay ahe?",
                                    "How much does Nimbus Quote cost?",
                                    "What is the price of Nimbus Quote?",
                                    "Nimbus Quote pricing",
                                    "What are the Quote plans?",
                                    "Tell me about Quote pricing",
                                    "How much is Quote?"
                        ],
                        "response": "निंबस कोट वीस डॉलर्स प्रति वापरकर्ता मासिक, सोळा डॉलर्स वार्षिक आणि प्रोफेशनलवर पन्नास डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_campaigns",
                        "canonical_query": "निंबस कॅम्पेन्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "campaigns",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस कॅम्पेन्स ची किंमत काय आहे?",
                                    "nimbus campaigns price?",
                                    "How much does Nimbus Campaigns cost?",
                                    "What is the price of Nimbus Campaigns?",
                                    "Nimbus Campaigns pricing",
                                    "What are the Campaigns plans?",
                                    "Tell me about Campaigns pricing",
                                    "How much is Campaigns?"
                        ],
                        "response": "निंबस कॅम्पेन्स पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पंचेचाळीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_social",
                        "canonical_query": "निंबस सोशल ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "social",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस सोशल ची किंमत काय आहे?",
                                    "nimbus social cost?",
                                    "How much does Nimbus Social cost?",
                                    "What is the price of Nimbus Social?",
                                    "Nimbus Social pricing",
                                    "What are the Social plans?",
                                    "Tell me about Social pricing",
                                    "How much is Social?"
                        ],
                        "response": "निंबस सोशल वीस डॉलर्स प्रति वापरकर्ता मासिक, सोळा डॉलर्स वार्षिक आणि प्रोफेशनलवर पन्नास डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_sites",
                        "canonical_query": "निंबस साईट्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "sites",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस साईट्स ची किंमत काय आहे?",
                                    "nimbus sites cost?",
                                    "How much does Nimbus Sites cost?",
                                    "What is the price of Nimbus Sites?",
                                    "Nimbus Sites pricing",
                                    "What are the Sites plans?",
                                    "Tell me about Sites pricing",
                                    "How much is Sites?"
                        ],
                        "response": "निंबस साईट्स पंचवीस डॉलर्स प्रति वापरकर्ता मासिक, वीस डॉलर्स वार्षिक आणि प्रोफेशनलवर साठ डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_books",
                        "canonical_query": "निंबस बुक्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "books",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस बुक्स ची किंमत काय आहे?",
                                    "nimbus books price?",
                                    "How much does Nimbus Books cost?",
                                    "What is the price of Nimbus Books?",
                                    "Nimbus Books pricing",
                                    "What are the Books plans?",
                                    "Tell me about Books pricing",
                                    "How much is Books?"
                        ],
                        "response": "निंबस बुक्स पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर चाळीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_invoice",
                        "canonical_query": "निंबस इनव्हॉइस ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "invoice",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस इनव्हॉइस ची किंमत काय आहे?",
                                    "nimbus invoice price?",
                                    "How much does Nimbus Invoice cost?",
                                    "What is the price of Nimbus Invoice?",
                                    "Nimbus Invoice pricing",
                                    "What are the Invoice plans?",
                                    "Tell me about Invoice pricing",
                                    "How much is Invoice?"
                        ],
                        "response": "निंबस इनव्हॉइस दहा डॉलर्स प्रति वापरकर्ता मासिक, आठ डॉलर्स वार्षिक आणि प्रोफेशनलवर तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_expense",
                        "canonical_query": "निंबस एक्सपेंस ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "expense",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एक्सपेंस ची किंमत काय आहे?",
                                    "nimbus expense price?",
                                    "How much does Nimbus Expense cost?",
                                    "What is the price of Nimbus Expense?",
                                    "Nimbus Expense pricing",
                                    "What are the Expense plans?",
                                    "Tell me about Expense pricing",
                                    "How much is Expense?"
                        ],
                        "response": "निंबस एक्सपेंस पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पस्तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_people",
                        "canonical_query": "निंबस पीपल ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "people",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस पीपल ची किंमत काय आहे?",
                                    "nimbus people price?",
                                    "How much does Nimbus People cost?",
                                    "What is the price of Nimbus People?",
                                    "Nimbus People pricing",
                                    "What are the People plans?",
                                    "Tell me about People pricing",
                                    "How much is People?"
                        ],
                        "response": "निंबस पीपल दहा डॉलर्स प्रति वापरकर्ता मासिक, आठ डॉलर्स वार्षिक आणि प्रोफेशनलवर तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_recruit",
                        "canonical_query": "निंबस रिक्रूट ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "recruit",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस रिक्रूट ची किंमत काय आहे?",
                                    "nimbus recruit price?",
                                    "How much does Nimbus Recruit cost?",
                                    "What is the price of Nimbus Recruit?",
                                    "Nimbus Recruit pricing",
                                    "What are the Recruit plans?",
                                    "Tell me about Recruit pricing",
                                    "How much is Recruit?"
                        ],
                        "response": "निंबस रिक्रूट पंचवीस डॉलर्स प्रति वापरकर्ता मासिक, वीस डॉलर्स वार्षिक आणि प्रोफेशनलवर साठ डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_payroll",
                        "canonical_query": "निंबस पेरोल ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "payroll",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस पेरोल ची किंमत काय आहे?",
                                    "nimbus payroll price?",
                                    "How much does Nimbus Payroll cost?",
                                    "What is the price of Nimbus Payroll?",
                                    "Nimbus Payroll pricing",
                                    "What are the Payroll plans?",
                                    "Tell me about Payroll pricing",
                                    "How much is Payroll?"
                        ],
                        "response": "निंबस पेरोल वीस डॉलर्स प्रति वापरकर्ता मासिक, सोळा डॉलर्स वार्षिक आणि प्रोफेशनलवर पन्नास डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_desk",
                        "canonical_query": "निंबस डेस्क ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "desk",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डेस्क ची किंमत काय आहे?",
                                    "nimbus desk price?",
                                    "How much does Nimbus Desk cost?",
                                    "What is the price of Nimbus Desk?",
                                    "Nimbus Desk pricing",
                                    "What are the Desk plans?",
                                    "Tell me about Desk pricing",
                                    "How much is Desk?"
                        ],
                        "response": "निंबस डेस्क वीस डॉलर्स प्रति वापरकर्ता मासिक, सोळा डॉलर्स वार्षिक आणि प्रोफेशनलवर पन्नास डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_chat",
                        "canonical_query": "निंबस चॅट ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "chat",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस चॅट ची किंमत काय आहे?",
                                    "nimbus chat price?",
                                    "How much does Nimbus Chat cost?",
                                    "What is the price of Nimbus Chat?",
                                    "Nimbus Chat pricing",
                                    "What are the Chat plans?",
                                    "Tell me about Chat pricing",
                                    "How much is Chat?"
                        ],
                        "response": "निंबस चॅट पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पंचेचाळीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_knowledge",
                        "canonical_query": "निंबस नॉलेज ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "knowledge",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस नॉलेज ची किंमत काय आहे?",
                                    "nimbus knowledge price?",
                                    "How much does Nimbus Knowledge cost?",
                                    "What is the price of Nimbus Knowledge?",
                                    "Nimbus Knowledge pricing",
                                    "What are the Knowledge plans?",
                                    "Tell me about Knowledge pricing",
                                    "How much is Knowledge?"
                        ],
                        "response": "निंबस नॉलेज पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पस्तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_projects",
                        "canonical_query": "निंबस प्रोजेक्ट्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "projects",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस प्रोजेक्ट्स ची किंमत काय आहे?",
                                    "nimbus projects price?",
                                    "How much does Nimbus Projects cost?",
                                    "What is the price of Nimbus Projects?",
                                    "Nimbus Projects pricing",
                                    "What are the Projects plans?",
                                    "Tell me about Projects pricing",
                                    "How much is Projects?"
                        ],
                        "response": "निंबस प्रोजेक्ट्स दहा डॉलर्स प्रति वापरकर्ता मासिक, आठ डॉलर्स वार्षिक आणि प्रोफेशनलवर तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_docs",
                        "canonical_query": "निंबस डॉक्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "docs",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डॉक्स ची किंमत काय आहे?",
                                    "nimbus docs price?",
                                    "How much does Nimbus Docs cost?",
                                    "What is the price of Nimbus Docs?",
                                    "Nimbus Docs pricing",
                                    "What are the Docs plans?",
                                    "Tell me about Docs pricing",
                                    "How much is Docs?"
                        ],
                        "response": "निंबस डॉक्स आठ डॉलर्स प्रति वापरकर्ता मासिक, सहा पूर्णांक चाळीस वार्षिक आणि प्रोफेशनलवर पंधरा डॉलर्सपासून सुरू होते, सोबत फ्री टियरही आहे."
            },
            {
                        "id": "pricing_boards",
                        "canonical_query": "निंबस बोर्ड्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "boards",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस बोर्ड्स ची किंमत काय आहे?",
                                    "nimbus boards price?",
                                    "How much does Nimbus Boards cost?",
                                    "What is the price of Nimbus Boards?",
                                    "Nimbus Boards pricing",
                                    "What are the Boards plans?",
                                    "Tell me about Boards pricing",
                                    "How much is Boards?"
                        ],
                        "response": "निंबस बोर्ड्स बारा डॉलर्स प्रति वापरकर्ता मासिक, नऊ पूर्णांक साठ वार्षिक आणि प्रोफेशनलवर पंचवीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_analytics",
                        "canonical_query": "निंबस अॅनालिटिक्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "analytics",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस अॅनालिटिक्स ची किंमत काय आहे?",
                                    "nimbus analytics price?",
                                    "How much does Nimbus Analytics cost?",
                                    "What is the price of Nimbus Analytics?",
                                    "Nimbus Analytics pricing",
                                    "What are the Analytics plans?",
                                    "Tell me about Analytics pricing",
                                    "How much is Analytics?"
                        ],
                        "response": "निंबस अॅनालिटिक्स पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पंचेचाळीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_dashboards",
                        "canonical_query": "निंबस डॅशबोर्ड्स ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "dashboards",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डॅशबोर्ड्स ची किंमत काय आहे?",
                                    "nimbus dashboards price?",
                                    "How much does Nimbus Dashboards cost?",
                                    "What is the price of Nimbus Dashboards?",
                                    "Nimbus Dashboards pricing",
                                    "What are the Dashboards plans?",
                                    "Tell me about Dashboards pricing",
                                    "How much is Dashboards?"
                        ],
                        "response": "निंबस डॅशबोर्ड्स दहा डॉलर्स प्रति वापरकर्ता मासिक, आठ डॉलर्स वार्षिक आणि प्रोफेशनलवर तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_datapipe",
                        "canonical_query": "निंबस डेटापाइप ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "datapipe",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डेटापाइप ची किंमत काय आहे?",
                                    "nimbus datapipe price?",
                                    "How much does Nimbus Datapipe cost?",
                                    "What is the price of Nimbus Datapipe?",
                                    "Nimbus Datapipe pricing",
                                    "What are the Datapipe plans?",
                                    "Tell me about Datapipe pricing",
                                    "How much is Datapipe?"
                        ],
                        "response": "निंबस डेटापाइप पंचवीस डॉलर्स प्रति वापरकर्ता मासिक, वीस डॉलर्स वार्षिक आणि प्रोफेशनलवर पासष्ट डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_vault",
                        "canonical_query": "निंबस व्हॉल्ट ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "vault",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस व्हॉल्ट ची किंमत काय आहे?",
                                    "nimbus vault price?",
                                    "How much does Nimbus Vault cost?",
                                    "What is the price of Nimbus Vault?",
                                    "Nimbus Vault pricing",
                                    "What are the Vault plans?",
                                    "Tell me about Vault pricing",
                                    "How much is Vault?"
                        ],
                        "response": "निंबस व्हॉल्ट दहा डॉलर्स प्रति वापरकर्ता मासिक, आठ डॉलर्स वार्षिक आणि प्रोफेशनलवर पंचवीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_sso",
                        "canonical_query": "निंबस एसएसओ ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "sso",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एसएसओ ची किंमत काय आहे?",
                                    "nimbus sso price?",
                                    "How much does Nimbus SSO cost?",
                                    "What is the price of Nimbus SSO?",
                                    "Nimbus SSO pricing",
                                    "What are the SSO plans?",
                                    "Tell me about SSO pricing",
                                    "How much is SSO?"
                        ],
                        "response": "निंबस एसएसओ पंधरा डॉलर्स प्रति वापरकर्ता मासिक, बारा डॉलर्स वार्षिक आणि प्रोफेशनलवर पस्तीस डॉलर्सपासून सुरू होते."
            },
            {
                        "id": "pricing_endpoint",
                        "canonical_query": "निंबस एंडपॉइंट ची किंमत काय आहे?",
                        "category": "product",
                        "required_entities": [
                                    "endpoint",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एंडपॉइंट ची किंमत काय आहे?",
                                    "nimbus endpoint price?",
                                    "How much does Nimbus Endpoint cost?",
                                    "What is the price of Nimbus Endpoint?",
                                    "Nimbus Endpoint pricing",
                                    "What are the Endpoint plans?",
                                    "Tell me about Endpoint pricing",
                                    "How much is Endpoint?"
                        ],
                        "response": "निंबस एंडपॉइंट वीस डॉलर्स प्रति वापरकर्ता मासिक, सोळा डॉलर्स वार्षिक आणि प्रोफेशनलवर पंचेचाळीस डॉलर्सपासून सुरू होते."
            }
]

        for item in seed_data:
            entry_id = item["id"]
            can_query = item["canonical_query"]
            examples = item.get("examples", [])
            resp = item["response"]
            cat = item.get("category", "policy")
            req_entities = item.get("required_entities", [])

            can_vec = self.engine.embed(can_query)
            ex_vecs = [self.engine.embed(ex) for ex in examples]

            entry = CacheEntry(
                id=entry_id,
                canonical_query=can_query,
                response=resp,
                category=cat,
                examples=examples,
                embedding=can_vec.tolist(),
                example_embeddings=[v.tolist() for v in ex_vecs],
                required_entities=req_entities,
            )
            self.entries[entry_id] = entry
            self._cached_vectors[entry_id] = can_vec
            self._example_vectors[entry_id] = ex_vecs

    def persist(self):
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "language": "mr",
                "entries": [asdict(e) for e in self.entries.values()],
            }
            self.cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to persist semantic cache to {self.cache_file}: {e}")

    def get(self, query: str) -> Optional[CacheHitResult]:
        if not query or len(query.strip()) < 2:
            return None

        clean_query = query.strip()
        query_vec = self.engine.embed(clean_query)
        best_sim = 0.0
        best_entry: Optional[CacheEntry] = None

        for entry_id, entry in self.entries.items():
            sim = self.engine.cosine_similarity(query_vec, self._cached_vectors[entry_id])
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

            for ex_vec in self._example_vectors.get(entry_id, []):
                ex_sim = self.engine.cosine_similarity(query_vec, ex_vec)
                if ex_sim > best_sim:
                    best_sim = ex_sim
                    best_entry = entry

        if best_sim >= self.threshold and best_entry:
            best_entry.hit_count += 1
            best_entry.last_hit_at = time.time()
            return CacheHitResult(
                response=best_entry.response,
                similarity=round(best_sim, 4),
                canonical_query=best_entry.canonical_query,
                category=best_entry.category,
            )
        return None


_GLOBAL_CACHE_MR: Optional[SemanticResponseCacheMarathi] = None


def get_semantic_cache() -> SemanticResponseCacheMarathi:
    global _GLOBAL_CACHE_MR
    if _GLOBAL_CACHE_MR is None:
        _GLOBAL_CACHE_MR = SemanticResponseCacheMarathi()
    return _GLOBAL_CACHE_MR
