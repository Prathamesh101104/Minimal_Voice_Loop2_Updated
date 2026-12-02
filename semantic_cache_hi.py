"""semantic_cache_hi.py

Semantic Response & Vector Embedding Cache in Hindi for Nimbus voice agent.
Stores and reuses voice-ready Hindi responses using normalized vector embeddings and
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
    (r"\b(कीमत|दाम|खर्च|प्राइस|रेट|फीस|लागत|price|pricing|cost|rate|fee)\b", "price"),
    (r"\b(कितने का है|कितना खर्चा है|कितने पैसे लगेंगे|क्या चार्ज है|kitna hai|kitna lagta hai)\b", "price"),
    # Billing & Payment intent
    (r"\b(बिलिंग|पेमेंट|भुगतान|बिल भरने|बिल|billing policy|billing policies|billing|payment|payment methods|payment options|kaise pay|kaise payment)\b", "billing payment"),
    # Refund intent
    (r"\b(रिफंड|पैसे वापस|वापसी|पैसे लौटाना|refund|money back|return)\b", "refund"),
    # Trial intent
    (r"\b(फ्री ट्रायल|मुफ्त ट्रायल|फ्री टेस्ट|trial|free trial|test drive)\b", "trial"),
    # Free tier
    (r"\b(फ्री टियर|मुफ्त प्लान|फ्री प्लान|फ्री में क्या है|free tier|free plan)\b", "freetier free plan"),
    # Headquarters / Location
    (r"\b(हेडक्वार्टर|मुख्यालय|ऑफिस|कहाँ स्थित|कहाँ है|headquarters|location|office|kahan hai)\b", "headquarters location"),
    # Cheapest
    (r"\b(सबसे सस्ता|सस्ता|कम कीमत|कम दाम|किफायती|cheapest|low cost|affordable|sasta)\b", "cheapest affordable"),
    # Most Expensive
    (r"\b(सबसे महंगा|महंगा|ज्यादा कीमत|अधिक दाम|expensive|costly|highest price|mehenga)\b", "most expensive"),
    # Cancellation
    (r"\b(कैंसल|रद्द|बंद करना|हटाना|सब्सक्रिप्शन बंद|cancel|cancellation|stop subscription)\b", "cancel cancellation"),
    # Discount / Annual
    (r"\b(वार्षिक छूट|वार्षिक डिस्काउंट|सालाना छूट|annual discount|yearly discount|annual billing discount)\b", "annual discount"),
    (r"\b(डिस्काउंट|छूट|ऑफर|कमी|discount|concession|offer)\b", "discount annual"),
    # Support
    (r"\b(सपोर्ट|मदद|सहायता|हेल्प|कस्टमर केयर|support|help|helpdesk|customer care)\b", "support"),
    # Security
    (r"\b(सुरक्षा|सिक्योरिटी|सुरक्षित|सेफ|security|secure|safe|privacy)\b", "security compliance"),
    # SLA & Uptime
    (r"\b(अपटाइम|एसटीए|uptime|sla|availability)\b", "sla uptime"),
    # Data
    (r"\b(डेटा|डेटा सेंटर|डेटा स्टोरेज|data|data center|server)\b", "data residency"),
    # Conversational fillers
    (r"\b(hmm+|uh+|um+|ah+|oh+)\b", ""),
    # Product phonetic repairs (English / Hinglish / STT mishearings)
    (r"\b(number|nimba|nimbas|nimble|members|member)\s*(crm|sso|vault|leads|quote|books|invoice|desk|people|recruit|payroll|chat|projects|docs|analytics|datapipe|endpoint|dashboards|boards|knowledge|platform)\b", r"nimbus \2"),
    (r"\b(number|nimble)\s*crm\b", "nimbus crm"),
    (r"\b(nimba'?s?\s*show|nimbal\s*s\s*s\s*o)\b", "nimbus sso"),
    # Overview & information intent (English, Hinglish, Hindi)
    (r"\b(can you give me information about|give me information about|tell me about|can you tell me about|information about|info about|details about|what is|overview of)\b", "overview"),
    (r"(क्या है|के बारे में बताओ|डिटेल्स बताओ|जानकारी दो|जानकारी दीजिए|जानकारी बताएं|व्हाट इज|kya hai|batao|details)", "overview"),
    # Catalog
    (r"\b(कैटलॉग|सारे प्रोडक्ट्स|सॉफ्टवेयर लिस्ट|catalog|products list)\b", "catalog products"),
]



class HindiVectorEmbeddingEngine(VectorEmbeddingEngine):
    """Vector embedding engine tailored for Hindi intent normalization."""

    def normalize_intent(self, text: str) -> str:
        s = text.lower()
        for pattern, replacement in SYNONYM_REPLACEMENTS:
            s = re.sub(pattern, replacement, s)
        # Cross-script transliteration mapping for Devanagari entities
        for dev_w, eng_w in DEVANAGARI_ENTITY_MAP.items():
            if dev_w in s:
                s = s.replace(dev_w, f" {eng_w} ")
        return s


class SemanticResponseCacheHindi:
    """In-memory semantic cache with persistent JSON backing in Hindi."""

    def __init__(self, cache_file: Optional[Path] = None, threshold: float = 0.68):
        if cache_file is None:
            cache_file = (
                Path(__file__).resolve().parent
                / "nimbus-voice-agent-starter"
                / "data"
                / "semantic_cache_hi.json"
            )
        self.cache_file = cache_file
        self.threshold = threshold
        self.engine = HindiVectorEmbeddingEngine(dim=384)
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
                    resp = item.get("response", "")
                    # Strictly reject any non-Indic (English) response from entering the Hindi cache
                    if not any(0x0900 <= ord(c) <= 0x097F for c in resp):
                        continue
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
        logger.info(f"⚡ [SemanticCacheHindi] Loaded {len(self.entries)} Hindi entries")

    def _initialize_prewarmed_entries(self):
        seed_data: List[Dict[str, Any]] = [
            {
                        "id": "policy_refund",
                        "canonical_query": "आपकी रिफंड पॉलिसी क्या है?",
                        "category": "policy",
                        "required_entities": [
                                    "refund"
                        ],
                        "examples": [
                                    "आपकी रिफंड पॉलिसी क्या है?",
                                    "रिफंड के क्या नियम हैं?",
                                    "क्या मुझे पैसे वापस मिल सकते हैं?",
                                    "रिफंड पॉलिसी बताओ",
                                    "पैसे वापस मिलने की गारंटी है क्या?",
                                    "refund policy kya hai?",
                                    "kya mujhe refund mil sakta hai?",
                                    "paise wapas milenge kya?",
                                    "refund ke rules kya hain?"
                        ],
                        "response": "हमारे सभी पेड प्लान्स पर तीस दिनों की नो-क्वेश्चन-आस्क्ड मनी-बैक गारंटी मिलती है।"
            },
            {
                        "id": "policy_trial",
                        "canonical_query": "क्या फ्री ट्रायल उपलब्ध है?",
                        "category": "policy",
                        "required_entities": [
                                    "trial"
                        ],
                        "examples": [
                                    "what is your free trial policy?",
                                    "and what is your free trial policy?",
                                    "tell me about your trial periods",
                                    "free trial policy",
                                    "trial policy",
                                    "क्या फ्री ट्रायल उपलब्ध है?",
                                    "क्या मैं इसे मुफ्त में आज़मा सकता हूँ?",
                                    "फ्री ट्रायल कितने दिनों का है?",
                                    "क्या ट्रायल के लिए क्रेडिट कार्ड चाहिए?",
                                    "फ्री ट्रायल के बारे में बताएं",
                                    "free trial milta hai kya?",
                                    "kya free trial available hai?",
                                    "trial kitne din ka hai?",
                                    "kya credit card lagega trial ke liye?"
                        ],
                        "response": "जी हाँ, सभी पेड प्रोडक्ट्स पर चौदह दिनों का फ्री ट्रायल मिलता है, जिसके लिए क्रेडिट कार्ड की ज़रूरत नहीं होती।"
            },
            {
                        "id": "policy_free_trial",
                        "canonical_query": "क्या फ्री ट्रायल उपलब्ध है?",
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
                                    "क्या फ्री ट्रायल उपलब्ध है?",
                                    "क्या मैं इसे मुफ्त में आज़मा सकता हूँ?",
                                    "फ्री ट्रायल कितने दिनों का है?",
                                    "क्या ट्रायल के लिए क्रेडिट कार्ड चाहिए?",
                                    "फ्री ट्रायल के बारे में बताएं",
                                    "free trial milta hai kya?",
                                    "kya free trial available hai?",
                                    "trial kitne din ka hai?",
                                    "kya credit card lagega trial ke liye?"
                        ],
                        "response": "जी हाँ, सभी पेड प्रोडक्ट्स पर चौदह दिनों का फ्री ट्रायल मिलता है, जिसके लिए क्रेडिट कार्ड की ज़रूरत नहीं होती।"
            },
            {
                        "id": "company_overview",
                        "canonical_query": "निंबस क्या है और कंपनी क्या करती है?",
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
                                    "निंबस क्या है?",
                                    "निंबस कंपनी क्या काम करती है?",
                                    "निंबस के बारे में बताइए",
                                    "निंबस कंपनी की जानकारी दीजिए",
                                    "निंबस क्या करती है?",
                                    "nimbus kya hai?",
                                    "nimbus company ke baare me batao",
                                    "nimbus kya karti hai?"
                        ],
                        "response": "निंबस 2014 में स्थापित ऑस्टिन, टेक्सास स्थित अग्रणी क्लाउड सॉफ्टवेयर कंपनी है, जो 50,000 से अधिक व्यवसायों को 24 क्लाउड प्रोडक्ट्स प्रदान करती है।"
            },
            {
                        "id": "policy_hq",
                        "canonical_query": "निंबस का हेडक्वार्टर कहाँ है?",
                        "category": "company",
                        "required_entities": [
                                    "headquarters",
                                    "location"
                        ],
                        "examples": [
                                    "निंबस का हेडक्वार्टर कहाँ है?",
                                    "आपकी कंपनी का मुख्य ऑफिस कहाँ है?",
                                    "निंबस कहाँ स्थित है?",
                                    "आपका ऑफिस कहाँ पर है?",
                                    "nimbus ka headquarters kahan hai?",
                                    "aapka office kahan par hai?",
                                    "company kahan based hai?"
                        ],
                        "response": "निंबस का मुख्यालय ऑस्टिन, टेक्सास में स्थित है, और इसकी स्थापना सन 2014 में हुई थी।"
            },
            {
                        "id": "policy_annual_discount",
                        "canonical_query": "क्या सालाना प्लान पर कोई डिस्काउंट मिलता है?",
                        "category": "policy",
                        "required_entities": [
                                    "discount"
                        ],
                        "examples": [
                                    "क्या सालाना प्लान पर कोई डिस्काउंट मिलता है?",
                                    "सालाना बिलिंग पर कितनी छूट है?",
                                    "एनुअल प्लान पर क्या ऑफर है?",
                                    "वार्षिक भुगतान पर कोई छूट है क्या?",
                                    "annual discount kitna hai?",
                                    "kya yearly plan par discount hai?",
                                    "saalana billing par kitni chhoot hai?"
                        ],
                        "response": "जी हाँ, सालाना बिलिंग चुनने पर आपको पूरे बीस प्रतिशत की छूट मिलती है।"
            },
            {
                        "id": "policy_data_residency",
                        "canonical_query": "हमारा डेटा कहाँ स्टोर होता है?",
                        "category": "policy",
                        "required_entities": [
                                    "data"
                        ],
                        "examples": [
                                    "What is your data residency policy?",
                                    "tell me about your data residency policy",
                                    "data residency policy",
                                    "okay what is your data residency policy?",
                                    "हमारा डेटा कहाँ स्टोर होता है?",
                                    "डेटा सेंटर कहाँ स्थित हैं?",
                                    "डेटा रेजिडेंसी की क्या सुविधा है?",
                                    "क्या भारत में डेटा सेंटर है?",
                                    "data kahan store hota hai?",
                                    "data centers kahan hain?",
                                    "kya india me data store hota hai?"
                        ],
                        "response": "आप अपना डेटा अमेरिका, यूरोपियन यूनियन, भारत या ऑस्ट्रेलिया के रीजनल डेटा सेंटर्स में सुरक्षित रख सकते हैं।"
            },
            {
                        "id": "policy_billing",
                        "canonical_query": "आपकी बिलिंग और पेमेंट पॉलिसी क्या है?",
                        "category": "policy",
                        "required_entities": [
                                    "billing"
                        ],
                        "examples": [
                                    "आपकी बिलिंग पॉलिसी क्या है?",
                                    "पेमेंट के कौन से विकल्प हैं?",
                                    "बिलिंग कैसे काम करती है?",
                                    "क्या आप क्रेडिट कार्ड और पेपैल स्वीकार करते हैं?",
                                    "billing policy kya hai?",
                                    "payment kaise kar sakte hain?",
                                    "kya credit card ya paypal chalega?",
                                    "billing policy बताओ",
                                    "billing policy bataiye",
                                    "aapki billing policy batao",
                                    "billing aur payment details"
                        ],
                        "response": "हम मासिक और बीस प्रतिशत छूट के साथ वार्षिक बिलिंग ऑफर करते हैं, जिसमें क्रेडिट कार्ड, पेपैल और वायर ट्रांसफर स्वीकार्य हैं।"
            },
            {
                        "id": "policy_cancellation",
                        "canonical_query": "सब्सक्रिप्शन कैंसल करने के क्या नियम हैं?",
                        "category": "policy",
                        "required_entities": [
                                    "cancel"
                        ],
                        "examples": [
                                    "सब्सक्रिप्शन कैंसल कैसे करें?",
                                    "कैंसलेशन पॉलिसी क्या है?",
                                    "क्या मैं कभी भी कैंसल कर सकता हूँ?",
                                    "subscription cancel kaise kare?",
                                    "cancellation policy kya hai?",
                                    "kya kabhi bhi cancel kar sakte hain?"
                        ],
                        "response": "आप बिना किसी पेनल्टी के एडमिन डैशबोर्ड से कभी भी अपना प्लान कैंसल कर सकते हैं।"
            },
            {
                        "id": "policy_support",
                        "canonical_query": "कस्टमर सपोर्ट कैसे काम करता है?",
                        "category": "policy",
                        "required_entities": [
                                    "support"
                        ],
                        "examples": [
                                    "कस्टमर सपोर्ट कैसा है?",
                                    "सपोर्ट के क्या समय हैं?",
                                    "सपोर्ट टीम से कैसे संपर्क करें?",
                                    "customer support kaise milega?",
                                    "support timings kya hain?",
                                    "help desk se kaise contact kare?"
                        ],
                        "response": "हम ईमेल और लाइव चैट के ज़रिये चौबीसों घंटे सातों दिन यानी 24/7 कस्टमर सपोर्ट प्रदान करते हैं।"
            },
            {
                        "id": "policy_security",
                        "canonical_query": "निंबस की सुरक्षा नीतियां क्या हैं?",
                        "category": "policy",
                        "required_entities": [
                                    "security"
                        ],
                        "examples": [
                                    "What is your security policy?",
                                    "tell me about your security policy",
                                    "security policy",
                                    "निंबस की सुरक्षा पॉलिसी क्या है?",
                                    "is nimbus secure?",
                                    "निंबस कितना सुरक्षित है?",
                                    "सिक्योरिटी और कंप्लायंस के क्या फीचर्स हैं?",
                                    "डेटा एन्क्रिप्शन कैसे होता है?",
                                    "security policy kya hai?",
                                    "kya hamara data secure hai?"
                        ],
                        "response": "निंबस एसओसी-टू टाइप-टू सर्टिफाइड, जीडीपीआर कंप्लायंट है और डेटा टीएलएस-1.3 तथा एईएस-256 एन्क्रिप्शन से सुरक्षित रहता है।"
            },
            {
                        "id": "policy_sla",
                        "canonical_query": "आपकी सर्विस लेवल एग्रीमेंट और अपटाइम गारंटी क्या है?",
                        "category": "policy",
                        "required_entities": [
                                    "sla"
                        ],
                        "examples": [
                                    "अपटाइम गारंटी कितनी है?",
                                    "एसएलए पॉलिसी क्या है?",
                                    "डाउनटाइम पर क्या गारंटी है?",
                                    "uptime guarantee kitni hai?",
                                    "sla policy kya hai?"
                        ],
                        "response": "हम स्टैंडर्ड प्लान्स पर निन्यानवे दशमलव नौ प्रतिशत और एंटरप्राइज पर निन्यानवे दशमलव निन्यानवे प्रतिशत अपटाइम की गारंटी देते हैं।"
            },
            {
                        "id": "comp_cheapest_single",
                        "canonical_query": "निंबस का सबसे सस्ता प्रोडक्ट कौन सा है?",
                        "category": "comparison",
                        "required_entities": [
                                    "cheapest"
                        ],
                        "examples": [
                                    "सबसे सस्ता प्रोडक्ट कौन सा है?",
                                    "निंबस का सबसे कम कीमत वाला टूल कौन सा है?",
                                    "sabse sasta product kaun sa hai?",
                                    "lowest price product kaun sa hai?"
                        ],
                        "response": "हमारा सबसे किफायती पेड प्रोडक्ट निंबस डॉक्स है, जो आठ डॉलर प्रति यूजर प्रति महीने से शुरू होता है।"
            },
            {
                        "id": "comp_cheapest_plural",
                        "canonical_query": "निंबस के तीन सबसे सस्ते प्रोडक्ट्स कौन से हैं?",
                        "category": "comparison",
                        "required_entities": [
                                    "cheapest"
                        ],
                        "examples": [
                                    "निंबस के तीन सबसे सस्ते प्रोडक्ट्स कौन से हैं?",
                                    "तीन सबसे सस्ते प्रोडक्ट्स कौन से हैं?",
                                    "आपके सबसे सस्ते 3 प्रोडक्ट्स कौन से हैं?",
                                    "सबसे सस्ते तीन प्रोडक्ट्स कौन से हैं?",
                                    "सबसे सस्ते प्रोडक्ट्स कौन से हैं?",
                                    "सबसे कम कीमत वाले प्लान्स कौन से हैं?",
                                    "top three cheapest products?",
                                    "top 3 cheapest products?",
                                    "teen sabse saste products kaun se hain?",
                                    "sabse saste teen products"
                        ],
                        "response": "हमारे तीन सबसे सस्ते प्रोडक्ट्स हैं निंबस डॉक्स आठ डॉलर, तथा निंबस इनवॉइस, निंबस पीपल और निंबस प्रोजेक्ट्स दस डॉलर प्रति यूजर मासिक।"
            },
            {
                        "id": "comp_expensive_single",
                        "canonical_query": "निंबस का सबसे महंगा प्रोडक्ट कौन सा है?",
                        "category": "comparison",
                        "required_entities": [
                                    "expensive"
                        ],
                        "examples": [
                                    "सबसे महंगा प्रोडक्ट कौन सा है?",
                                    "highest priced product kaun sa hai?",
                                    "sabse mehenga tool kaun sa hai?"
                        ],
                        "response": "हमारे सबसे प्रीमियम स्टार्टर प्रोडक्ट्स निंबस लीड्स और निंबस डेटापाइप हैं, जो पच्चीस डॉलर प्रति यूजर प्रति महीने से शुरू होते हैं।"
            },
            {
                        "id": "comp_expensive_plural",
                        "canonical_query": "निंबस के सबसे महंगे प्रोडक्ट्स कौन से हैं?",
                        "category": "comparison",
                        "required_entities": [
                                    "expensive"
                        ],
                        "examples": [
                                    "सबसे महंगे प्रोडक्ट्स कौन से हैं?",
                                    "हाईएस्ट प्राइस वाले प्रोडक्ट्स कौन से हैं?",
                                    "sabse mehenge products kaun se hain?"
                        ],
                        "response": "हमारे सबसे ऊंचे मूल्य वाले प्रोडक्ट्स निंबस लीड्स, डेटापाइप, साइट्स और रिक्रूट हैं, जो पच्चीस डॉलर प्रति यूजर मासिक से शुरू होते हैं।"
            },
            {
                        "id": "comp_free_tier",
                        "canonical_query": "क्या निंबस फ्री टियर ऑफर करता है?",
                        "category": "comparison",
                        "required_entities": [
                                    "free"
                        ],
                        "examples": [
                                    "क्या फ्री टियर मिलता है?",
                                    "क्या कोई फ्री प्लान है?",
                                    "kya free plan available hai?",
                                    "kya free tier milta hai?"
                        ],
                        "response": "जी हाँ, सभी चौबीस निंबस प्रोडक्ट्स में एक परमानेंट फ्री टियर और पेड प्लान्स पर चौदह दिनों का फ्री ट्रायल शामिल है।"
            },
            {
                        "id": "comp_catalog_overview",
                        "canonical_query": "निंबस कौन-कौन से प्रोडक्ट्स ऑफर करता है?",
                        "category": "comparison",
                        "required_entities": [
                                    "catalog"
                        ],
                        "examples": [
                                    "निंबस कौन-कौन से सॉफ्टवेयर देता है?",
                                    "आपके पूरे प्रोडक्ट कैटलॉग में क्या-क्या है?",
                                    "nimbus ke paas kaun se products hain?",
                                    "catalog me kya kya tools hain?"
                        ],
                        "response": "निंबस चौबीस क्लाउड ऐप्स प्रदान करता है, जिनमें सेल्स, फाइनेंस, एचआर, सपोर्ट, प्रोजेक्ट्स और एनालिटिक्स टूल्स शामिल हैं।"
            },
            {
                        "id": "info_crm",
                        "canonical_query": "निंबस सीआरएम क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "crm"
                        ],
                        "examples": [
                                    "निंबस सीआरएम क्या है?",
                                    "सीआरएम के बारे में बताएं",
                                    "nimbus crm kya hai?",
                                    "crm details batao",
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
                        "response": "निंबस सीआरएम कस्टमर डेटा को केंद्रीकृत करता है, सेल्स पाइपलाइन ट्रैक करता है और डील्स तेजी से क्लोज करने में मदद करता है।"
            },
            {
                        "id": "info_leads",
                        "canonical_query": "निंबस लीड्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "leads"
                        ],
                        "examples": [
                                    "निंबस लीड्स क्या है?",
                                    "लीड्स टूल के बारे में बताएं",
                                    "nimbus leads kya hai?",
                                    "Can you give me information about Nimbus Leads?",
                                    "Can you tell me about Nimbus Leads?",
                                    "Tell me about Nimbus Leads",
                                    "What is Nimbus Leads?",
                                    "What does Nimbus Leads do?",
                                    "Tell me about Leads",
                                    "Give me information about Nimbus Leads"
                        ],
                        "response": "निंबस लीड्स मल्टी-चैनल कोल्ड आउटरीच, ईमेल सीक्वेंस और इनबिल्ट पावर डायलर के साथ आउटबाउंड सेल्स को ऑटोमेट करता है।"
            },
            {
                        "id": "info_quote",
                        "canonical_query": "निंबस कोट क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "quote"
                        ],
                        "examples": [
                                    "निंबस कोट क्या है?",
                                    "कोटेशन टूल के बारे में बताएं",
                                    "nimbus quote kya hai?",
                                    "Can you give me information about Nimbus Quote?",
                                    "Can you tell me about Nimbus Quote?",
                                    "Tell me about Nimbus Quote",
                                    "What is Nimbus Quote?",
                                    "What does Nimbus Quote do?",
                                    "Tell me about Quote",
                                    "Give me information about Nimbus Quote"
                        ],
                        "response": "निंबस कोट ऑटोमेटेड प्रपोजल, ई-सिग्नेचर और डायनामिक डिस्काउंट अप्रूवल के साथ कोटेशन प्रक्रिया को तेज बनाता है।"
            },
            {
                        "id": "info_campaigns",
                        "canonical_query": "निंबस कैंपेंस क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "campaigns"
                        ],
                        "examples": [
                                    "निंबस कैंपेंस क्या है?",
                                    "ईमेल मार्केटिंग टूल क्या है?",
                                    "nimbus campaigns kya hai?",
                                    "Can you give me information about Nimbus Campaigns?",
                                    "Can you tell me about Nimbus Campaigns?",
                                    "Tell me about Nimbus Campaigns",
                                    "What is Nimbus Campaigns?",
                                    "What does Nimbus Campaigns do?",
                                    "Tell me about Campaigns",
                                    "Give me information about Nimbus Campaigns"
                        ],
                        "response": "निंबस कैंपेंस एक ईमेल मार्केटिंग प्लेटफॉर्म है, जो ड्रैग-एंड-ड्रॉप बिल्डर और ऑटोमेटेड ड्रिप सीक्वेंस प्रदान करता है।"
            },
            {
                        "id": "info_social",
                        "canonical_query": "निंबस सोशल क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "social"
                        ],
                        "examples": [
                                    "निंबस सोशल क्या है?",
                                    "सोशल मीडिया शेड्यूलर क्या है?",
                                    "nimbus social kya hai?",
                                    "Can you give me information about Nimbus Social?",
                                    "Can you tell me about Nimbus Social?",
                                    "Tell me about Nimbus Social",
                                    "What is Nimbus Social?",
                                    "What does Nimbus Social do?",
                                    "Tell me about Social",
                                    "Give me information about Nimbus Social"
                        ],
                        "response": "निंबस सोशल आपको कई प्लेटफॉर्म्स पर सोशल मीडिया पोस्ट शेड्यूल करने और एनालिटिक्स ट्रैक करने की सुविधा देता है।"
            },
            {
                        "id": "info_sites",
                        "canonical_query": "निंबस साइट्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "sites"
                        ],
                        "examples": [
                                    "निंबस साइट्स क्या है?",
                                    "वेबसाइट बिल्डर के बारे में बताएं",
                                    "nimbus sites kya hai?",
                                    "Can you give me information about Nimbus Sites?",
                                    "Can you tell me about Nimbus Sites?",
                                    "Tell me about Nimbus Sites",
                                    "What is Nimbus Sites?",
                                    "What does Nimbus Sites do?",
                                    "Tell me about Sites",
                                    "Give me information about Nimbus Sites"
                        ],
                        "response": "निंबस साइट्स बिना कोडिंग के विजुअल लैंडिंग पेज बिल्डर, होस्टिंग और एबी टेस्टिंग प्रदान करता है।"
            },
            {
                        "id": "info_books",
                        "canonical_query": "निंबस बुक्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "books"
                        ],
                        "examples": [
                                    "निंबस बुक्स क्या है?",
                                    "अकाउंटिंग सॉफ्टवेयर क्या है?",
                                    "nimbus books kya hai?",
                                    "Can you give me information about Nimbus Books?",
                                    "Can you tell me about Nimbus Books?",
                                    "Tell me about Nimbus Books",
                                    "What is Nimbus Books?",
                                    "What does Nimbus Books do?",
                                    "Tell me about Books",
                                    "Give me information about Nimbus Books"
                        ],
                        "response": "निंबस बुक्स बैंक रिकॉन्सिलेशन, फाइनेंशियल रिपोर्ट्स और मल्टी-करेंसी सपोर्ट के साथ बिज़नेस अकाउंटिंग संभालता है।"
            },
            {
                        "id": "info_invoice",
                        "canonical_query": "निंबस इनवॉइस क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "invoice"
                        ],
                        "examples": [
                                    "निंबस इनवॉइस क्या है?",
                                    "इनवॉइसिंग टूल के बारे में बताएं",
                                    "nimbus invoice kya hai?",
                                    "Can you give me information about Nimbus Invoice?",
                                    "Can you tell me about Nimbus Invoice?",
                                    "Tell me about Nimbus Invoice",
                                    "What is Nimbus Invoice?",
                                    "What does Nimbus Invoice do?",
                                    "Tell me about Invoice",
                                    "Give me information about Nimbus Invoice"
                        ],
                        "response": "निंबस इनवॉइस प्रोफेशनल इनवॉइस बनाता है, रिकरिंग बिलिंग ऑटोमेट करता है और ऑनलाइन पेमेंट्स स्वीकार करता है।"
            },
            {
                        "id": "info_expense",
                        "canonical_query": "निंबस एक्सपेंस क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "expense"
                        ],
                        "examples": [
                                    "निंबस एक्सपेंस क्या है?",
                                    "खर्च मैनेजमेंट टूल क्या है?",
                                    "nimbus expense kya hai?",
                                    "Can you give me information about Nimbus Expense?",
                                    "Can you tell me about Nimbus Expense?",
                                    "Tell me about Nimbus Expense",
                                    "What is Nimbus Expense?",
                                    "What does Nimbus Expense do?",
                                    "Tell me about Expense",
                                    "Give me information about Nimbus Expense"
                        ],
                        "response": "निंबस एक्सपेंस स्मार्ट रसीद स्कैनिंग, अप्रूवल वर्कफ़्लो और रिइंबर्समेंट के साथ खर्च प्रबंधन को सरल बनाता है।"
            },
            {
                        "id": "info_people",
                        "canonical_query": "निंबस पीपल क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "people"
                        ],
                        "examples": [
                                    "निंबस पीपल क्या है?",
                                    "एचआर टूल क्या है?",
                                    "nimbus people kya hai?",
                                    "Can you give me information about Nimbus People?",
                                    "Can you tell me about Nimbus People?",
                                    "Tell me about Nimbus People",
                                    "What is Nimbus People?",
                                    "What does Nimbus People do?",
                                    "Tell me about People",
                                    "Give me information about Nimbus People"
                        ],
                        "response": "निंबस पीपल एक सेंट्रलाइज्ड एचआरआईएस है जो एम्प्लॉई ऑनबोर्डिंग, लीव ट्रैकिंग और ऑर्ग चार्ट्स मैनेज करता है।"
            },
            {
                        "id": "info_recruit",
                        "canonical_query": "निंबस रिक्रूट क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "recruit"
                        ],
                        "examples": [
                                    "निंबस रिक्रूट क्या है?",
                                    "हायरिंग टूल क्या है?",
                                    "nimbus recruit kya hai?",
                                    "Can you give me information about Nimbus Recruit?",
                                    "Can you tell me about Nimbus Recruit?",
                                    "Tell me about Nimbus Recruit",
                                    "What is Nimbus Recruit?",
                                    "What does Nimbus Recruit do?",
                                    "Tell me about Recruit",
                                    "Give me information about Nimbus Recruit"
                        ],
                        "response": "निंबस रिक्रूट हायरिंग प्रक्रिया, रिज्यूमे पार्सिंग, जॉब पोस्टिंग और इंटरव्यू शेड्यूलिंग को आसान बनाता है।"
            },
            {
                        "id": "info_payroll",
                        "canonical_query": "निंबस पेरोल क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "payroll"
                        ],
                        "examples": [
                                    "निंबस पेरोल क्या है?",
                                    "सैलरी और पेरोल टूल क्या है?",
                                    "nimbus payroll kya hai?",
                                    "Can you give me information about Nimbus Payroll?",
                                    "Can you tell me about Nimbus Payroll?",
                                    "Tell me about Nimbus Payroll",
                                    "What is Nimbus Payroll?",
                                    "What does Nimbus Payroll do?",
                                    "Tell me about Payroll",
                                    "Give me information about Nimbus Payroll"
                        ],
                        "response": "निंबस पेरोल डायरेक्ट डिपॉजिट, ऑटोमेटेड टैक्स फाइलिंग और कांट्रेक्टर पेमेंट्स को पूरी कंप्लायंस के साथ संभालता है।"
            },
            {
                        "id": "info_desk",
                        "canonical_query": "निंबस डेस्क क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "desk"
                        ],
                        "examples": [
                                    "निंबस डेस्क क्या है?",
                                    "टिकटिंग सिस्टम क्या है?",
                                    "nimbus desk kya hai?",
                                    "Can you give me information about Nimbus Desk?",
                                    "Can you tell me about Nimbus Desk?",
                                    "Tell me about Nimbus Desk",
                                    "What is Nimbus Desk?",
                                    "What does Nimbus Desk do?",
                                    "Tell me about Desk",
                                    "Give me information about Nimbus Desk"
                        ],
                        "response": "निंबस डेस्क एक कस्टमर सपोर्ट हेल्पडेस्क है जिसमें शेयर्ड टिकटिंग इनबॉक्स, एसएलए ट्रैकिंग और ऑटो-रूटिंग मिलती है।"
            },
            {
                        "id": "info_chat",
                        "canonical_query": "निंबस चैट क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "chat"
                        ],
                        "examples": [
                                    "निंबस चैट क्या है?",
                                    "लाइव चैट टूल क्या है?",
                                    "nimbus chat kya hai?",
                                    "Can you give me information about Nimbus Chat?",
                                    "Can you tell me about Nimbus Chat?",
                                    "Tell me about Nimbus Chat",
                                    "What is Nimbus Chat?",
                                    "What does Nimbus Chat do?",
                                    "Tell me about Chat",
                                    "Give me information about Nimbus Chat"
                        ],
                        "response": "निंबस चैट वेबसाइट लाइव चैट और एआई बॉट्स के ज़रिये विजिटर्स को चौबीसों घंटे तुरंत सपोर्ट प्रदान करता है।"
            },
            {
                        "id": "info_knowledge",
                        "canonical_query": "निंबस नॉलेज क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "knowledge"
                        ],
                        "examples": [
                                    "निंबस नॉलेज क्या है?",
                                    "नॉलेज बेस टूल क्या है?",
                                    "nimbus knowledge kya hai?",
                                    "Can you give me information about Nimbus Knowledge?",
                                    "Can you tell me about Nimbus Knowledge?",
                                    "Tell me about Nimbus Knowledge",
                                    "What is Nimbus Knowledge?",
                                    "What does Nimbus Knowledge do?",
                                    "Tell me about Knowledge",
                                    "Give me information about Nimbus Knowledge"
                        ],
                        "response": "निंबस नॉलेज आपको सर्च-सक्षम सेल्फ-सर्विस हेल्प सेंटर और कस्टमर नॉलेज बेस बनाने की सुविधा देता है।"
            },
            {
                        "id": "info_projects",
                        "canonical_query": "निंबस प्रोजेक्ट्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "projects"
                        ],
                        "examples": [
                                    "निंबस प्रोजेक्ट्स क्या है?",
                                    "प्रोजेक्ट मैनेजमेंट टूल क्या है?",
                                    "nimbus projects kya hai?",
                                    "Can you give me information about Nimbus Projects?",
                                    "Can you tell me about Nimbus Projects?",
                                    "Tell me about Nimbus Projects",
                                    "What is Nimbus Projects?",
                                    "What does Nimbus Projects do?",
                                    "Tell me about Projects",
                                    "Give me information about Nimbus Projects"
                        ],
                        "response": "निंबस प्रोजेक्ट्स में टास्क ट्रैकिंग, गैंट चार्ट्स, स्प्रिंट प्लानिंग और टीम वर्कलोड मैनेजमेंट की सुविधा है।"
            },
            {
                        "id": "info_docs",
                        "canonical_query": "निंबस डॉक्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "docs"
                        ],
                        "examples": [
                                    "निंबस डॉक्स क्या है?",
                                    "डॉक्यूमेंट टूल क्या है?",
                                    "nimbus docs kya hai?",
                                    "Can you give me information about Nimbus Docs?",
                                    "Can you tell me about Nimbus Docs?",
                                    "Tell me about Nimbus Docs",
                                    "What is Nimbus Docs?",
                                    "What does Nimbus Docs do?",
                                    "Tell me about Docs",
                                    "Give me information about Nimbus Docs"
                        ],
                        "response": "निंबस डॉक्स टीम डॉक्यूमेंटेशन और कंपनी विकी के लिए रियल-टाइम कोलाबोरेशन वर्कस्पेस प्रदान करता है।"
            },
            {
                        "id": "info_boards",
                        "canonical_query": "निंबस बोर्ड्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "boards"
                        ],
                        "examples": [
                                    "निंबस बोर्ड्स क्या है?",
                                    "कानबान बोर्ड क्या है?",
                                    "nimbus boards kya hai?",
                                    "Can you give me information about Nimbus Boards?",
                                    "Can you tell me about Nimbus Boards?",
                                    "Tell me about Nimbus Boards",
                                    "What is Nimbus Boards?",
                                    "What does Nimbus Boards do?",
                                    "Tell me about Boards",
                                    "Give me information about Nimbus Boards"
                        ],
                        "response": "निंबस बोर्ड्स एजाइल कानबान स्प्रिंट बोर्ड्स और डिजिटल व्हाइटबोर्ड्स का संयोजन प्रदान करता है।"
            },
            {
                        "id": "info_analytics",
                        "canonical_query": "निंबस एनालिटिक्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "analytics"
                        ],
                        "examples": [
                                    "निंबस एनालिटिक्स क्या है?",
                                    "बीआई रिपोर्टिंग टूल क्या है?",
                                    "nimbus analytics kya hai?",
                                    "Can you give me information about Nimbus Analytics?",
                                    "Can you tell me about Nimbus Analytics?",
                                    "Tell me about Nimbus Analytics",
                                    "What is Nimbus Analytics?",
                                    "What does Nimbus Analytics do?",
                                    "Tell me about Analytics",
                                    "Give me information about Nimbus Analytics"
                        ],
                        "response": "निंबस एनालिटिक्स एक सेल्फ-सर्व बीआई टूल है, जो बिना कोड के विजुअल रिपोर्ट्स और इनसाइट्स तैयार करता है।"
            },
            {
                        "id": "info_dashboards",
                        "canonical_query": "निंबस डैशबोर्ड्स क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "dashboards"
                        ],
                        "examples": [
                                    "निंबस डैशबोर्ड्स क्या है?",
                                    "लाइव डैशबोर्ड क्या है?",
                                    "nimbus dashboards kya hai?",
                                    "Can you give me information about Nimbus Dashboards?",
                                    "Can you tell me about Nimbus Dashboards?",
                                    "Tell me about Nimbus Dashboards",
                                    "What is Nimbus Dashboards?",
                                    "What does Nimbus Dashboards do?",
                                    "Tell me about Dashboards",
                                    "Give me information about Nimbus Dashboards"
                        ],
                        "response": "निंबस डैशबोर्ड्स रियल-टाइम ऑपरेशनल मीट्रिक्स, टीम केपीआई और लाइव स्टेटस मॉनिटर प्रदर्शित करता है।"
            },
            {
                        "id": "info_datapipe",
                        "canonical_query": "निंबस डेटापाइप क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "datapipe"
                        ],
                        "examples": [
                                    "निंबस डेटापाइप क्या है?",
                                    "ईटीएल पाइपलाइन टूल क्या है?",
                                    "nimbus datapipe kya hai?",
                                    "Can you give me information about Nimbus Datapipe?",
                                    "Can you tell me about Nimbus Datapipe?",
                                    "Tell me about Nimbus Datapipe",
                                    "What is Nimbus Datapipe?",
                                    "What does Nimbus Datapipe do?",
                                    "Tell me about Datapipe",
                                    "Give me information about Nimbus Datapipe"
                        ],
                        "response": "निंबस डेटापाइप नो-कोड ईटीएल प्लेटफॉर्म है जो क्लाउड ऐप्स और डेटा वेयरहाउस को सिंक करता है।"
            },
            {
                        "id": "info_vault",
                        "canonical_query": "निंबस वॉल्ट क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "vault"
                        ],
                        "examples": [
                                    "निंबस वॉल्ट क्या है?",
                                    "पासवर्ड मैनेजर क्या है?",
                                    "nimbus vault kya hai?",
                                    "Can you give me information about Nimbus Vault?",
                                    "Can you tell me about Nimbus Vault?",
                                    "Tell me about Nimbus Vault",
                                    "What is Nimbus Vault?",
                                    "What does Nimbus Vault do?",
                                    "Tell me about Vault",
                                    "Give me information about Nimbus Vault"
                        ],
                        "response": "निंबस वॉल्ट एईएस-256 एन्क्रिप्शन के साथ पासवर्ड्स, एपीआई कीज और सीक्रेट्स को सुरक्षित रखता है।"
            },
            {
                        "id": "info_sso",
                        "canonical_query": "निंबस एसएसओ क्या है?",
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
                                    "निंबस एसएसओ क्या है?",
                                    "सिंगल साइन ऑन क्या है?",
                                    "nimbus sso kya hai?",
                                    "Can you give me information about Nimbus SSO?",
                                    "Can you tell me about Nimbus SSO?",
                                    "What does Nimbus SSO do?",
                                    "Tell me about SSO",
                                    "Give me information about Nimbus SSO",
                                    "Can you give me information about Nimble SSO?",
                                    "Nimbal S S O Can you give information about the product?",
                                    "What is Nimba's show?"
                        ],
                        "response": "निंबस एसएसओ एंटरप्राइज सिंगल साइन-ऑन, मल्टी-फैक्टर ऑथेंटिकेशन और ऑटोमेटेड यूजर प्रोविजनिंग देता है।"
            },

            {
                        "id": "info_endpoint",
                        "canonical_query": "निंबस एंडपॉइंट क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "endpoint"
                        ],
                        "examples": [
                                    "निंबस एंडपॉइंट क्या है?",
                                    "डिवाइस मैनेजमेंट क्या है?",
                                    "nimbus endpoint kya hai?",
                                    "Can you give me information about Nimbus Endpoint?",
                                    "Can you tell me about Nimbus Endpoint?",
                                    "Tell me about Nimbus Endpoint",
                                    "What is Nimbus Endpoint?",
                                    "What does Nimbus Endpoint do?",
                                    "Tell me about Endpoint",
                                    "Give me information about Nimbus Endpoint"
                        ],
                        "response": "निंबस एंडपॉइंट कंपनी के लैपटॉप और मोबाइल डिवाइसेज को एंटीवायरस और रिमोट वाइप से सुरक्षित करता है।"
            },
            {
                        "id": "pricing_crm",
                        "canonical_query": "निंबस सीआरएम की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "crm",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस सीआरएम की कीमत क्या है?",
                                    "सीआरएम प्लान्स कितने के हैं?",
                                    "nimbus crm ka price kitna hai?",
                                    "crm pricing batao",
                                    "How much does Nimbus CRM cost?",
                                    "What is the price of Nimbus CRM?",
                                    "Nimbus CRM pricing",
                                    "What are the CRM plans?",
                                    "Tell me about CRM pricing",
                                    "How much is CRM?",
                                    "How much does Nimble CRM cost?",
                                    "Nimble CRM pricing"
                        ],
                        "response": "निंबस सीआरएम पंद्रह डॉलर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतालीस डॉलर से शुरू होता है, साथ ही फ्री टियर भी है।"
            },
            {
                        "id": "pricing_leads",
                        "canonical_query": "निंबस लीड्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "leads",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस लीड्स की कीमत क्या है?",
                                    "nimbus leads price kya hai?",
                                    "How much does Nimbus Leads cost?",
                                    "What is the price of Nimbus Leads?",
                                    "Nimbus Leads pricing",
                                    "What are the Leads plans?",
                                    "Tell me about Leads pricing",
                                    "How much is Leads?"
                        ],
                        "response": "निंबस लीड्स पच्चीस डॉलर प्रति यूजर मासिक, बीस डॉलर सालाना और प्रोफेशनल पर पैंसठ डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_quote",
                        "canonical_query": "निंबस कोट की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "quote",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस कोट का प्राइस क्या है?",
                                    "nimbus quote price?",
                                    "How much does Nimbus Quote cost?",
                                    "What is the price of Nimbus Quote?",
                                    "Nimbus Quote pricing",
                                    "What are the Quote plans?",
                                    "Tell me about Quote pricing",
                                    "How much is Quote?"
                        ],
                        "response": "निंबस कोट बीस डॉलर प्रति यूजर मासिक, सोलह डॉलर सालाना और प्रोफेशनल पर पचास डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_campaigns",
                        "canonical_query": "निंबस कैंपेंस की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "campaigns",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस कैंपेंस का प्राइस क्या है?",
                                    "nimbus campaigns cost?",
                                    "How much does Nimbus Campaigns cost?",
                                    "What is the price of Nimbus Campaigns?",
                                    "Nimbus Campaigns pricing",
                                    "What are the Campaigns plans?",
                                    "Tell me about Campaigns pricing",
                                    "How much is Campaigns?"
                        ],
                        "response": "निंबस कैंपेंस पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतालीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_social",
                        "canonical_query": "निंबस सोशल की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "social",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस सोशल की कीमत क्या है?",
                                    "nimbus social cost?",
                                    "How much does Nimbus Social cost?",
                                    "What is the price of Nimbus Social?",
                                    "Nimbus Social pricing",
                                    "What are the Social plans?",
                                    "Tell me about Social pricing",
                                    "How much is Social?"
                        ],
                        "response": "निंबस सोशल बीस डॉलर प्रति यूजर मासिक, सोलह डॉलर सालाना और प्रोफेशनल पर पचास डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_sites",
                        "canonical_query": "निंबस साइट्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "sites",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस साइट्स की कीमत क्या है?",
                                    "nimbus sites cost?",
                                    "How much does Nimbus Sites cost?",
                                    "What is the price of Nimbus Sites?",
                                    "Nimbus Sites pricing",
                                    "What are the Sites plans?",
                                    "Tell me about Sites pricing",
                                    "How much is Sites?"
                        ],
                        "response": "निंबस साइट्स पच्चीस डॉलर प्रति यूजर मासिक, बीस डॉलर सालाना और प्रोफेशनल पर साठ डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_books",
                        "canonical_query": "निंबस बुक्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "books",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस बुक्स का प्राइस क्या है?",
                                    "nimbus books pricing?",
                                    "How much does Nimbus Books cost?",
                                    "What is the price of Nimbus Books?",
                                    "Nimbus Books pricing",
                                    "What are the Books plans?",
                                    "Tell me about Books pricing",
                                    "How much is Books?"
                        ],
                        "response": "निंबस बुक्स पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर चालीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_invoice",
                        "canonical_query": "निंबस इनवॉइस की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "invoice",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस इनवॉइस का प्राइस क्या है?",
                                    "nimbus invoice pricing?",
                                    "How much does Nimbus Invoice cost?",
                                    "What is the price of Nimbus Invoice?",
                                    "Nimbus Invoice pricing",
                                    "What are the Invoice plans?",
                                    "Tell me about Invoice pricing",
                                    "How much is Invoice?"
                        ],
                        "response": "निंबस इनवॉइस दस डॉलर प्रति यूजर मासिक, आठ डॉलर सालाना और प्रोफेशनल पर तीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_expense",
                        "canonical_query": "निंबस एक्सपेंस की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "expense",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एक्सपेंस का प्राइस क्या है?",
                                    "nimbus expense pricing?",
                                    "How much does Nimbus Expense cost?",
                                    "What is the price of Nimbus Expense?",
                                    "Nimbus Expense pricing",
                                    "What are the Expense plans?",
                                    "Tell me about Expense pricing",
                                    "How much is Expense?"
                        ],
                        "response": "निंबस एक्सपेंस पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_people",
                        "canonical_query": "निंबस पीपल की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "people",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस पीपल का प्राइस क्या है?",
                                    "nimbus people pricing?",
                                    "How much does Nimbus People cost?",
                                    "What is the price of Nimbus People?",
                                    "Nimbus People pricing",
                                    "What are the People plans?",
                                    "Tell me about People pricing",
                                    "How much is People?"
                        ],
                        "response": "निंबस पीपल दस डॉलर प्रति यूजर मासिक, आठ डॉलर सालाना और प्रोफेशनल पर तीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_recruit",
                        "canonical_query": "निंबस रिक्रूट की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "recruit",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस रिक्रूट का प्राइस क्या है?",
                                    "nimbus recruit pricing?",
                                    "How much does Nimbus Recruit cost?",
                                    "What is the price of Nimbus Recruit?",
                                    "Nimbus Recruit pricing",
                                    "What are the Recruit plans?",
                                    "Tell me about Recruit pricing",
                                    "How much is Recruit?"
                        ],
                        "response": "निंबस रिक्रूट पच्चीस डॉलर प्रति यूजर मासिक, बीस डॉलर सालाना और प्रोफेशनल पर साठ डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_payroll",
                        "canonical_query": "निंबस पेरोल की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "payroll",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस पेरोल का प्राइस क्या है?",
                                    "nimbus payroll pricing?",
                                    "How much does Nimbus Payroll cost?",
                                    "What is the price of Nimbus Payroll?",
                                    "Nimbus Payroll pricing",
                                    "What are the Payroll plans?",
                                    "Tell me about Payroll pricing",
                                    "How much is Payroll?"
                        ],
                        "response": "निंबस पेरोल बीस डॉलर प्रति यूजर मासिक, सोलह डॉलर सालाना और प्रोफेशनल पर पचास डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_desk",
                        "canonical_query": "निंबस डेस्क की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "desk",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डेस्क का प्राइस क्या है?",
                                    "nimbus desk pricing?",
                                    "How much does Nimbus Desk cost?",
                                    "What is the price of Nimbus Desk?",
                                    "Nimbus Desk pricing",
                                    "What are the Desk plans?",
                                    "Tell me about Desk pricing",
                                    "How much is Desk?"
                        ],
                        "response": "निंबस डेस्क बीस डॉलर प्रति यूजर मासिक, सोलह डॉलर सालाना और प्रोफेशनल पर पचास डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_chat",
                        "canonical_query": "निंबस चैट की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "chat",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस चैट का प्राइस क्या है?",
                                    "nimbus chat pricing?",
                                    "How much does Nimbus Chat cost?",
                                    "What is the price of Nimbus Chat?",
                                    "Nimbus Chat pricing",
                                    "What are the Chat plans?",
                                    "Tell me about Chat pricing",
                                    "How much is Chat?"
                        ],
                        "response": "निंबस चैट पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतालीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_knowledge",
                        "canonical_query": "निंबस नॉलेज की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "knowledge",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस नॉलेज का प्राइस क्या है?",
                                    "nimbus knowledge pricing?",
                                    "How much does Nimbus Knowledge cost?",
                                    "What is the price of Nimbus Knowledge?",
                                    "Nimbus Knowledge pricing",
                                    "What are the Knowledge plans?",
                                    "Tell me about Knowledge pricing",
                                    "How much is Knowledge?"
                        ],
                        "response": "निंबस नॉलेज पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_projects",
                        "canonical_query": "निंबस प्रोजेक्ट्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "projects",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस प्रोजेक्ट्स का प्राइस क्या है?",
                                    "nimbus projects pricing?",
                                    "How much does Nimbus Projects cost?",
                                    "What is the price of Nimbus Projects?",
                                    "Nimbus Projects pricing",
                                    "What are the Projects plans?",
                                    "Tell me about Projects pricing",
                                    "How much is Projects?"
                        ],
                        "response": "निंबस प्रोजेक्ट्स दस डॉलर प्रति यूजर मासिक, आठ डॉलर सालाना और प्रोफेशनल पर तीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_docs",
                        "canonical_query": "निंबस डॉक्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "docs",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डॉक्स का प्राइस क्या है?",
                                    "nimbus docs pricing?",
                                    "How much does Nimbus Docs cost?",
                                    "What is the price of Nimbus Docs?",
                                    "Nimbus Docs pricing",
                                    "What are the Docs plans?",
                                    "Tell me about Docs pricing",
                                    "How much is Docs?"
                        ],
                        "response": "निंबस डॉक्स आठ डॉलर प्रति यूजर मासिक, छह दशमलव चालीस सालाना और प्रोफेशनल पर पंद्रह डॉलर से शुरू होता है, साथ ही फ्री टियर भी है।"
            },
            {
                        "id": "pricing_boards",
                        "canonical_query": "निंबस बोर्ड्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "boards",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस बोर्ड्स का प्राइस क्या है?",
                                    "nimbus boards pricing?",
                                    "How much does Nimbus Boards cost?",
                                    "What is the price of Nimbus Boards?",
                                    "Nimbus Boards pricing",
                                    "What are the Boards plans?",
                                    "Tell me about Boards pricing",
                                    "How much is Boards?"
                        ],
                        "response": "निंबस बोर्ड्स बारह डॉलर प्रति यूजर मासिक, नौ दशमलव साठ सालाना और प्रोफेशनल पर पच्चीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_analytics",
                        "canonical_query": "निंबस एनालिटिक्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "analytics",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एनालिटिक्स का प्राइस क्या है?",
                                    "nimbus analytics pricing?",
                                    "How much does Nimbus Analytics cost?",
                                    "What is the price of Nimbus Analytics?",
                                    "Nimbus Analytics pricing",
                                    "What are the Analytics plans?",
                                    "Tell me about Analytics pricing",
                                    "How much is Analytics?"
                        ],
                        "response": "निंबस एनालिटिक्स पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतालीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_dashboards",
                        "canonical_query": "निंबस डैशबोर्ड्स की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "dashboards",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डैशबोर्ड्स का प्राइस क्या है?",
                                    "nimbus dashboards pricing?",
                                    "How much does Nimbus Dashboards cost?",
                                    "What is the price of Nimbus Dashboards?",
                                    "Nimbus Dashboards pricing",
                                    "What are the Dashboards plans?",
                                    "Tell me about Dashboards pricing",
                                    "How much is Dashboards?"
                        ],
                        "response": "निंबस डैशबोर्ड्स दस डॉलर प्रति यूजर मासिक, आठ डॉलर सालाना और प्रोफेशनल पर तीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_datapipe",
                        "canonical_query": "निंबस डेटापाइप की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "datapipe",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस डेटापाइप का प्राइस क्या है?",
                                    "nimbus datapipe pricing?",
                                    "How much does Nimbus Datapipe cost?",
                                    "What is the price of Nimbus Datapipe?",
                                    "Nimbus Datapipe pricing",
                                    "What are the Datapipe plans?",
                                    "Tell me about Datapipe pricing",
                                    "How much is Datapipe?"
                        ],
                        "response": "निंबस डेटापाइप पच्चीस डॉलर प्रति यूजर मासिक, बीस डॉलर सालाना और प्रोफेशनल पर पैंसठ डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_vault",
                        "canonical_query": "निंबस वॉल्ट की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "vault",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस वॉल्ट का प्राइस क्या है?",
                                    "nimbus vault pricing?",
                                    "How much does Nimbus Vault cost?",
                                    "What is the price of Nimbus Vault?",
                                    "Nimbus Vault pricing",
                                    "What are the Vault plans?",
                                    "Tell me about Vault pricing",
                                    "How much is Vault?"
                        ],
                        "response": "निंबस वॉल्ट दस डॉलर प्रति यूजर मासिक, आठ डॉलर सालाना और प्रोफेशनल पर पच्चीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_sso",
                        "canonical_query": "निंबस एसएसओ की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "sso",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एसएसओ का प्राइस क्या है?",
                                    "nimbus sso pricing?",
                                    "How much does Nimbus SSO cost?",
                                    "What is the price of Nimbus SSO?",
                                    "Nimbus SSO pricing",
                                    "What are the SSO plans?",
                                    "Tell me about SSO pricing",
                                    "How much is SSO?"
                        ],
                        "response": "निंबस एसएसओ पंद्रह डॉलर प्रति यूजर मासिक, बारह डॉलर सालाना और प्रोफेशनल पर पैंतीस डॉलर से शुरू होता है।"
            },
            {
                        "id": "pricing_endpoint",
                        "canonical_query": "निंबस एंडपॉइंट की कीमत क्या है?",
                        "category": "product",
                        "required_entities": [
                                    "endpoint",
                                    "price"
                        ],
                        "examples": [
                                    "निंबस एंडपॉइंट का प्राइस क्या है?",
                                    "nimbus endpoint pricing?",
                                    "How much does Nimbus Endpoint cost?",
                                    "What is the price of Nimbus Endpoint?",
                                    "Nimbus Endpoint pricing",
                                    "What are the Endpoint plans?",
                                    "Tell me about Endpoint pricing",
                                    "How much is Endpoint?"
                        ],
                        "response": "निंबस एंडपॉइंट बीस डॉलर प्रति यूजर मासिक, सोलह डॉलर सालाना और प्रोफेशनल पर पैंतालीस डॉलर से शुरू होता है।"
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
                "language": "hi",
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


_GLOBAL_CACHE_HI: Optional[SemanticResponseCacheHindi] = None


def get_semantic_cache() -> SemanticResponseCacheHindi:
    global _GLOBAL_CACHE_HI
    if _GLOBAL_CACHE_HI is None:
        _GLOBAL_CACHE_HI = SemanticResponseCacheHindi()
    return _GLOBAL_CACHE_HI
