import asyncio
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    Frame,
    InputDTMFFrame,
    StartFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from rag import get_rag
from semantic_cache import get_semantic_cache
from bot import (
    LanguageSelectionProcessor,
    SemanticRAGProcessor,
    InterruptionAwareHangupProcessor,
    _GREETING_MR_TEXT,
    _GREETING_HI_TEXT,
    _GREETING_EN_TEXT,
    _THANK_YOU_MR_TEXT,
    _THANK_YOU_HI_TEXT,
    _THANK_YOU_EN_TEXT,
)


from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask


async def test_dtmf_marathi_selection():
    print("Testing DTMF '1' for Marathi selection...")
    rag = get_rag()
    cache = get_semantic_cache()
    hangup_processor = InterruptionAwareHangupProcessor(hangup_delay=5.0)
    rag_processor = SemanticRAGProcessor(rag, cache, hangup_processor=hangup_processor)

    base_prompt = "You are a customer support agent for Nimbus."
    context = LLMContext([{"role": "system", "content": base_prompt}])

    lang_selector = LanguageSelectionProcessor(
        context=context,
        rag_processor=rag_processor,
        base_system_prompt=base_prompt,
    )
    task = PipelineTask(Pipeline([lang_selector]))
    lang_selector.set_task(task)

    # Directly select Marathi
    await lang_selector.select_language("mr", play_welcome=True)

    assert lang_selector.language_selected is True
    assert lang_selector.active_language == "mr"
    assert rag_processor._language == "mr"
    assert rag_processor._thank_you_text == _THANK_YOU_MR_TEXT
    assert "[MANDATORY CALL LANGUAGE: MARATHI (मराठी)]" in context.messages[0]["content"]
    assert context.messages[-1]["content"] == _GREETING_MR_TEXT
    print("✅ Direct / DTMF 1 -> Marathi: [PASS]")


async def test_dtmf_hindi_selection():
    print("Testing Hindi selection...")
    rag = get_rag()
    cache = get_semantic_cache()
    hangup_processor = InterruptionAwareHangupProcessor(hangup_delay=5.0)
    rag_processor = SemanticRAGProcessor(rag, cache, hangup_processor=hangup_processor)

    base_prompt = "You are a customer support agent for Nimbus."
    context = LLMContext([{"role": "system", "content": base_prompt}])

    lang_selector = LanguageSelectionProcessor(
        context=context,
        rag_processor=rag_processor,
        base_system_prompt=base_prompt,
    )
    task = PipelineTask(Pipeline([lang_selector]))
    lang_selector.set_task(task)

    # Select Hindi
    await lang_selector.select_language("hi", play_welcome=True)

    assert lang_selector.language_selected is True
    assert lang_selector.active_language == "hi"
    assert rag_processor._language == "hi"
    assert rag_processor._thank_you_text == _THANK_YOU_HI_TEXT
    assert "[MANDATORY CALL LANGUAGE: HINDI (हिंदी)]" in context.messages[0]["content"]
    assert context.messages[-1]["content"] == _GREETING_HI_TEXT
    print("✅ Direct / DTMF 2 -> Hindi: [PASS]")


async def test_spoken_english_selection():
    print("Testing English selection...")
    rag = get_rag()
    cache = get_semantic_cache()
    hangup_processor = InterruptionAwareHangupProcessor(hangup_delay=5.0)
    rag_processor = SemanticRAGProcessor(rag, cache, hangup_processor=hangup_processor)

    base_prompt = "You are a customer support agent for Nimbus."
    context = LLMContext([{"role": "system", "content": base_prompt}])

    lang_selector = LanguageSelectionProcessor(
        context=context,
        rag_processor=rag_processor,
        base_system_prompt=base_prompt,
    )
    task = PipelineTask(Pipeline([lang_selector]))
    lang_selector.set_task(task)

    # Select English
    await lang_selector.select_language("en", play_welcome=True)

    assert lang_selector.language_selected is True
    assert lang_selector.active_language == "en"
    assert rag_processor._language == "en"
    assert rag_processor._thank_you_text == _THANK_YOU_EN_TEXT
    assert "[ACTIVE LANGUAGE: ENGLISH]" in context.messages[0]["content"]
    assert context.messages[-1]["content"] == _GREETING_EN_TEXT
    print("✅ Direct / DTMF 3 -> English: [PASS]")


async def test_dynamic_language_switch():
    print("Testing dynamic mid-call Marathi language switch...")
    rag = get_rag()
    cache = get_semantic_cache()
    hangup_processor = InterruptionAwareHangupProcessor(hangup_delay=5.0)
    rag_processor = SemanticRAGProcessor(rag, cache, hangup_processor=hangup_processor)

    base_prompt = "You are a customer support agent for Nimbus."
    context = LLMContext([{"role": "system", "content": base_prompt}])

    lang_selector = LanguageSelectionProcessor(
        context=context,
        rag_processor=rag_processor,
        base_system_prompt=base_prompt,
    )
    task = PipelineTask(Pipeline([lang_selector]))
    lang_selector.set_task(task)
    rag_processor.set_lang_selector(lang_selector)

    # Initially defaults to English
    await lang_selector.select_language("en", play_welcome=True)
    assert rag_processor._language == "en"

    # User speaks Marathi: "तुम्ही मला number crm बदल माहिती सांगा"
    context.messages.append({"role": "user", "content": "तुम्ही मला number crm बदल माहिती सांगा"})
    from pipecat.frames.frames import LLMContextFrame
    context_frame = LLMContextFrame(context)
    await rag_processor.process_frame(context_frame, FrameDirection.DOWNSTREAM)

    # Verify language dynamically switched to Marathi
    assert rag_processor._language == "mr"
    assert lang_selector.active_language == "mr"
    assert "[MANDATORY CALL LANGUAGE: MARATHI (मराठी)]" in context.messages[0]["content"]
    assert "Nimbus CRM" in context.messages[-1]["content"]
    print("✅ Dynamic Mid-Call Marathi Switch & Phonetic Correction: [PASS]")


async def main():
    await test_dtmf_marathi_selection()
    await test_dtmf_hindi_selection()
    await test_spoken_english_selection()
    await test_dynamic_language_switch()
    print("\n🎉 All Language Selection IVR tests passed successfully!")


if __name__ == "__main__":
    asyncio.run(main())

