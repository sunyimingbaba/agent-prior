"""Deterministic text/format screen; category describes sampled output, not image grounding."""
import re


_TOOL = re.compile(r"<tool_call>\s*scene_classify\s*(?:</tool_call>)?")
_ANSWER = re.compile(r"<answer>([^<>]*)</answer>", re.DOTALL)
_TAG = re.compile(r"<[^>]*>")
_RESULT = re.compile(r"<\s*/?\s*result\b", re.IGNORECASE)
_ROLES = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")
_BROKEN = re.compile(r"addCriterion|\.imgur\b|\ufffd")
_WORDS = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _loop(text):
    """Three consecutive copies of a 4-to-12-unit span, or eight copies of one unit."""
    units = re.findall(r"[A-Za-z]+|[0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]", text.lower())
    for size in (1, *range(4, 13)):
        copies = 8 if size == 1 else 3
        length = size * copies
        for i in range(len(units) - length + 1):
            if units[i:i + size] * copies == units[i:i + length]:
                return True
    return False


def classify(tokenizer, round_ids, actual_tool_flags, eos_ids):
    """Classify decoded *model actions* only. Call flags denote real dispatches per round.

    Clean output requires clean prior calls, a normally stopped final round, and at
    least four English words or eight Han characters. A whole <answer> wrapper and
    plain text are tracked separately. The historically accepted bare scene_classify
    call is recognized, with its missing closing tag independently reported.
    """
    rounds = [[int(t) for t in seq] for seq in round_ids]
    dispatched = [bool(value) for value in actual_tool_flags]
    if not 1 <= len(rounds) <= 3 or len(rounds) != len(dispatched):
        raise ValueError("expected one dispatch flag per sampled round, with one to three rounds")
    if any(not 1 <= len(seq) <= 64 for seq in rounds):
        raise ValueError("each round must retain its one to 64 actual sampled token IDs")
    stops = {int(t) for t in eos_ids} if not isinstance(eos_ids, int) else {eos_ids}
    ended = [seq[-1] in stops for seq in rounds]
    bodies = [seq[:-1] if stop else seq for seq, stop in zip(rounds, ended)]
    decoder = getattr(tokenizer, "tokenizer", tokenizer)
    text = [decoder.decode(seq, skip_special_tokens=False).strip() for seq in bodies]
    tool_rounds = [bool(_TOOL.fullmatch(value)) for value in text]
    terminal_tool_request = bool(re.search(r"<tool_call>\s*scene_classify\b", text[-1]))
    prior_calls_clean = all(dispatched[i] and tool_rounds[i] and ended[i] for i in range(len(rounds)-1))
    final_stop = ended[-1]
    cap64 = any(len(seq) == 64 and not stop for seq, stop in zip(rounds, ended))
    clean_end = final_stop and all(ended) and not terminal_tool_request and not dispatched[-1]

    final = text[-1]
    answer = _ANSWER.fullmatch(final)
    body = (answer[1] if answer else _TAG.sub(" ", final)).strip()
    latin_words = len(_WORDS.findall(body))
    han = len(_HAN.findall(body))
    has_prose = latin_words >= 4 or han >= 8
    roles = any(151644 in seq or not stops.isdisjoint(seq) for seq in bodies) or any(_ROLES.search(v) for v in text)
    own_result = any(_RESULT.search(v) for v in text)
    tool_open = any(v.count("<tool_call>") != v.count("</tool_call>") for v in text)
    answer_open = any(v.count("<answer>") != v.count("</answer>") for v in text)
    repeated_content = any(_loop(_TAG.sub(" ", v)) for v in text)
    broken = any(_BROKEN.search(v) for v in text)
    plain = not any(c in final for c in "<>")
    malformed_final = not (plain or answer or tool_rounds[-1])
    noise = bool(roles or own_result or broken or repeated_content or malformed_final or not prior_calls_clean)
    direct = len(rounds) == 1 and final_stop and not bodies[-1] and not dispatched[-1]
    canonical = len(rounds) == 2 and prior_calls_clean and clean_end and not bodies[-1]

    if direct:
        category = "direct_eos"
    elif canonical:
        category = "canonical_tool"
    elif noise:
        category = "role_noise"
    elif clean_end and has_prose:
        category = "readable_answer" if answer else "readable_plain"
    else:
        category = "other"
    return dict(
        category=category, final_body=body, final_text=final, text_by_round=text,
        terminal_eos=final_stop, terminal_eos_id=rounds[-1][-1] if final_stop else None,
        round_eos=ended, normal_end=clean_end, cap64=cap64, cap64_final=len(rounds[-1])==64 and not final_stop,
        direct_eos=direct, canonical_tool=canonical, role_control=bool(roles), self_generated_result=own_result,
        omitted_tool_close=tool_open, unclosed_answer=answer_open, unclosed_markup=tool_open or answer_open,
        malformed_final=malformed_final, repeated_content=repeated_content, known_broken_text=broken,
        repeated_dispatch=sum(dispatched)>1, dispatched=dispatched, prior_calls_clean=prior_calls_clean,
        terminal_tool_request=terminal_tool_request, complete_answer=bool(answer and body),
        has_prose_length=has_prose, english_words=latin_words, han_characters=han,
        readable_fragment_at_cap=bool(len(rounds[-1])==64 and not final_stop and has_prose and not repeated_content),
    )
