"""How many more tokens does the same text cost in Georgian than in English?

Tokens = what LLM APIs bill for and what fills the context window. Run:
    python scripts/token_compare.py            # tokenizers only (fast)
    python scripts/token_compare.py --ollama   # also qwen3:14b and gemma4:12b via Ollama (loads each model)

The English sentences are my own translations of sentences from data/raw.
"""
import argparse
import statistics

import httpx

PAIRS = [
    ("ვადიანი ანაბრის მინიმალური შენატანი არის 100 ერთეული შესაბამის ვალუტაში.",
     "The minimum deposit for a term deposit is 100 units in the respective currency."),
    ("12 თვიანი ვადიანი ანაბრის საპროცენტო განაკვეთი ლარში არის 10.05%.",
     "The interest rate of a 12-month term deposit in GEL is 10.05%."),
    ("ბარათის დაბლოკვა შესაძლებელია უფასოდ, მობილბანკიდან ან ცხელი ხაზის მეშვეობით.",
     "The card can be blocked for free, from the mobile bank or through the hotline."),
    ("სამომხმარებლო სესხის მისაღებად საჭიროა პირადობის მოწმობა და შემოსავლის დამადასტურებელი დოკუმენტი.",
     "To get a consumer loan you need an ID card and a document confirming your income."),
    ("ანაბრის ვადამდე დახურვის შემთხვევაში დარიცხული პროცენტი გადაიანგარიშდება.",
     "If the deposit is closed before maturity, the accrued interest is recalculated."),
    ("იპოთეკური სესხის მაქსიმალური ვადა არის 15 წელი.",
     "The maximum term of a mortgage loan is 15 years."),
    ("საბავშვო ანაბარზე თანხის შეტანა შეუძლია ნებისმიერ პირს.",
     "Anyone can deposit money into a children's deposit."),
    ("ამ კითხვაზე პასუხი ჩემს წყაროებში ვერ ვიპოვე.",
     "I could not find the answer to this question in my sources."),
]

HF_TOKENIZERS = {
    "bge-m3 / e5 (XLM-R)": "BAAI/bge-m3",
    "Qwen3 (HF tokenizer)": "Qwen/Qwen3-14B",
}


def hf_counter(repo):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def ollama_counter(model):
    """Ollama reports prompt_eval_count = tokens the model read. raw=True skips the
    chat template, so the count is the text itself (+1 start token, the same for both
    languages). Different texts per call, so the prompt cache can't hide tokens."""
    def count(text):
        r = httpx.post("http://localhost:11434/api/generate", timeout=300, json={
            "model": model, "prompt": text, "raw": True, "stream": False,
            "options": {"num_predict": 1, "temperature": 0}})
        r.raise_for_status()
        return r.json()["prompt_eval_count"]
    return count


def unload(model):
    httpx.post("http://localhost:11434/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama", action="store_true")
    args = ap.parse_args()

    counters = {name: hf_counter(repo) for name, repo in HF_TOKENIZERS.items()}
    if args.ollama:
        counters["qwen3:14b (Ollama)"] = ollama_counter("qwen3:14b")
        counters["gemma4:12b (Ollama)"] = ollama_counter("gemma4:12b")

    chars_ka = sum(len(ka) for ka, _ in PAIRS)
    chars_en = sum(len(en) for _, en in PAIRS)
    print(f"{len(PAIRS)} sentence pairs; characters: Georgian {chars_ka}, English {chars_en}\n")
    print(f"{'tokenizer':24} {'ka tokens':>9} {'en tokens':>9} {'ka/en':>6} {'median ka/en':>13}")
    for name, count in counters.items():
        ka = [count(k) for k, _ in PAIRS]
        en = [count(e) for _, e in PAIRS]
        ratios = [k / e for k, e in zip(ka, en)]
        print(f"{name:24} {sum(ka):9} {sum(en):9} {sum(ka) / sum(en):6.2f} {statistics.median(ratios):13.2f}")
        if "Ollama" in name:
            unload(name.split()[0])   # free memory before loading the next model


if __name__ == "__main__":
    main()
